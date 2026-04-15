#!/usr/bin/env python3
"""
Eolas Medical — Conference Programme PDF Parser

Reads a conference PDF, extracts named speakers with their institution and session,
filters for clinical leaders matching the Eolas ICP, and outputs a structured
prospect list ready for the prospect-researcher to pick up.

Usage:
    python3 conference_parser.py bsac-infection-2025.pdf
    python3 conference_parser.py rcem-spring-2025.pdf --conference RCEM
    python3 conference_parser.py ukcpa-2025.pdf --output ../prospect-research/
"""

import os
import sys
import json
import logging
import argparse
import pdfplumber
import anthropic
from datetime import datetime
from pathlib import Path

# --- Logging ---

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/conference_parser.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


# --- ICP filter: titles we care about ---
# Used to score relevance — the AI does the main filtering, this is a safety check

ICP_KEYWORDS = [
    "consultant", "director", "lead", "head of", "chief",
    "professor", "clinical lead", "medical director", "pharmacist",
    "antimicrobial", "stewardship", "emergency", "pharmacy",
    "registrar",  # senior registrars often influence adoption
]

# Conferences we commonly target — used to set context for AI extraction
CONFERENCE_CONTEXTS = {
    "BSAC": "British Society for Antimicrobial Chemotherapy — attendees are microbiologists, AMS leads, infectious disease consultants, and pharmacy leads",
    "RCEM": "Royal College of Emergency Medicine — attendees are emergency medicine consultants, clinical directors, and ED leads",
    "UKCPA": "UK Clinical Pharmacy Association — attendees are clinical pharmacists, chief pharmacists, and pharmacy leads",
    "ACEP": "American College of Emergency Physicians — attendees are emergency physicians, EMS directors, and ED medical directors",
    "SHEA": "Society for Healthcare Epidemiology of America — attendees are infection control leads, AMS programme directors, and hospital epidemiologists",
    "BSPED": "British Society for Paediatric Endocrinology — paediatric clinical leads",
    "OTHER": "Medical conference — clinical leaders, consultants, and department leads",
}


# =============================================================================
# STEP 1: EXTRACT TEXT FROM PDF
# Same as the invoice processor — pdfplumber does the heavy lifting
# =============================================================================

def extract_pdf_text(pdf_path: str) -> str:
    """Extract all text from a conference PDF, page by page."""
    logger.info(f"Opening PDF: {pdf_path}")
    full_text = ""

    try:
        with pdfplumber.open(pdf_path) as pdf:
            logger.info(f"PDF has {len(pdf.pages)} pages")
            for i, page in enumerate(pdf.pages, 1):
                page_text = page.extract_text()
                if page_text:
                    full_text += f"\n--- PAGE {i} ---\n{page_text}"

        logger.info(f"Extracted {len(full_text):,} characters from PDF")
        return full_text

    except Exception as e:
        logger.error(f"Failed to extract PDF text: {e}")
        return ""


# =============================================================================
# STEP 2: AI EXTRACTION
# Send the raw PDF text to Claude and ask it to extract structured speaker data.
# Why AI instead of regex? Conference PDFs vary wildly in layout across different
# conferences and years. Regex that works for BSAC breaks on RCEM. Claude handles
# all formats consistently.
# =============================================================================

EXTRACTION_PROMPT = """You are extracting speaker data from a medical conference programme.

Conference context: {conference_context}

Below is the raw text extracted from the PDF. Extract every named speaker who appears to be presenting, chairing, or facilitating a session.

For each speaker, return:
- name: Full name with title (Dr, Prof, Mr, Ms, etc.)
- institution: Hospital, trust, or organisation they are from (if listed)
- role: Their job title or role if mentioned
- session_title: The title of the session they are presenting/chairing
- session_topic: 1-sentence summary of what the session is about
- icp_fit: "high" / "medium" / "low" — how well they match a department-level clinical leader in a hospital (high = consultant/director/lead at a named hospital, low = academic with no clear clinical role)
- notes: Anything else relevant (e.g. "chairs multiple sessions", "from a large teaching hospital")

Focus on:
- Named consultants, clinical leads, medical directors, pharmacy leads, AMS leads
- People from named NHS trusts, hospitals, or health boards
- Session chairs as well as speakers — chairs are often more senior

Exclude:
- Industry/pharma speakers (unless they have a clear clinical role)
- Academics with no hospital affiliation
- Students or trainees

Return ONLY a JSON array. No explanation. No markdown. Just the JSON.

Example format:
[
  {{
    "name": "Dr Sarah Chen",
    "institution": "Manchester University NHS FT",
    "role": "Consultant Microbiologist",
    "session_title": "Gram-negative resistance: closing the gap",
    "session_topic": "New approaches to treating resistant gram-negative infections in ICU patients",
    "icp_fit": "high",
    "notes": "Also chaired morning plenary"
  }}
]

PDF TEXT:
{pdf_text}"""


def extract_speakers_with_ai(pdf_text: str, conference: str) -> list:
    """
    Use Claude to extract structured speaker data from raw PDF text.
    Returns a list of speaker dicts.
    """
    conference_context = CONFERENCE_CONTEXTS.get(conference.upper(), CONFERENCE_CONTEXTS["OTHER"])

    # Truncate if very long — Claude has a context limit
    # Conference PDFs rarely exceed 100k chars; this handles edge cases
    max_chars = 180_000
    if len(pdf_text) > max_chars:
        logger.warning(f"PDF text is {len(pdf_text):,} chars — truncating to {max_chars:,}")
        pdf_text = pdf_text[:max_chars] + "\n[TEXT TRUNCATED]"

    prompt = EXTRACTION_PROMPT.format(
        conference_context=conference_context,
        pdf_text=pdf_text,
    )

    logger.info(f"Sending to Claude for extraction ({len(prompt):,} chars)...")

    try:
        client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",  # fast + cheap for extraction
            max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()
        logger.info(f"Claude returned {len(raw):,} chars")

        # Strip markdown code fences if Claude wrapped the response
        # e.g. ```json [...] ``` → [...]
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        # Parse JSON response
        speakers = json.loads(raw)
        logger.info(f"Extracted {len(speakers)} speakers")
        return speakers

    except json.JSONDecodeError as e:
        logger.error(f"Claude returned invalid JSON: {e}")
        logger.debug(f"Raw response: {raw[:500]}")
        return []
    except Exception as e:
        logger.error(f"AI extraction failed: {e}")
        return []


# =============================================================================
# STEP 3: FILTER AND SCORE
# Keep only high/medium ICP fit. Sort by fit then institution name.
# =============================================================================

def filter_and_rank(speakers: list) -> list:
    """Filter to ICP-relevant speakers and rank by fit."""
    fit_order = {"high": 0, "medium": 1, "low": 2}

    # Keep high and medium fit only
    filtered = [s for s in speakers if s.get("icp_fit", "low") in ("high", "medium")]

    # Sort: high first, then alphabetically by institution
    filtered.sort(key=lambda s: (
        fit_order.get(s.get("icp_fit", "low"), 2),
        s.get("institution", "zzz").lower()
    ))

    logger.info(f"After filtering: {len(filtered)} ICP-relevant speakers (from {len(speakers)} total)")
    return filtered


# =============================================================================
# STEP 4: OUTPUT PROSPECT LIST
# Markdown file — one section per speaker, formatted for prospect-researcher
# =============================================================================

def write_prospect_list(speakers: list, conference: str, pdf_path: str, output_dir: str) -> str:
    """
    Write a structured markdown prospect list to the output directory.
    Format mirrors the existing research files so prospect-researcher can pick up directly.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{conference.lower()}-prospects-{timestamp}.md"
    output_path = os.path.join(output_dir, filename)

    high_fit = [s for s in speakers if s.get("icp_fit") == "high"]
    medium_fit = [s for s in speakers if s.get("icp_fit") == "medium"]

    lines = [
        f"# Conference Prospect List — {conference}",
        f"",
        f"**Source PDF:** {os.path.basename(pdf_path)}",
        f"**Extracted:** {datetime.now().strftime('%d %B %Y, %H:%M')}",
        f"**Total ICP-relevant speakers:** {len(speakers)} ({len(high_fit)} high fit, {len(medium_fit)} medium fit)",
        f"",
        f"---",
        f"",
        f"## How to use this list",
        f"",
        f"1. Pick a prospect below",
        f'2. Say: "Research [Name] at [Institution] for Eolas outreach"',
        f"3. prospect-researcher will build a full brief",
        f'4. Then say: "Draft the outreach email"',
        f"",
        f"Start with **High ICP fit** contacts — these are named clinical leaders at NHS trusts.",
        f"",
        f"---",
        f"",
        f"## High ICP Fit",
        f"",
    ]

    if high_fit:
        for s in high_fit:
            lines += _format_speaker(s)
    else:
        lines.append("_No high-fit speakers found — check PDF extraction quality._\n")

    lines += [
        f"---",
        f"",
        f"## Medium ICP Fit",
        f"",
    ]

    if medium_fit:
        for s in medium_fit:
            lines += _format_speaker(s)
    else:
        lines.append("_No medium-fit speakers found._\n")

    lines += [
        f"---",
        f"",
        f"_Generated by conference_parser.py — verify roles and institutions before outreach_",
    ]

    content = "\n".join(lines)

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info(f"Prospect list written to: {output_path}")
    return output_path


def _format_speaker(s: dict) -> list:
    """Format one speaker as a markdown block."""
    return [
        f"### {s.get('name', 'Unknown')}",
        f"",
        f"| Field | Detail |",
        f"|-------|--------|",
        f"| Institution | {s.get('institution', 'Unknown')} |",
        f"| Role | {s.get('role', 'Not listed')} |",
        f"| Session | {s.get('session_title', 'Not listed')} |",
        f"| Topic | {s.get('session_topic', 'Not listed')} |",
        f"| ICP fit | {s.get('icp_fit', '—').capitalize()} |",
        f"| Notes | {s.get('notes', '—')} |",
        f"",
    ]


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Eolas Medical Conference PDF Parser")
    parser.add_argument("pdf", help="Path to conference programme PDF")
    parser.add_argument(
        "--conference",
        default="OTHER",
        help="Conference name for context: BSAC, RCEM, UKCPA, ACEP, SHEA, or OTHER (default)",
    )
    parser.add_argument(
        "--output",
        default="../prospect-research/",
        help="Output directory for prospect list (default: ../prospect-research/)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        logger.error(f"PDF not found: {args.pdf}")
        sys.exit(1)

    logger.info(f"=== Conference Parser Starting — {args.conference} ===")

    # Step 1: Extract text
    pdf_text = extract_pdf_text(args.pdf)
    if not pdf_text.strip():
        logger.error("No text extracted from PDF — may be a scanned/image PDF")
        logger.error("Tip: Try opening the PDF in Preview and check if text is selectable")
        sys.exit(1)

    # Step 2: AI extraction
    speakers = extract_speakers_with_ai(pdf_text, args.conference)
    if not speakers:
        logger.error("No speakers extracted — check logs for API errors")
        sys.exit(1)

    # Step 3: Filter and rank
    ranked = filter_and_rank(speakers)

    # Step 4: Write prospect list
    output_path = write_prospect_list(ranked, args.conference, args.pdf, args.output)

    # Summary
    print(f"\n{'='*60}")
    print(f"CONFERENCE PARSER — COMPLETE")
    print(f"{'='*60}")
    print(f"PDF:          {os.path.basename(args.pdf)}")
    print(f"Conference:   {args.conference}")
    print(f"Speakers found: {len(speakers)} total, {len(ranked)} ICP-relevant")
    print(f"Output:       {output_path}")
    print(f"{'='*60}")
    print(f"\nNext step: open the prospect list and pick your first contact.")
    print(f'Then say: "Research [Name] at [Institution] for Eolas outreach"')

    logger.info("=== Conference Parser Complete ===")


if __name__ == "__main__":
    main()
