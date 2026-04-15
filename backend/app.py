#!/usr/bin/env python3
"""
Eolas Medical — Conference PDF Upload Web App
Flask backend: accepts PDF uploads, runs the conference parser, returns a
structured prospect list as JSON and serves it as a downloadable markdown file.

Endpoints:
    GET  /                        → Upload interface (frontend)
    POST /api/process             → Accept PDF, return extracted speakers as JSON
    GET  /api/download/<filename> → Download the generated markdown prospect list
    GET  /health                  → Health check
"""

import os
import sys
from flask import Flask, request, jsonify, send_file, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Directory setup
# Always run from the backend/ directory so relative paths (logs, uploads,
# output) are predictable regardless of where Flask is launched from.
# ---------------------------------------------------------------------------
os.chdir(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Import conference_parser (now bundled in this folder for deployment).
# We import functions directly rather than running as a subprocess so we can
# return JSON to the frontend (the CLI writes markdown only).
# ---------------------------------------------------------------------------

# conference_parser.py sets up a FileHandler("logs/conference_parser.log")
# at import time. That path is relative to CWD, so we need logs/ to exist.
os.makedirs("logs", exist_ok=True)

from conference_parser import (          # noqa: E402
    extract_pdf_text,
    extract_speakers_with_ai,
    filter_and_rank,
    write_prospect_list,
)

# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------
app = Flask(__name__, template_folder="templates")
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf"}
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# =============================================================================
# ROUTES
# =============================================================================


@app.route("/")
def index():
    """Serve the upload interface."""
    return render_template("index.html")


@app.route("/api/process", methods=["POST"])
def process_pdf():
    """
    Accept a conference PDF upload and return extracted prospects as JSON.

    Form fields:
        file       — PDF file (required)
        conference — Conference code: BSAC | RCEM | UKCPA | ACEP | SHEA | OTHER
                     Defaults to OTHER if omitted.

    Returns 200 JSON on success:
        {
            "success": true,
            "conference": "BSAC",
            "total_extracted": 42,
            "icp_relevant": 18,
            "speakers": [ { name, institution, role, session_title,
                             session_topic, icp_fit, notes }, ... ],
            "download_filename": "bsac-prospects-20260412_143012.md"
        }

    Returns 4xx JSON on error:
        { "error": "human-readable message" }
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded — include a 'file' field"}), 400

    file = request.files["file"]
    conference = request.form.get("conference", "OTHER").upper().strip()

    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Please upload a PDF file (.pdf only)"}), 400

    # Save the uploaded PDF
    filename = secure_filename(file.filename)
    pdf_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(pdf_path)

    # Reject oversized files
    if os.path.getsize(pdf_path) > MAX_FILE_BYTES:
        os.remove(pdf_path)
        return jsonify({"error": "File exceeds 20 MB limit"}), 413

    try:
        # Step 1 — Extract raw text from PDF
        pdf_text = extract_pdf_text(pdf_path)
        if not pdf_text.strip():
            return jsonify({
                "error": (
                    "No text found in this PDF. "
                    "It may be a scanned/image PDF — open it in Preview and check "
                    "whether you can select text. If not, it cannot be parsed."
                )
            }), 422

        # Step 2 — AI extraction via Claude
        speakers = extract_speakers_with_ai(pdf_text, conference)
        if not speakers:
            return jsonify({
                "error": (
                    "No speakers extracted. "
                    "Check that ANTHROPIC_API_KEY is set correctly in backend/.env"
                )
            }), 422

        # Step 3 — Filter to ICP-relevant speakers only
        ranked = filter_and_rank(speakers)

        # Step 4 — Write markdown prospect list (for download)
        output_path = write_prospect_list(ranked, conference, pdf_path, OUTPUT_FOLDER)
        download_filename = os.path.basename(output_path)

        return jsonify({
            "success": True,
            "conference": conference,
            "total_extracted": len(speakers),
            "icp_relevant": len(ranked),
            "speakers": ranked,
            "download_filename": download_filename,
        })

    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


@app.route("/api/download/<filename>", methods=["GET"])
def download_file(filename):
    """Serve the generated markdown prospect list for download."""
    safe_name = secure_filename(filename)
    file_path = os.path.join(OUTPUT_FOLDER, safe_name)

    if not os.path.exists(file_path):
        return jsonify({"error": "File not found — try processing the PDF again"}), 404

    return send_file(
        file_path,
        as_attachment=True,
        download_name=safe_name,
        mimetype="text/markdown",
    )


@app.route("/health", methods=["GET"])
def health():
    """Health check — also confirms API key is configured."""
    api_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))
    return jsonify({
        "status": "ok",
        "service": "Eolas Conference Parser",
        "anthropic_api_key_configured": api_key_set,
    })


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Eolas Medical — Conference PDF Upload Web App")
    print("=" * 60)
    api_key = os.getenv("ANTHROPIC_API_KEY")
    print(f"  Upload dir  : {UPLOAD_FOLDER}")
    print(f"  Output dir  : {OUTPUT_FOLDER}")
    print(f"  API key     : {'✓ set' if api_key else '✗ NOT SET — add ANTHROPIC_API_KEY to backend/.env'}")
    print("=" * 60)
    print("  Open in browser: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, port=5000)
