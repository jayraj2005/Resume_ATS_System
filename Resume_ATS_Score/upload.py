"""
Upload route logic (used when integrating with Flask/FastAPI backend).
In Streamlit mode, file handling is done directly in app.py via utils/file_parser.py
"""
import os
from utils.file_parser import parse_uploaded_file, save_uploaded_file

ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}
UPLOAD_FOLDER = 'uploads'


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def handle_resume_upload(files: list, save: bool = False) -> list:
    """
    Handle multiple resume file uploads.
    
    Args:
        files: List of file objects (Streamlit UploadedFile or similar)
        save: Whether to persist files to disk
    
    Returns:
        List of parsed resume dicts
    """
    results = []
    for file in files:
        if not allowed_file(file.name):
            results.append({
                'name': file.name,
                'success': False,
                'error': 'Unsupported file type. Use PDF, DOCX, or TXT.'
            })
            continue

        parsed = parse_uploaded_file(file)

        if save and parsed['success']:
            try:
                path = save_uploaded_file(file, UPLOAD_FOLDER)
                parsed['saved_path'] = path
            except Exception as e:
                parsed['save_error'] = str(e)

        results.append(parsed)

    return results


def validate_upload(file) -> tuple:
    """
    Validate a single uploaded file.
    Returns: (is_valid: bool, error_message: str)
    """
    if not file:
        return False, "No file provided."

    if not hasattr(file, 'name'):
        return False, "Invalid file object."

    if not allowed_file(file.name):
        return False, f"File type not supported. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"

    # Size check (10MB limit)
    size = getattr(file, 'size', 0)
    if size > 10 * 1024 * 1024:
        return False, "File too large. Maximum size is 10MB."

    return True, ""
