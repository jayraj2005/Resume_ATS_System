"""
File parsing utilities for PDF and DOCX resume extraction.
"""
import io
import os


def extract_text_from_pdf(file_obj) -> str:
    """Extract text from a PDF file object."""
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(file_obj)
        text_parts = []
        for page in reader.pages:
            try:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            except Exception:
                continue
        return '\n'.join(text_parts)
    except Exception as e:
        return f"[PDF extraction error: {str(e)}]"


def extract_text_from_docx(file_obj) -> str:
    """Extract text from a DOCX file object."""
    try:
        from docx import Document
        doc = Document(file_obj)
        text_parts = []
        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)
        # Also extract tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        text_parts.append(cell.text)
        return '\n'.join(text_parts)
    except Exception as e:
        return f"[DOCX extraction error: {str(e)}]"


def extract_text_from_txt(file_obj) -> str:
    """Extract text from a plain text file."""
    try:
        if hasattr(file_obj, 'read'):
            content = file_obj.read()
            if isinstance(content, bytes):
                content = content.decode('utf-8', errors='ignore')
            return content
        return str(file_obj)
    except Exception as e:
        return f"[TXT extraction error: {str(e)}]"


def parse_uploaded_file(uploaded_file) -> dict:
    """
    Parse an uploaded file (Streamlit UploadedFile) and return text.
    
    Returns:
        dict with keys: name, text, file_type, size, success
    """
    result = {
        'name': uploaded_file.name,
        'text': '',
        'file_type': '',
        'size': uploaded_file.size if hasattr(uploaded_file, 'size') else 0,
        'success': False
    }

    file_name = uploaded_file.name.lower()

    try:
        if file_name.endswith('.pdf'):
            result['file_type'] = 'PDF'
            result['text'] = extract_text_from_pdf(uploaded_file)
            result['success'] = bool(result['text']) and 'error' not in result['text'].lower()

        elif file_name.endswith('.docx'):
            result['file_type'] = 'DOCX'
            result['text'] = extract_text_from_docx(uploaded_file)
            result['success'] = bool(result['text']) and 'error' not in result['text'].lower()

        elif file_name.endswith('.txt'):
            result['file_type'] = 'TXT'
            result['text'] = extract_text_from_txt(uploaded_file)
            result['success'] = bool(result['text'])

        else:
            result['text'] = '[Unsupported file format]'
            result['file_type'] = 'UNKNOWN'

    except Exception as e:
        result['text'] = f'[Parse error: {str(e)}]'
        result['success'] = False

    return result


def save_uploaded_file(uploaded_file, save_dir: str = 'uploads') -> str:
    """Save an uploaded file to disk and return the path."""
    os.makedirs(save_dir, exist_ok=True)
    file_path = os.path.join(save_dir, uploaded_file.name)
    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    return file_path
