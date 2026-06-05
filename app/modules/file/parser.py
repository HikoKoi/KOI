import io
import logging

logger = logging.getLogger(__name__)

MAX_TEXT_LENGTH = 100000  # Cap extracted text length to avoid token explosion


async def parse_file(data: bytes, content_type: str, filename: str) -> str | None:
    """Extract text from file bytes based on content type."""
    try:
        if content_type == "application/pdf":
            return await _parse_pdf(data)
        elif content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            return _parse_docx(data)
        elif content_type in ("text/plain", "text/csv"):
            return _parse_text(data)
        else:
            logger.info(f"No parser for content type: {content_type}")
            return None
    except Exception as e:
        logger.warning(f"File parsing failed for {filename}: {e}")
        return None


async def _parse_pdf(data: bytes) -> str | None:
    """Extract text from PDF using PyMuPDF."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=data, filetype="pdf")
    text_parts = []

    for page in doc:
        text = page.get_text()
        if text.strip():
            text_parts.append(text)

    doc.close()
    full_text = "\n\n".join(text_parts).strip()
    return full_text[:MAX_TEXT_LENGTH] if full_text else None


def _parse_docx(data: bytes) -> str | None:
    """Extract text from Word Document using python-docx."""
    from docx import Document

    doc = Document(io.BytesIO(data))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    return text[:MAX_TEXT_LENGTH] if text else None


def _parse_text(data: bytes) -> str | None:
    """Decode plain text files safely using fallback encodings."""
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            text = data.decode(encoding)
            return text[:MAX_TEXT_LENGTH] if text.strip() else None
        except (UnicodeDecodeError, ValueError):
            continue
    return None
