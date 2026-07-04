"""
utils.py — Helper utilities for the Resume Screening System.

Provides text cleaning, information extraction, and file loading functions
used across the rest of the pipeline.
"""

import re
import os
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """
    Normalize text by lowercasing, removing special characters, and
    collapsing whitespace.

    Args:
        text: Raw input string.

    Returns:
        Cleaned, normalized string.
    """
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Replace newlines/tabs with space
    text = re.sub(r"[\r\n\t]+", " ", text)
    # Remove special characters except letters, digits, spaces, and common punctuation
    text = re.sub(r"[^a-z0-9\s\.\,\+\-\/]", " ", text)
    # Collapse multiple spaces into one
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_years_experience(text: str) -> float:
    """
    Search text for experience duration patterns and return the maximum number
    of years found.

    Handles patterns like:
        - "5 years"
        - "3+ years"
        - "5-7 years"
        - "over 10 years"
        - "2 years of experience"

    Args:
        text: Text to search (typically a resume body).

    Returns:
        Maximum years of experience found as a float, or 0.0 if none detected.
    """
    patterns = [
        # "5-7 years" → take the higher bound
        r"(\d+)\s*[-–]\s*(\d+)\s*\+?\s*years?",
        # "5+ years" or "5 years"
        r"(\d+)\s*\+\s*years?",
        r"(\d+)\s+years?\s+of\s+(?:professional\s+)?experience",
        r"(\d+)\s+years?\s+experience",
        r"over\s+(\d+)\s+years?",
        r"more\s+than\s+(\d+)\s+years?",
        r"(\d+)\s+years?",
    ]

    years_found = []
    text_lower = text.lower()

    # Range pattern — capture both numbers and use the max
    range_pattern = re.compile(r"(\d+)\s*[-–]\s*(\d+)\s*\+?\s*years?", re.IGNORECASE)
    for match in range_pattern.finditer(text_lower):
        years_found.append(max(float(match.group(1)), float(match.group(2))))

    # Single-value patterns
    single_patterns = [
        r"(\d+)\s*\+\s*years?",
        r"(\d+)\s+years?\s+of\s+(?:professional\s+)?experience",
        r"(\d+)\s+years?\s+experience",
        r"over\s+(\d+)\s+years?",
        r"more\s+than\s+(\d+)\s+years?",
    ]
    for pattern in single_patterns:
        for match in re.finditer(pattern, text_lower, re.IGNORECASE):
            years_found.append(float(match.group(1)))

    # Generic "N years" fallback (with some noise reduction)
    for match in re.finditer(r"\b(\d{1,2})\s+years?\b", text_lower):
        val = float(match.group(1))
        if 0 < val <= 50:  # sanity bounds
            years_found.append(val)

    return max(years_found) if years_found else 0.0


def extract_education_level(text: str) -> str:
    """
    Detect the highest education level mentioned in text.

    Priority order (highest to lowest): PhD > Master's > Bachelor's > Associate > High School.

    Args:
        text: Text to search.

    Returns:
        One of: "PhD", "Master's", "Bachelor's", "Associate", "High School", or "Unknown".
    """
    text_lower = text.lower()

    phd_patterns = [
        r"ph\.?d",
        r"doctor(?:ate|al)\s+(?:of|in|degree)",
        r"d\.?sc",
        r"doctor\s+of\s+philosophy",
    ]
    masters_patterns = [
        r"master(?:\'s|s)?\s+(?:of|in|degree)?",
        r"\bm\.?s\.?\b",
        r"\bm\.?sc\.?\b",
        r"\bm\.?eng\.?\b",
        r"\bmba\b",
        r"\bm\.?a\.?\b",
    ]
    bachelors_patterns = [
        r"bachelor(?:\'s|s)?\s+(?:of|in|degree)?",
        r"\bb\.?s\.?\b",
        r"\bb\.?sc\.?\b",
        r"\bb\.?eng\.?\b",
        r"\bb\.?a\.?\b",
        r"undergraduate\s+degree",
    ]
    associate_patterns = [
        r"associate(?:\'s|s)?\s+(?:of|in|degree)?",
        r"\ba\.?s\.?\b",
        r"\ba\.?a\.?\b",
    ]
    hs_patterns = [
        r"high\s+school",
        r"secondary\s+school",
        r"g\.?e\.?d",
        r"diploma",
    ]

    for pattern in phd_patterns:
        if re.search(pattern, text_lower):
            return "PhD"
    for pattern in masters_patterns:
        if re.search(pattern, text_lower):
            return "Master's"
    for pattern in bachelors_patterns:
        if re.search(pattern, text_lower):
            return "Bachelor's"
    for pattern in associate_patterns:
        if re.search(pattern, text_lower):
            return "Associate"
    for pattern in hs_patterns:
        if re.search(pattern, text_lower):
            return "High School"

    return "Unknown"


def normalize_skills(skills_list: list) -> list:
    """
    Lowercase and deduplicate a list of skill strings, preserving insertion order.

    Args:
        skills_list: Raw list of skill strings.

    Returns:
        Deduplicated, lowercased list.
    """
    seen = set()
    normalized = []
    for skill in skills_list:
        if not isinstance(skill, str):
            continue
        skill_lower = skill.strip().lower()
        if skill_lower and skill_lower not in seen:
            seen.add(skill_lower)
            normalized.append(skill_lower)
    return normalized


def load_text_from_file(filepath: str) -> str:
    """
    Load text content from a .txt, .pdf, or .docx file.

    Args:
        filepath: Absolute or relative path to the file.

    Returns:
        Extracted text as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".txt":
        return _load_txt(filepath)
    elif ext == ".pdf":
        return _load_pdf(filepath)
    elif ext == ".docx":
        return _load_docx(filepath)
    else:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: .txt, .pdf, .docx"
        )


def _load_txt(filepath: str) -> str:
    """Load a plain text file, trying utf-8 then latin-1 encoding."""
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            with open(filepath, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise IOError(f"Could not decode file {filepath} with supported encodings.")


def _load_pdf(filepath: str) -> str:
    """Extract text from a PDF file using PyPDF2."""
    try:
        import PyPDF2  # type: ignore
    except ImportError:
        raise ImportError("PyPDF2 is required for PDF support. Run: pip install PyPDF2")

    text_parts = []
    try:
        with open(filepath, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
    except Exception as exc:
        logger.warning("PyPDF2 failed for %s: %s. Trying pdfminer.", filepath, exc)
        return _load_pdf_miner(filepath)

    return "\n".join(text_parts)


def _load_pdf_miner(filepath: str) -> str:
    """Fallback PDF extraction using pdfminer.six."""
    try:
        from pdfminer.high_level import extract_text as pdfminer_extract  # type: ignore
        return pdfminer_extract(filepath)
    except ImportError:
        raise ImportError(
            "pdfminer.six is required as a PDF fallback. Run: pip install pdfminer.six"
        )
    except Exception as exc:
        logger.error("pdfminer failed for %s: %s", filepath, exc)
        return ""


def _load_docx(filepath: str) -> str:
    """Extract text from a .docx file using python-docx."""
    try:
        from docx import Document  # type: ignore
    except ImportError:
        raise ImportError(
            "python-docx is required for .docx support. Run: pip install python-docx"
        )

    try:
        doc = Document(filepath)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n".join(paragraphs)
    except Exception as exc:
        logger.error("python-docx failed for %s: %s", filepath, exc)
        return ""
