"""Encoding detection utilities."""

import chardet
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def detect_encoding(file_path: str, sample_size: int = 10000) -> str:
    """
    Detect file encoding using chardet.

    Args:
        file_path: Path to the file
        sample_size: Number of bytes to sample for detection

    Returns:
        Detected encoding (defaults to 'utf-8' if detection fails)
    """
    try:
        with open(file_path, 'rb') as f:
            raw_data = f.read(sample_size)

        result = chardet.detect(raw_data)
        encoding = result['encoding']
        confidence = result['confidence']

        logger.debug(f"Detected encoding for {file_path}: {encoding} (confidence: {confidence:.2f})")

        # If confidence is too low or encoding is None, default to utf-8
        if encoding is None or confidence < 0.5:
            logger.warning(f"Low confidence ({confidence}) for encoding detection, using utf-8")
            return 'utf-8'

        return encoding

    except Exception as e:
        logger.warning(f"Error detecting encoding for {file_path}: {e}, using utf-8")
        return 'utf-8'


def read_text_file(file_path: str, encoding: Optional[str] = None) -> str:
    """
    Read text file with automatic encoding detection.

    Args:
        file_path: Path to the file
        encoding: Encoding to use (None for auto-detection)

    Returns:
        File content as string

    Raises:
        IOError: If file cannot be read
    """
    if encoding is None:
        encoding = detect_encoding(file_path)

    try:
        with open(file_path, 'r', encoding=encoding) as f:
            content = f.read()
        return content

    except UnicodeDecodeError:
        # Try with utf-8 if specified encoding fails
        logger.warning(f"Failed to read with {encoding}, trying utf-8")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            return content
        except UnicodeDecodeError:
            # Last resort: read with errors='ignore'
            logger.warning("Failed with utf-8, reading with errors='ignore'")
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            return content
