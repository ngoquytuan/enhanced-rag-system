"""Vietnamese text preprocessing utilities.

This module provides text preprocessing specifically optimized for Vietnamese language,
including normalization, cleaning, and text splitting strategies.
"""

import re
import unicodedata
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class VietnameseTextProcessor:
    """Processor for Vietnamese text with normalization and cleaning capabilities."""

    # Vietnamese diacritics normalization
    VIETNAMESE_CHARS = "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"

    # Vietnamese sentence endings
    SENTENCE_ENDINGS = r'[.!?…]+[\s\n]+'

    def __init__(self,
                 normalize_unicode: bool = True,
                 remove_extra_whitespace: bool = True,
                 preserve_newlines: bool = False):
        """
        Initialize Vietnamese text processor.

        Args:
            normalize_unicode: Whether to normalize Unicode characters (NFC normalization)
            remove_extra_whitespace: Whether to remove extra whitespace
            preserve_newlines: Whether to preserve newline characters
        """
        self.normalize_unicode = normalize_unicode
        self.remove_extra_whitespace = remove_extra_whitespace
        self.preserve_newlines = preserve_newlines

    def normalize(self, text: str) -> str:
        """
        Normalize Vietnamese text.

        Args:
            text: Input text

        Returns:
            Normalized text
        """
        if not text:
            return ""

        # Unicode normalization (NFC - composed form, better for Vietnamese)
        if self.normalize_unicode:
            text = unicodedata.normalize('NFC', text)

        # Remove extra whitespace
        if self.remove_extra_whitespace:
            if self.preserve_newlines:
                # Remove extra spaces but keep newlines
                lines = text.split('\n')
                lines = [' '.join(line.split()) for line in lines]
                text = '\n'.join(lines)
            else:
                # Remove all extra whitespace including newlines
                text = ' '.join(text.split())

        return text.strip()

    def clean(self, text: str,
              remove_urls: bool = True,
              remove_emails: bool = True,
              remove_special_chars: bool = False) -> str:
        """
        Clean Vietnamese text by removing unwanted elements.

        Args:
            text: Input text
            remove_urls: Remove URLs
            remove_emails: Remove email addresses
            remove_special_chars: Remove special characters (keeps Vietnamese chars)

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove URLs
        if remove_urls:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
            text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)

        # Remove emails
        if remove_emails:
            text = re.sub(r'\S+@\S+', '', text)

        # Remove special characters but keep Vietnamese, alphanumeric, and basic punctuation
        if remove_special_chars:
            pattern = f'[^a-zA-Z0-9{self.VIETNAMESE_CHARS}\\s.,!?;:()\[\]{{}}"\'\\-]'
            text = re.sub(pattern, '', text)

        return self.normalize(text)

    def split_sentences(self, text: str) -> List[str]:
        """
        Split Vietnamese text into sentences.

        Vietnamese sentence splitting is more complex than English due to:
        - Different punctuation usage
        - Abbreviations
        - Ellipsis usage

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        if not text:
            return []

        # Normalize first
        text = self.normalize(text)

        # Split by sentence endings
        sentences = re.split(self.SENTENCE_ENDINGS, text)

        # Clean and filter empty sentences
        sentences = [s.strip() for s in sentences if s.strip()]

        return sentences

    def split_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs (by double newlines or more).

        Args:
            text: Input text

        Returns:
            List of paragraphs
        """
        if not text:
            return []

        # Split by multiple newlines
        paragraphs = re.split(r'\n\s*\n', text)

        # Clean and filter
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        return paragraphs

    def preprocess(self, text: str,
                   clean_text: bool = True,
                   **clean_kwargs) -> str:
        """
        Full preprocessing pipeline for Vietnamese text.

        Args:
            text: Input text
            clean_text: Whether to clean the text
            **clean_kwargs: Additional arguments for clean() method

        Returns:
            Preprocessed text
        """
        if not text:
            return ""

        # Clean if requested
        if clean_text:
            text = self.clean(text, **clean_kwargs)
        else:
            text = self.normalize(text)

        return text

    @staticmethod
    def is_vietnamese(text: str, threshold: float = 0.3) -> bool:
        """
        Check if text contains Vietnamese characters.

        Args:
            text: Input text
            threshold: Minimum ratio of Vietnamese chars to total chars

        Returns:
            True if text is likely Vietnamese
        """
        if not text:
            return False

        # Count Vietnamese specific characters
        vietnamese_chars = set(VietnameseTextProcessor.VIETNAMESE_CHARS)
        text_chars = set(text.lower())

        # Count Vietnamese chars in text
        vn_char_count = sum(1 for c in text if c in vietnamese_chars)

        # Count total alphabetic chars
        alpha_count = sum(1 for c in text if c.isalpha())

        if alpha_count == 0:
            return False

        # Calculate ratio
        ratio = vn_char_count / alpha_count

        return ratio >= threshold


class VietnameseTextSplitter:
    """
    Text splitter optimized for Vietnamese documents.

    Unlike English, Vietnamese:
    - Uses spaces between syllables, not words
    - Has different sentence structures
    - Requires different chunking strategies
    """

    def __init__(self,
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200,
                 separator: str = "\n\n"):
        """
        Initialize Vietnamese text splitter.

        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Number of overlapping characters between chunks
            separator: Primary separator for splitting (default: paragraph breaks)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
        self.processor = VietnameseTextProcessor()

    def split_text(self, text: str) -> List[str]:
        """
        Split Vietnamese text into chunks.

        Strategy:
        1. Try to split by paragraphs first
        2. If paragraphs are too large, split by sentences
        3. If sentences are too large, split by character count

        Args:
            text: Input text

        Returns:
            List of text chunks
        """
        if not text:
            return []

        # Normalize text first
        text = self.processor.normalize(text)

        # If text is smaller than chunk size, return as is
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []

        # Split by separator (paragraphs)
        splits = text.split(self.separator)

        current_chunk = ""

        for split in splits:
            # If adding this split would exceed chunk size
            if len(current_chunk) + len(split) + len(self.separator) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())

                    # Add overlap from the end of current chunk
                    if self.chunk_overlap > 0 and len(current_chunk) > self.chunk_overlap:
                        overlap = current_chunk[-self.chunk_overlap:]
                        current_chunk = overlap + self.separator + split
                    else:
                        current_chunk = split
                else:
                    # Split is larger than chunk_size, need to split further
                    sub_chunks = self._split_large_text(split)
                    chunks.extend(sub_chunks[:-1])
                    current_chunk = sub_chunks[-1] if sub_chunks else ""
            else:
                # Add to current chunk
                if current_chunk:
                    current_chunk += self.separator + split
                else:
                    current_chunk = split

        # Add the last chunk
        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def _split_large_text(self, text: str) -> List[str]:
        """
        Split large text that exceeds chunk_size.

        Args:
            text: Text to split

        Returns:
            List of chunks
        """
        # Try splitting by sentences first
        sentences = self.processor.split_sentences(text)

        if not sentences:
            # Fallback to character-based splitting
            return self._split_by_characters(text)

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            if len(sentence) > self.chunk_size:
                # Sentence itself is too large, split by characters
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""

                char_chunks = self._split_by_characters(sentence)
                chunks.extend(char_chunks)
            elif len(current_chunk) + len(sentence) + 1 > self.chunk_size:
                # Adding sentence would exceed chunk size
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks if chunks else [text]

    def _split_by_characters(self, text: str) -> List[str]:
        """
        Split text by character count as a last resort.

        Args:
            text: Text to split

        Returns:
            List of chunks
        """
        chunks = []

        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            chunks.append(chunk)

        return chunks
