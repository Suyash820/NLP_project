"""
utils/preprocess.py
-------------------
Text preprocessing utilities for the Toxic Comment Detector.
Handles cleaning, tokenization, stopword removal, and toxic word highlighting.
"""

import re
import string
import nltk
from typing import List, Set

# ---------------------------------------------------------------------------
# NLTK resource bootstrap
# ---------------------------------------------------------------------------

def load_nltk_resources() -> None:
    """Download required NLTK corpora if not already present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for path, pkg in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


# Run on import
load_nltk_resources()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ---------------------------------------------------------------------------
# Toxic word lexicon (lightweight, no external file needed)
# ---------------------------------------------------------------------------

TOXIC_LEXICON: Set[str] = {
    "idiot", "stupid", "dumb", "moron", "hate", "kill", "die", "ugly",
    "loser", "trash", "garbage", "worthless", "disgusting", "horrible",
    "terrible", "awful", "pathetic", "fool", "jerk", "freak", "retard",
    "crap", "shut up", "shut", "scum", "creep", "filth", "rotten",
    "pig", "rat", "snake", "vile", "nasty", "gross",
}

# ---------------------------------------------------------------------------
# Core preprocessing functions
# ---------------------------------------------------------------------------

def remove_html_tags(text: str) -> str:
    """Strip HTML/XML tags from text."""
    return re.sub(r"<[^>]+>", " ", text)


def remove_urls(text: str) -> str:
    """Remove URLs and hyperlinks."""
    return re.sub(r"http\S+|www\.\S+", " ", text)


def clean_text(text: str) -> str:
    """
    Full cleaning pipeline:
    1. Lowercase
    2. Remove HTML tags
    3. Remove URLs
    4. Remove punctuation and special characters
    5. Remove digits
    6. Collapse whitespace

    Args:
        text: Raw input string.

    Returns:
        Cleaned string, lowercase, no punctuation.
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = remove_html_tags(text)
    text = remove_urls(text)
    # Remove punctuation and special characters (keep letters and spaces)
    text = re.sub(r"[^a-z\s]", " ", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str) -> str:
    """
    Remove English stopwords from cleaned text.

    Args:
        text: Pre-cleaned text string.

    Returns:
        Text with stopwords removed.
    """
    stop_words = set(stopwords.words("english"))
    tokens = text.split()
    filtered = [t for t in tokens if t not in stop_words]
    return " ".join(filtered)


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into a list of word tokens.

    Args:
        text: Input text string.

    Returns:
        List of word tokens.
    """
    return word_tokenize(text)


def full_preprocess(text: str, remove_stops: bool = True) -> str:
    """
    End-to-end preprocessing: clean → (optionally) remove stopwords.

    Args:
        text: Raw input text.
        remove_stops: Whether to remove stopwords.

    Returns:
        Preprocessed text string suitable for TF-IDF vectorisation.
    """
    text = clean_text(text)
    if remove_stops:
        text = remove_stopwords(text)
    return text


# ---------------------------------------------------------------------------
# Toxic word highlighting
# ---------------------------------------------------------------------------

def highlight_toxic_words(text: str, lexicon: Set[str] = None) -> str:
    """
    Wrap toxic words in the input text with an HTML <mark> span for display.

    Args:
        text: Original (raw) input text.
        lexicon: Set of toxic words to highlight. Defaults to TOXIC_LEXICON.

    Returns:
        HTML string with toxic words highlighted.
    """
    if lexicon is None:
        lexicon = TOXIC_LEXICON

    words = text.split()
    highlighted = []
    for word in words:
        clean_word = re.sub(r"[^a-z]", "", word.lower())
        if clean_word in lexicon:
            highlighted.append(
                f'<mark style="background-color:#ff4b4b;color:white;'
                f'border-radius:3px;padding:0 3px;">{word}</mark>'
            )
        else:
            highlighted.append(word)
    return " ".join(highlighted)
