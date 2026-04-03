"""
Readers package - Data connectors ispirati a LlamaHub.
"""

from .base import BaseReader
from .pdf_reader import PDFReader
from .web_reader import WebPageReader
from .wikipedia_reader import WikipediaReader
from .directory_reader import DirectoryReader

__all__ = [
    "BaseReader",
    "PDFReader",
    "WebPageReader",
    "WikipediaReader",
    "DirectoryReader",
]
