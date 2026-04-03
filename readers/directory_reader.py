"""
Directory Reader - Carica tutti i file supportati da una directory.
"""

from pathlib import Path
from typing import List, Optional

from schema import Document
from .base import BaseReader
from .pdf_reader import PDFReader


class DirectoryReader(BaseReader):
    """Reader per directory locali. Supporta PDF, TXT, MD, HTML."""

    DEFAULT_EXTS = [".pdf", ".txt", ".md", ".markdown", ".html", ".htm"]

    def __init__(
        self,
        input_dir: str,
        recursive: bool = True,
        required_exts: Optional[List[str]] = None,
        exclude_hidden: bool = True,
    ):
        self.input_dir = Path(input_dir)
        self.recursive = recursive
        self.required_exts = required_exts or self.DEFAULT_EXTS
        self.exclude_hidden = exclude_hidden

    def load_data(self) -> List[Document]:
        """Carica tutti i file supportati dalla directory."""
        if not self.input_dir.exists():
            raise FileNotFoundError(f"Directory non trovata: {self.input_dir}")

        pattern = "**/*" if self.recursive else "*"
        files = sorted(self.input_dir.glob(pattern))

        documents = []
        for file_path in files:
            if not file_path.is_file():
                continue
            if self.exclude_hidden and file_path.name.startswith("."):
                continue
            if file_path.suffix.lower() not in self.required_exts:
                continue

            docs = self._load_file(file_path)
            documents.extend(docs)

        print(f"📂 DirectoryReader: caricati {len(documents)} documenti da {self.input_dir}")
        return documents

    def _load_file(self, file_path: Path) -> List[Document]:
        """Dispatch al reader appropriato per estensione."""
        ext = file_path.suffix.lower()

        if ext == ".pdf":
            reader = PDFReader()
            return reader.load_data(str(file_path))

        if ext in (".txt", ".md", ".markdown", ".html", ".htm"):
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            return [Document(
                text=text,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path),
                    "page": 1,
                },
                id_=f"file_{file_path.name}"
            )]

        return []
