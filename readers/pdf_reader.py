"""
PDF Reader - Adapter per l'estrattore PDF esistente.
"""

from pathlib import Path
from typing import List

from schema import Document
from .base import BaseReader
from pdf_extractor import PDFExtractor


class PDFReader(BaseReader):
    """Reader per file PDF. Wrappa il PDFExtractor esistente."""

    def load_data(self, file_path: str) -> List[Document]:
        """Carica un PDF e restituisce un Document per pagina."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF non trovato: {path}")

        extractor = PDFExtractor(str(path))
        extractor.load()

        documents = []
        for page_num in range(len(extractor.doc)):
            page = extractor.doc[page_num]
            text = page.get_text()
            if text.strip():
                documents.append(Document(
                    text=text,
                    metadata={
                        "source": path.name,
                        "file_path": str(path),
                        "page_label": page_num + 1,
                        "page": page_num + 1,
                    },
                    id_=f"{path.name}_page_{page_num + 1}"
                ))

        extractor.close()
        return documents
