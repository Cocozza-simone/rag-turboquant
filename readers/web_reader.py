"""
Web Page Reader - Scarica e parsa pagine web.
"""

import requests
from typing import List

from schema import Document
from .base import BaseReader


class WebPageReader(BaseReader):
    """Reader per pagine web. Usa requests e una semplice estrazione testo."""

    def __init__(self, html_to_text: bool = True):
        self.html_to_text = html_to_text

    def load_data(self, urls: List[str]) -> List[Document]:
        """Carica una lista di URL e restituisce i Document."""
        documents = []
        for url in urls:
            try:
                response = requests.get(url, timeout=15, headers={
                    "User-Agent": "Mozilla/5.0 (compatible; TurboQuantRAG/1.0)"
                })
                response.raise_for_status()
                text = response.text
                if self.html_to_text:
                    text = self._html_to_text(text)
                documents.append(Document(
                    text=text,
                    metadata={
                        "source": url,
                        "url": url,
                    },
                    id_=f"web_{hash(url) & 0xFFFFFFFF}"
                ))
            except Exception as e:
                print(f"⚠️ Errore caricamento {url}: {e}")
        return documents

    def _html_to_text(self, html: str) -> str:
        """Estrazione testo semplice da HTML."""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            # Rimuovi script e style
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            return soup.get_text(separator="\n", strip=True)
        except ImportError:
            # Fallback naive
            import re
            text = re.sub(r'<[^>]+>', '', html)
            return text.strip()
