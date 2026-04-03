"""
Wikipedia Reader - Ricerca e caricamento pagine Wikipedia.
"""

from typing import List

from schema import Document
from .base import BaseReader


class WikipediaReader(BaseReader):
    """Reader per Wikipedia. Supporta ricerca per query o titolo esatto."""

    def __init__(self, lang: str = "it"):
        self.lang = lang

    def load_data(self, pages: List[str], auto_suggest: bool = True) -> List[Document]:
        """
        Carica pagine Wikipedia.
        Args:
            pages: Lista di titoli o query di ricerca.
            auto_suggest: Se True, Wikipedia cerca la pagina più simile.
        """
        try:
            import wikipedia
        except ImportError:
            raise ImportError("Installa wikipedia: pip install wikipedia")

        wikipedia.set_lang(self.lang)
        documents = []

        for page in pages:
            try:
                wiki_page = wikipedia.page(page, auto_suggest=auto_suggest)
                documents.append(Document(
                    text=wiki_page.content,
                    metadata={
                        "source": f"Wikipedia - {wiki_page.title}",
                        "url": wiki_page.url,
                        "page": wiki_page.pageid,
                    },
                    id_=f"wiki_{wiki_page.pageid}"
                ))
            except Exception as e:
                print(f"⚠️ Errore Wikipedia '{page}': {e}")

        return documents

    def search(self, query: str, results: int = 3) -> List[str]:
        """Restituisce i titoli delle pagine più rilevanti per la query."""
        try:
            import wikipedia
            wikipedia.set_lang(self.lang)
            return wikipedia.search(query, results=results)
        except Exception as e:
            print(f"⚠️ Errore ricerca Wikipedia '{query}': {e}")
            return []

    def summary(self, query: str, sentences: int = 5, auto_suggest: bool = True) -> str:
        """Restituisce un riassunto della pagina più rilevante."""
        try:
            import wikipedia
            wikipedia.set_lang(self.lang)
            return wikipedia.summary(query, sentences=sentences, auto_suggest=auto_suggest)
        except Exception as e:
            print(f"⚠️ Errore summary Wikipedia '{query}': {e}")
            return ""
