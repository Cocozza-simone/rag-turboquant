"""
BaseNodeParser - Interfaccia comune per il chunking dei documenti.
"""

from abc import ABC, abstractmethod
from typing import List
from schema import Document, TextNode


class BaseNodeParser(ABC):
    """Interfaccia base per tutti i node parser (chunking)."""

    @abstractmethod
    def get_nodes_from_documents(self, documents: List[Document]) -> List[TextNode]:
        """
        Trasforma una lista di Document in una lista di TextNode (chunk).

        Args:
            documents: Lista di Document da splittare.

        Returns:
            List[TextNode]: Lista di nodi di testo.
        """
        pass
