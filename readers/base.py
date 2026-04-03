"""
BaseReader - Interfaccia comune per tutti i data loaders.
Ispirato al pattern BaseReader di LlamaIndex / LlamaHub.
"""

from abc import ABC, abstractmethod
from typing import List
from schema import Document


class BaseReader(ABC):
    """
    Interfaccia base per tutti i reader.
    Ogni reader deve implementare load_data() e restituire una lista di Document.
    """

    @abstractmethod
    def load_data(self, *args, **kwargs) -> List[Document]:
        """
        Carica dati dalla sorgente e restituisce una lista di Document.

        Returns:
            List[Document]: Lista di documenti con text e metadata.
        """
        pass
