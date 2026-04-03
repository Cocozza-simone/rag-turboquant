"""
BaseNodePostprocessor - Interfaccia per post-processing dei risultati di retrieval.
"""

from abc import ABC, abstractmethod
from typing import List
from schema import NodeWithScore


class BaseNodePostprocessor(ABC):
    """Interfaccia base per i postprocessor dei nodi recuperati."""

    @abstractmethod
    def postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query: str = None,
    ) -> List[NodeWithScore]:
        """
        Applica post-processing a una lista di nodi recuperati.

        Args:
            nodes: Lista di NodeWithScore dalla retrieval.
            query: Query originale (utile per reranker).

        Returns:
            List[NodeWithScore]: Lista filtrata/riordinata di nodi.
        """
        pass
