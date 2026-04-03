"""
SimilarityPostprocessor - Filtra i nodi per soglia minima di similarità.
"""

from typing import List

from schema import NodeWithScore
from .base import BaseNodePostprocessor


class SimilarityPostprocessor(BaseNodePostprocessor):
    """Filtra i risultati di retrieval che hanno score inferiore alla soglia."""

    def __init__(self, similarity_cutoff: float = 0.5):
        self.similarity_cutoff = similarity_cutoff

    def postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query: str = None,
    ) -> List[NodeWithScore]:
        return [n for n in nodes if n.score >= self.similarity_cutoff]
