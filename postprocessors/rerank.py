"""
RerankPostprocessor - Reranking locale con cross-encoder sentence-transformers.
"""

from typing import List
import numpy as np

from schema import NodeWithScore
from .base import BaseNodePostprocessor


class RerankPostprocessor(BaseNodePostprocessor):
    """
    Reranker basato su cross-encoder di sentence-transformers.
    Di default usa un modello leggero per CPU.
    """

    DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = None, top_n: int = 5):
        self.model_name = model_name or self.DEFAULT_MODEL
        self.top_n = top_n
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                print(f"🔄 Caricamento reranker {self.model_name}...")
                self._model = CrossEncoder(self.model_name)
            except Exception as e:
                raise RuntimeError(f"Impossibile caricare il reranker: {e}")

    def postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query: str = None,
    ) -> List[NodeWithScore]:
        if not nodes or not query:
            return nodes

        self._load_model()
        texts = [n.node.text for n in nodes]
        pairs = [[query, t] for t in texts]
        scores = self._model.predict(pairs)

        # Aggiorna gli score e ordina
        reranked = []
        for node, score in zip(nodes, scores):
            reranked.append(NodeWithScore(node=node.node, score=float(score)))

        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:self.top_n]
