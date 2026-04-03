"""
CharacterSplitter - Chunking per caratteri con sovrapposizione.
Equivalente al metodo legacy usato nel progetto.
"""

from typing import List

from schema import Document, TextNode
from .base import BaseNodeParser


class CharacterSplitter(BaseNodeParser):
    """
    Splitta i documenti in chunk di lunghezza fissa (in caratteri).
    Cerca di rispettare i confini naturali (punto o a capo).
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def get_nodes_from_documents(self, documents: List[Document]) -> List[TextNode]:
        nodes = []
        for doc in documents:
            text = doc.text
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))

                if end < len(text):
                    # Cerca punto finale frase
                    natural_break = text.rfind('. ', start, end)
                    if natural_break > start + self.chunk_size // 2:
                        end = natural_break + 1
                    else:
                        # Cerca a capo
                        natural_break = text.rfind('\n', start, end)
                        if natural_break > start + self.chunk_size // 2:
                            end = natural_break

                chunk_text = text[start:end].strip()
                if chunk_text:
                    nodes.append(TextNode(
                        text=chunk_text,
                        metadata=dict(doc.metadata),
                        source_document_id=doc.id_,
                    ))

                start = end - self.chunk_overlap if end < len(text) else end

        return nodes
