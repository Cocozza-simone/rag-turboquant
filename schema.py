"""
Schema modulare ispirato a LlamaIndex.
Definisce Document, TextNode e NodeWithScore per un sistema RAG estensibile.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import uuid


@dataclass
class Document:
    """Rappresenta un documento sorgente."""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    id_: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class TextNode:
    """Rappresenta un nodo di testo (chunk) con metadati."""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    id_: str = field(default_factory=lambda: str(uuid.uuid4()))
    source_document_id: Optional[str] = None

    @property
    def content(self) -> str:
        """Alias per compatibilità con vector store esistente."""
        return self.text

    def __str__(self) -> str:
        return self.text


@dataclass
class NodeWithScore:
    """Nodo con un punteggio di rilevanza."""
    node: TextNode
    score: float = 0.0

    @property
    def text(self) -> str:
        return self.node.text

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.node.metadata

    @property
    def content(self) -> str:
        return self.node.content
