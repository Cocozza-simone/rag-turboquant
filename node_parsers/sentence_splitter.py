"""
SentenceSplitter - Chunking che rispetta i confini delle frasi.
Usa nltk per la tokenizzazione delle frasi.
"""

from typing import List

from schema import Document, TextNode
from .base import BaseNodeParser


class SentenceSplitter(BaseNodeParser):
    """
    Splitta i documenti in chunk rispettando i confini delle frasi.
    Simile al SentenceSplitter di LlamaIndex.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._ensure_nltk()

    def _ensure_nltk(self):
        try:
            import nltk
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            import nltk
            nltk.download("punkt", quiet=True)

    def get_nodes_from_documents(self, documents: List[Document]) -> List[TextNode]:
        from nltk.tokenize import sent_tokenize
        nodes = []
        for doc in documents:
            sentences = sent_tokenize(doc.text)
            current_chunk = []
            current_length = 0

            for sentence in sentences:
                sentence_length = len(sentence)
                if current_length + sentence_length > self.chunk_size and current_chunk:
                    # Flush current chunk
                    chunk_text = " ".join(current_chunk)
                    nodes.append(self._create_node(chunk_text, doc))
                    # Prepare overlap
                    overlap_text = " ".join(self._get_overlap(current_chunk))
                    current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                    current_length = len(overlap_text) + sentence_length if overlap_text else sentence_length
                else:
                    current_chunk.append(sentence)
                    current_length += sentence_length + 1  # +1 per lo spazio

            if current_chunk:
                chunk_text = " ".join(current_chunk)
                nodes.append(self._create_node(chunk_text, doc))

        return nodes

    def _create_node(self, text: str, doc: Document) -> TextNode:
        return TextNode(
            text=text.strip(),
            metadata=dict(doc.metadata),
            source_document_id=doc.id_,
        )

    def _get_overlap(self, sentences: List[str]) -> List[str]:
        """Restituisce le frasi da tenere per l'overlap."""
        overlap = []
        total_len = 0
        # Partiamo dalla fine e andiamo indietro fino a raggiungere chunk_overlap
        for s in reversed(sentences):
            if total_len + len(s) > self.chunk_overlap:
                break
            overlap.insert(0, s)
            total_len += len(s) + 1
        return overlap
