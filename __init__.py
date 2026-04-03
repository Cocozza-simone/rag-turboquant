"""
TurboQuant Ollama RAG System

Sistema completo per Retrieval-Augmented Generation con Ollama.
"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .pdf_extractor import PDFExtractor, TextChunk
from .embeddings import EmbeddingManager, OllamaEmbeddings
from .vector_store import FAISSVectorStore, SearchResult
from .rag_engine import OllamaRAG, RAGResponse

__all__ = [
    'PDFExtractor',
    'TextChunk',
    'EmbeddingManager',
    'OllamaEmbeddings',
    'FAISSVectorStore',
    'SearchResult',
    'OllamaRAG',
    'RAGResponse',
]
