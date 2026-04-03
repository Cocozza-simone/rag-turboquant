"""
Vector Store Module - OPTIMIZED VERSION
Usa FAISS HNSW per ricerca veloce e supporta indici ibridi.
"""

import numpy as np
import faiss
from typing import List, Dict, Optional, Callable, Union
from dataclasses import dataclass
from pathlib import Path
import pickle
import json
import time


@dataclass
class SearchResult:
    """Risultato di una ricerca vettoriale."""
    chunk_index: int
    score: float
    content: str
    metadata: Dict


class FAISSVectorStoreFast:
    """
    Vector store ottimizzato con FAISS HNSW.
    HNSW è molto più veloce di Flat per grandi dataset.
    """
    
    def __init__(
        self, 
        dimension: int = 768,
        index_type: str = "hnsw",  # "flat", "hnsw", "ivf"
        nlist: int = 100,  # Per IVF
        M: int = 16,  # Per HNSW
        efConstruction: int = 200,  # Per HNSW
    ):
        """
        Args:
            dimension: Dimensione vettori
            index_type: Tipo indice FAISS
            nlist: Numero centroidi per IVF
            M: Parametro connessioni HNSW
            efConstruction: Parametro qualità HNSW
        """
        self.dimension = dimension
        self.index_type = index_type
        self.nlist = nlist
        self.M = M
        self.efConstruction = efConstruction
        self.index = None
        self.chunks = []
        self.metadata = []
        self.is_trained = False
        
        # Crea indice vuoto
        self._create_index()
    
    def _create_index(self):
        """Crea l'indice FAISS appropriato."""
        if self.index_type == "flat":
            # Indice esaustivo (lento per grandi dataset)
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner Product
            print(f"📊 Index: Flat (esatto, lento per grandi dataset)")
            
        elif self.index_type == "hnsw":
            # HNSW: molto veloce, buona precisione
            self.index = faiss.IndexHNSWFlat(self.dimension, self.M)
            self.index.hnsw.efConstruction = self.efConstruction
            print(f"📊 Index: HNSW (veloce, M={self.M}, efConstruction={self.efConstruction})")
            
        elif self.index_type == "ivf":
            # IVF: buon compromesso velocità/precisione
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            print(f"📊 Index: IVF (nlist={self.nlist}, richiede training)")
        
        else:
            raise ValueError(f"Tipo indice non supportato: {self.index_type}")
    
    def add_embeddings(
        self, 
        embeddings: np.ndarray, 
        chunks: List,
        metadata: Optional[List[Dict]] = None
    ):
        """
        Aggiunge embeddings all'indice.
        
        Args:
            embeddings: Array (N, dimension)
            chunks: Lista di chunk di testo
            metadata: Metadati opzionali per ogni chunk
        """
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Dimensione non corrisponde: {embeddings.shape[1]} vs {self.dimension}"
            )
        
        embeddings = embeddings.astype(np.float32)
        
        # Normalizza per ricerca coseno
        faiss.normalize_L2(embeddings)
        
        # Training per IVF
        if self.index_type == "ivf" and not self.is_trained:
            print("🎯 Training indice IVF...")
            self.index.train(embeddings)
            self.is_trained = True
        
        # Aggiungi all'indice
        start_idx = self.index.ntotal if self.index else 0
        self.index.add(embeddings)
        
        # Salva chunks e metadati
        self.chunks.extend(chunks)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{} for _ in chunks])
        
        print(f"✅ Aggiunti {len(chunks)} vettori (totale: {self.index.ntotal})")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5,
        filter_fn: Callable = None,
        efSearch: int = 64  # Solo per HNSW
    ) -> List[SearchResult]:
        """
        Cerca i k vettori più simili.
        
        Args:
            query_embedding: Embedding della query
            k: Numero risultati
            filter_fn: Funzione filtro opzionale
            efSearch: Parametro per HNSW (più alto = più preciso)
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Configura HNSW per ricerca più precisa
        if self.index_type == "hnsw" and hasattr(self.index, 'hnsw'):
            self.index.hnsw.efSearch = efSearch
        
        # Prepara query
        query = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Verifica dimensioni
        if query.shape[1] != self.index.d:
            raise ValueError(
                f"Dimensione embedding non corrisponde: "
                f"query={query.shape[1]}, index={self.index.d}. "
                f"Ricrea l'indice con il modello corretto."
            )
        
        faiss.normalize_L2(query)
        
        # Cerca (prendi più risultati per filtrare)
        search_k = min(k * 3, self.index.ntotal) if filter_fn else k
        scores, indices = self.index.search(query, search_k)
        
        # Costruisci risultati
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            
            chunk = self.chunks[idx]
            meta = self.metadata[idx] if idx < len(self.metadata) else {}
            
            # Applica filtro
            if filter_fn and not filter_fn(chunk, meta):
                continue
            
            results.append(SearchResult(
                chunk_index=int(idx),
                score=float(score),
                content=(chunk.content if hasattr(chunk, 'content') else (chunk.text if hasattr(chunk, 'text') else str(chunk))),
                metadata=meta
            ))
            
            if len(results) >= k:
                break
        
        return results
    
    def batch_search(
        self,
        query_embeddings: np.ndarray,
        k: int = 5
    ) -> List[List[SearchResult]]:
        """
        Ricerca batch per multiple query (più efficiente).
        
        Args:
            query_embeddings: Array (N, dimension)
            k: Numero risultati per query
        """
        if self.index is None or self.index.ntotal == 0:
            return [[] for _ in range(len(query_embeddings))]
        
        queries = query_embeddings.astype(np.float32)
        faiss.normalize_L2(queries)
        
        scores, indices = self.index.search(queries, k)
        
        all_results = []
        for query_scores, query_indices in zip(scores, indices):
            results = []
            for score, idx in zip(query_scores, query_indices):
                if idx < 0 or idx >= len(self.chunks):
                    continue
                chunk = self.chunks[idx]
                meta = self.metadata[idx] if idx < len(self.metadata) else {}
                results.append(SearchResult(
                    chunk_index=int(idx),
                    score=float(score),
                    content=chunk.content if hasattr(chunk, 'content') else str(chunk),
                    metadata=meta
                ))
            all_results.append(results)
        
        return all_results
    
    def save(self, directory: str):
        """Salva l'indice e i metadati."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        
        # Salva indice FAISS
        index_path = directory / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        # Converti chunks a dizionari per serializzazione
        chunks_data = []
        for chunk in self.chunks:
            if hasattr(chunk, '_asdict'):  # namedtuple
                chunks_data.append(chunk._asdict())
            elif hasattr(chunk, '__dict__'):  # oggetto
                chunks_data.append(chunk.__dict__)
            else:  # già dizionario
                chunks_data.append(dict(chunk) if isinstance(chunk, dict) else {'content': str(chunk)})
        
        # Salva metadati
        metadata_path = directory / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'chunks': chunks_data,
                'metadata': self.metadata,
                'dimension': self.dimension,
                'index_type': self.index_type,
                'ntotal': self.index.ntotal if self.index else 0
            }, f)
        
        print(f"💾 Vector store salvato in: {directory}")
        print(f"   Vettori: {self.index.ntotal if self.index else 0}")
    
    def load(self, directory: str):
        """Carica l'indice e i metadati."""
        directory = Path(directory)
        
        # Carica indice
        index_path = directory / "index.faiss"
        if not index_path.exists():
            raise FileNotFoundError(f"Indice non trovato: {index_path}")
        
        self.index = faiss.read_index(str(index_path))
        
        # Carica metadati
        metadata_path = directory / "metadata.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            chunks_data = data['chunks']
            self.metadata = data['metadata']
            self.dimension = data['dimension']
            self.index_type = data.get('index_type', 'flat')
        
        # Ricostruisci oggetti chunk
        self.chunks = []
        for c in chunks_data:
            if isinstance(c, dict):
                # Converti dict a SimpleNamespace per accesso attributi
                from types import SimpleNamespace
                self.chunks.append(SimpleNamespace(**c))
            else:
                self.chunks.append(c)
        
        print(f"📂 Vector store caricato:")
        print(f"   Vettori: {self.index.ntotal}")
        print(f"   Tipo: {self.index_type}")
    
    def get_stats(self) -> Dict:
        """Statistiche dell'indice."""
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "chunks": len(self.chunks)
        }


# Backward compatibility
FAISSVectorStore = FAISSVectorStoreFast


if __name__ == "__main__":
    # Test performance
    print("="*60)
    print("TEST VECTOR STORE VELOCE")
    print("="*60)
    
    dimension = 768
    n_vectors = 10000
    
    # Genera dati random
    print(f"\nGenerando {n_vectors} vettori random...")
    vectors = np.random.randn(n_vectors, dimension).astype(np.float32)
    chunks = [f"Chunk {i}" for i in range(n_vectors)]
    
    # Test HNSW
    print("\n1️⃣  Test HNSW:")
    store = FAISSVectorStoreFast(dimension=dimension, index_type="hnsw")
    store.add_embeddings(vectors, chunks)
    
    # Test ricerca
    query = np.random.randn(dimension).astype(np.float32)
    
    start = time.time()
    for _ in range(100):
        results = store.search(query, k=5)
    elapsed = time.time() - start
    print(f"   100 ricerche in {elapsed:.3f}s ({elapsed/100*1000:.2f}ms/query)")
    
    # Test Flat per confronto
    print("\n2️⃣  Test Flat (confronto):")
    store_flat = FAISSVectorStoreFast(dimension=dimension, index_type="flat")
    store_flat.add_embeddings(vectors, chunks)
    
    start = time.time()
    for _ in range(100):
        results = store_flat.search(query, k=5)
    elapsed = time.time() - start
    print(f"   100 ricerche in {elapsed:.3f}s ({elapsed/100*1000:.2f}ms/query)")
