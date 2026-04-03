"""
Vector Store Module
Gestisce l'indicizzazione e la ricerca di embeddings con FAISS.
"""

import numpy as np
import faiss
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import pickle
import json


@dataclass
class SearchResult:
    """Risultato di una ricerca vettoriale."""
    chunk_index: int
    score: float
    content: str
    metadata: Dict


class FAISSVectorStore:
    """Vector store basato su FAISS per ricerca efficiente."""
    
    def __init__(self, dimension: int, index_type: str = "flat"):
        """
        Args:
            dimension: Dimensione degli embeddings
            index_type: Tipo di indice FAISS ('flat', 'ivf', 'hnsw')
        """
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.chunks = []  # Store dei chunk originali
        self.metadata = []
        self._is_trained = False
        
    def create_index(self, n_lists: int = None):
        """Crea l'indice FAISS."""
        if self.index_type == "flat":
            # Indice esatto (più lento ma preciso)
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product
            print(f"📊 Creato indice FAISS Flat (dim={self.dimension})")
            
        elif self.index_type == "ivf":
            # Indice IVF (più veloce per grandi dataset)
            n_lists = n_lists or 100
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, 
                self.dimension, 
                n_lists,
                faiss.METRIC_INNER_PRODUCT
            )
            print(f"📊 Creato indice FAISS IVF (lists={n_lists})")
            
        elif self.index_type == "hnsw":
            # HNSW (molto veloce, approssimato)
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
            self.index.hnsw.efConstruction = 40
            print(f"📊 Creato indice FAISS HNSW")
        else:
            raise ValueError(f"Tipo indice non supportato: {self.index_type}")
    
    def add_embeddings(
        self, 
        embeddings: np.ndarray, 
        chunks: List,
        metadata: List[Dict] = None
    ):
        """Aggiunge embeddings all'indice."""
        if self.index is None:
            self.create_index()
        
        # Verifica dimensioni
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Dimensione embedding {embeddings.shape[1]} != "
                f"dimensione indice {self.dimension}"
            )
        
        # Normalizza per similarità coseno
        faiss.normalize_L2(embeddings)
        
        # Addestra l'indice se necessario (IVF)
        if self.index_type == "ivf" and not self._is_trained:
            print("🔧 Addestramento indice IVF...")
            self.index.train(embeddings)
            self._is_trained = True
        
        # Aggiungi all'indice
        self.index.add(embeddings)
        
        # Salva chunk e metadati
        self.chunks.extend(chunks)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{} for _ in chunks])
        
        print(f"✅ Aggiunti {len(embeddings)} vettori all'indice")
        print(f"   Totale vettori: {self.index.ntotal}")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        k: int = 5,
        filter_fn = None
    ) -> List[SearchResult]:
        """
        Cerca i k vettori più simili.
        
        Args:
            query_embedding: Embedding della query
            k: Numero di risultati
            filter_fn: Funzione opzionale per filtrare risultati
        
        Returns:
            Lista di SearchResult ordinati per rilevanza
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        
        # Normalizza query
        query = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Verifica dimensioni
        if query.shape[1] != self.index.d:
            raise ValueError(
                f"Dimensione embedding non corrispondente: "
                f"query={query.shape[1]}, index={self.index.d}. "
                f"Probabilmente l'indice è stato creato con un modello diverso. "
                f"Cancella la cartella vector_store/ e ricrea l'indice."
            )
        
        faiss.normalize_L2(query)
        
        # Cerca
        scores, indices = self.index.search(query, k * 2)  # Prendi più per filtrare
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            
            chunk = self.chunks[idx]
            meta = self.metadata[idx] if idx < len(self.metadata) else {}
            
            # Applica filtro se specificato
            if filter_fn and not filter_fn(chunk, meta):
                continue
            
            results.append(SearchResult(
                chunk_index=int(idx),
                score=float(score),
                content=chunk.content if hasattr(chunk, 'content') else str(chunk),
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
        """Cerca per multiple query."""
        return [self.search(q, k) for q in query_embeddings]
    
    def save(self, directory: str):
        """Salva l'indice e i metadati."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Salva indice FAISS
        index_path = dir_path / "index.faiss"
        faiss.write_index(self.index, str(index_path))
        
        # Salva chunk e metadati
        data = {
            'chunks': self.chunks,
            'metadata': self.metadata,
            'dimension': self.dimension,
            'index_type': self.index_type,
            'ntotal': self.index.ntotal if self.index else 0
        }
        
        data_path = dir_path / "store_data.pkl"
        with open(data_path, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"💾 Vector store salvato in: {directory}")
        print(f"   Indice: {index_path}")
        print(f"   Dati: {data_path}")
    
    def load(self, directory: str) -> 'FAISSVectorStore':
        """Carica l'indice e i metadati."""
        dir_path = Path(directory)
        
        # Carica indice
        index_path = dir_path / "index.faiss"
        self.index = faiss.read_index(str(index_path))
        
        # Carica dati
        data_path = dir_path / "store_data.pkl"
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        
        self.chunks = data['chunks']
        self.metadata = data['metadata']
        self.dimension = data['dimension']
        self.index_type = data['index_type']
        
        print(f"📂 Vector store caricato da: {directory}")
        print(f"   Vettori: {self.index.ntotal}")
        print(f"   Tipo: {self.index_type}")
        
        return self
    
    def get_stats(self) -> Dict:
        """Restituisce statistiche sul vector store."""
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'index_type': self.index_type,
            'chunks_stored': len(self.chunks),
            'metadata_entries': len(self.metadata)
        }


class ChromaVectorStore:
    """Alternative: Vector store con ChromaDB."""
    
    def __init__(self, collection_name: str = "turboquant", persist_dir: str = "./chroma_db"):
        try:
            import chromadb
            self.client = chromadb.PersistentClient(path=persist_dir)
            self.collection = self.client.get_or_create_collection(name=collection_name)
            print(f"📊 ChromaDB collection: {collection_name}")
        except ImportError:
            raise ImportError("chromadb non installato. Esegui: pip install chromadb")
    
    def add_embeddings(
        self, 
        embeddings: np.ndarray, 
        chunks: List,
        metadata: List[Dict] = None
    ):
        """Aggiunge embeddings a ChromaDB."""
        ids = [f"chunk_{i}" for i in range(len(chunks))]
        documents = [c.content if hasattr(c, 'content') else str(c) for c in chunks]
        metas = metadata or [{} for _ in chunks]
        
        # ChromaDB richiede liste
        embeddings_list = embeddings.tolist()
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings_list,
            documents=documents,
            metadatas=metas
        )
        
        print(f"✅ Aggiunti {len(chunks)} documenti a ChromaDB")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[SearchResult]:
        """Cerca in ChromaDB."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=k
        )
        
        search_results = []
        for i in range(len(results['ids'][0])):
            search_results.append(SearchResult(
                chunk_index=int(results['ids'][0][i].replace('chunk_', '')),
                score=results['distances'][0][i],
                content=results['documents'][0][i],
                metadata=results['metadatas'][0][i] if results['metadatas'] else {}
            ))
        
        return search_results


def main():
    """Demo del vector store."""
    print("="*60)
    print("TEST VECTOR STORE")
    print("="*60)
    
    # Crea embeddings di esempio
    dim = 128
    n_vectors = 1000
    
    print(f"\nGenerando {n_vectors} vettori casuali (dim={dim})...")
    embeddings = np.random.randn(n_vectors, dim).astype(np.float32)
    
    # Crea chunk fittizi
    class FakeChunk:
        def __init__(self, i):
            self.content = f"Questo è il contenuto del chunk numero {i}"
            self.chunk_index = i
    
    chunks = [FakeChunk(i) for i in range(n_vectors)]
    
    # Test FAISS
    print("\n1️⃣  Test FAISS Flat Index")
    store = FAISSVectorStore(dimension=dim, index_type="flat")
    store.add_embeddings(embeddings, chunks)
    
    # Cerca
    query = np.random.randn(dim).astype(np.float32)
    results = store.search(query, k=5)
    
    print(f"\n🔍 Risultati ricerca:")
    for i, r in enumerate(results):
        print(f"   {i+1}. Score: {r.score:.4f} | {r.content[:50]}...")
    
    # Salva e carica
    print("\n💾 Test salvataggio/caricamento...")
    store.save("./test_store")
    
    new_store = FAISSVectorStore(dimension=dim)
    new_store.load("./test_store")
    
    stats = new_store.get_stats()
    print(f"📊 Stats: {stats}")
    
    # Pulizia
    import shutil
    shutil.rmtree("./test_store", ignore_errors=True)


if __name__ == "__main__":
    main()
