"""
Embeddings Module
Gestisce la creazione di embeddings usando Ollama o modelli locali.
"""

import numpy as np
from typing import List, Union, Optional
import requests
import json
import time
from pathlib import Path
import pickle


class OllamaEmbeddings:
    """Client per embeddings via Ollama API."""
    
    DEFAULT_MODEL = "nomic-embed-text"
    DEFAULT_URL = "http://localhost:11434"
    
    def __init__(
        self, 
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_URL,
        timeout: int = 120
    ):
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self._check_connection()
    
    def _check_connection(self):
        """Verifica la connessione con Ollama."""
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                print(f"✅ Connesso a Ollama ({self.base_url})")
                print(f"   Modelli disponibili: {len(model_names)}")
                
                # Verifica se il modello per embeddings è disponibile
                if self.model not in model_names and not any(self.model in m for m in model_names):
                    print(f"⚠️  Modello '{self.model}' non trovato.")
                    print(f"   Scaricalo con: ollama pull {self.model}")
            else:
                print(f"⚠️  Ollama risponde con status {response.status_code}")
        except requests.exceptions.ConnectionError:
            print(f"❌ Impossibile connettersi a Ollama su {self.base_url}")
            print("   Assicurati che Ollama sia in esecuzione:")
            print("   - Linux/Mac: ollama serve")
            print("   - Windows: avvia l'app Ollama")
            raise ConnectionError(f"Ollama non disponibile su {self.base_url}")
    
    def embed(self, text: str) -> np.ndarray:
        """Genera embedding per un singolo testo."""
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={
                "model": self.model,
                "prompt": text
            },
            timeout=self.timeout
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"Errore embedding: {response.text}")
        
        embedding = response.json()['embedding']
        return np.array(embedding, dtype=np.float32)
    
    def embed_batch(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """Genera embeddings per una lista di testi."""
        embeddings = []
        
        iterator = range(0, len(texts), batch_size)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(iterator, desc="🔮 Generando embeddings")
            except ImportError:
                pass
        
        for i in iterator:
            batch = texts[i:i + batch_size]
            batch_embeddings = []
            
            for text in batch:
                try:
                    emb = self.embed(text)
                    batch_embeddings.append(emb)
                except Exception as e:
                    print(f"\n⚠️  Errore su testo: {str(e)[:50]}")
                    # Crea embedding zero come fallback
                    batch_embeddings.append(np.zeros(self.get_dimension()))
                
                # Piccola pausa per non sovraccaricare
                time.sleep(0.01)
            
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings, dtype=np.float32)
    
    def get_dimension(self) -> int:
        """Restituisce la dimensione degli embeddings."""
        # Dimensioni comuni per modelli Ollama
        dimensions = {
            "nomic-embed-text": 768,
            "mxbai-embed-large": 1024,
            "snowflake-arctic-embed": 1024,
            "all-minilm": 384,
        }
        return dimensions.get(self.model, 768)


class SentenceTransformerEmbeddings:
    """Alternative: embeddings con sentence-transformers (senza Ollama)."""
    
    DEFAULT_MODEL = "all-MiniLM-L6-v2"
    
    def __init__(self, model_name: str = DEFAULT_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
            print(f"🔮 Caricando modello: {model_name}")
            self.model = SentenceTransformer(model_name)
            print(f"✅ Modello caricato (dim: {self.get_dimension()})")
        except ImportError:
            raise ImportError(
                "sentence-transformers non installato. "
                "Esegui: pip install sentence-transformers"
            )
    
    def embed(self, text: str) -> np.ndarray:
        """Genera embedding per un singolo testo."""
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_batch(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """Genera embeddings per una lista di testi."""
        return self.model.encode(
            texts, 
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
    
    def get_dimension(self) -> int:
        """Restituisce la dimensione degli embeddings."""
        return self.model.get_sentence_embedding_dimension()


class EmbeddingManager:
    """Gestisce embeddings con caching e persistenza."""
    
    def __init__(
        self, 
        backend: str = "ollama",
        model: str = None,
        cache_dir: str = "./cache"
    ):
        """
        Args:
            backend: 'ollama' o 'sentence-transformers'
            model: nome del modello (usa default se None)
            cache_dir: directory per cache embeddings
        """
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        if backend == "ollama":
            model = model or OllamaEmbeddings.DEFAULT_MODEL
            self.embedder = OllamaEmbeddings(model=model)
        elif backend == "sentence-transformers":
            model = model or SentenceTransformerEmbeddings.DEFAULT_MODEL
            self.embedder = SentenceTransformerEmbeddings(model_name=model)
        else:
            raise ValueError(f"Backend non supportato: {backend}")
        
        self.model_name = model
        self._cache = {}
    
    def embed(self, text: str, use_cache: bool = True) -> np.ndarray:
        """Genera embedding con caching opzionale."""
        if use_cache:
            cache_key = hash(text) % 10000000
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        embedding = self.embedder.embed(text)
        
        if use_cache:
            self._cache[cache_key] = embedding
        
        return embedding
    
    def embed_batch(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        show_progress: bool = True,
        save_path: str = None
    ) -> np.ndarray:
        """Genera embeddings con opzione di salvataggio."""
        embeddings = self.embedder.embed_batch(
            texts, 
            batch_size=batch_size,
            show_progress=show_progress
        )
        
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'wb') as f:
                pickle.dump(embeddings, f)
            print(f"💾 Embeddings salvati: {save_path}")
        
        return embeddings
    
    def load_embeddings(self, path: str) -> np.ndarray:
        """Carica embeddings da file."""
        with open(path, 'rb') as f:
            embeddings = pickle.load(f)
        print(f"📂 Embeddings caricati: {path} (shape: {embeddings.shape})")
        return embeddings
    
    def get_dimension(self) -> int:
        """Restituisce la dimensione degli embeddings."""
        return self.embedder.get_dimension()
    
    def compute_similarity(
        self, 
        query_emb: np.ndarray, 
        doc_embeddings: np.ndarray
    ) -> np.ndarray:
        """Calcola similarità coseno tra query e documenti."""
        # Normalizza
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
        docs_norm = doc_embeddings / (np.linalg.norm(doc_embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Similarità coseno
        similarities = np.dot(docs_norm, query_norm)
        return similarities


def list_ollama_models(base_url: str = "http://localhost:11434") -> List[str]:
    """Lista i modelli disponibili su Ollama."""
    try:
        response = requests.get(
            f"{base_url}/api/tags",
            timeout=5
        )
        if response.status_code == 200:
            models = response.json().get('models', [])
            return [m['name'] for m in models]
        return []
    except:
        return []


def main():
    """Demo del sistema di embeddings."""
    print("="*60)
    print("TEST EMBEDDINGS SYSTEM")
    print("="*60)
    
    # Test con Ollama
    print("\n1️⃣  Test con Ollama (nomic-embed-text)")
    try:
        manager = EmbeddingManager(backend="ollama")
        
        test_texts = [
            "TurboQuant is a vector quantization method for high-dimensional vectors.",
            "KV cache compression reduces memory usage in transformer models.",
            "Product quantization enables efficient nearest neighbor search."
        ]
        
        embeddings = manager.embed_batch(test_texts, batch_size=2)
        print(f"✅ Generati {len(embeddings)} embeddings")
        print(f"   Dimensione: {embeddings.shape}")
        
        # Test similarità
        sim = manager.compute_similarity(embeddings[0], embeddings[1:])
        print(f"   Similarità query[0] vs others: {sim}")
        
    except Exception as e:
        print(f"❌ Errore Ollama: {e}")
        print("   Provo con sentence-transformers...")
        
        manager = EmbeddingManager(backend="sentence-transformers")
        test_text = "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate"
        emb = manager.embed(test_text)
        print(f"✅ Embedding generato (dim: {len(emb)})")


if __name__ == "__main__":
    main()
