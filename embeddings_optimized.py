"""
Embeddings Module - OPTIMIZED VERSION
Gestisce la creazione di embeddings con batch processing, caching e concurrency.
"""

import numpy as np
from typing import List, Union, Optional, Dict
import requests
import json
import time
import hashlib
import asyncio
import aiohttp
from pathlib import Path
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import threading


class OllamaEmbeddingsFast:
    """Client ottimizzato per embeddings via Ollama API."""
    
    DEFAULT_MODEL = "nomic-embed-text"
    DEFAULT_URL = "http://localhost:11434"
    
    def __init__(
        self, 
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_URL,
        timeout: int = 120,
        max_workers: int = 8
    ):
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.max_workers = max_workers
        self._dimension = None
        self._session = requests.Session()  # Reuse connections
        self._lock = threading.Lock()
        self._check_connection()
        
        # Warmup: precarica il modello
        self._warmup()
    
    def _check_connection(self):
        """Verifica la connessione con Ollama."""
        try:
            response = self._session.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                print(f"✅ Connesso a Ollama ({self.base_url})")
                
                if self.model not in model_names and not any(self.model in m for m in model_names):
                    print(f"⚠️  Modello '{self.model}' non trovato.")
                    print(f"   Scaricalo con: ollama pull {self.model}")
            else:
                print(f"⚠️  Ollama risponde con status {response.status_code}")
        except requests.exceptions.ConnectionError:
            print(f"❌ Impossibile connettersi a Ollama su {self.base_url}")
            raise ConnectionError(f"Ollama non disponibile su {self.base_url}")
    
    def _warmup(self):
        """Precarica il modello per evitare cold start."""
        try:
            print(f"🔥 Warmup modello {self.model}...")
            start = time.time()
            self.embed("warmup")
            print(f"   Warmup completato in {time.time()-start:.2f}s")
        except Exception as e:
            print(f"   Warmup fallito: {e}")
    
    def embed(self, text: str) -> np.ndarray:
        """Genera embedding per un singolo testo."""
        response = self._session.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=self.timeout
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"Errore embedding: {response.text}")
        
        embedding = response.json()['embedding']
        return np.array(embedding, dtype=np.float32)
    
    def embed_batch_parallel(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        show_progress: bool = True,
        use_concurrent: bool = True
    ) -> np.ndarray:
        """
        Genera embeddings in parallelo con ThreadPool.
        
        Args:
            texts: Lista di testi
            batch_size: Dimensione batch
            show_progress: Mostra progress bar
            use_concurrent: Usa parallelismo (più veloce)
        """
        if not texts:
            return np.array([])
        
        embeddings = [None] * len(texts)
        
        # Prepara iterator
        indices = list(range(0, len(texts), batch_size))
        
        if show_progress:
            try:
                from tqdm import tqdm
                indices = tqdm(indices, desc="🔮 Embeddings", total=len(indices))
            except ImportError:
                pass
        
        if use_concurrent and len(texts) > batch_size:
            # Parallel processing con ThreadPool
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {}
                
                for i, start_idx in enumerate(range(0, len(texts), batch_size)):
                    batch = texts[start_idx:start_idx + batch_size]
                    future = executor.submit(self._embed_batch_sync, batch)
                    futures[future] = (i, start_idx)
                
                for future in as_completed(futures):
                    batch_idx, start_idx = futures[future]
                    try:
                        batch_embeddings = future.result()
                        for j, emb in enumerate(batch_embeddings):
                            embeddings[start_idx + j] = emb
                    except Exception as e:
                        print(f"\n⚠️ Errore batch {batch_idx}: {e}")
                        # Fallback: embedding zero
                        for j in range(min(batch_size, len(texts) - start_idx)):
                            embeddings[start_idx + j] = np.zeros(self.get_dimension())
        else:
            # Sequential processing
            for start_idx in indices:
                batch = texts[start_idx:start_idx + batch_size]
                batch_embeddings = self._embed_batch_sync(batch)
                for j, emb in enumerate(batch_embeddings):
                    embeddings[start_idx + j] = emb
        
        return np.array(embeddings, dtype=np.float32)
    
    def _embed_batch_sync(self, texts: List[str]) -> List[np.ndarray]:
        """Processa un batch di testi."""
        results = []
        for text in texts:
            try:
                emb = self.embed(text)
                results.append(emb)
            except Exception as e:
                print(f"⚠️ Errore: {str(e)[:50]}")
                results.append(np.zeros(self.get_dimension()))
        return results
    
    def get_dimension(self) -> int:
        """Restituisce la dimensione degli embeddings."""
        if self._dimension is None:
            # Determina dimensione dal modello o test
            dimensions = {
                "nomic-embed-text": 768,
                "mxbai-embed-large": 1024,
                "snowflake-arctic-embed": 1024,
                "all-minilm": 384,
            }
            self._dimension = dimensions.get(self.model, 768)
        return self._dimension


class EmbeddingCache:
    """Cache persistente per embeddings su disco."""
    
    def __init__(self, cache_dir: str = "./cache/embeddings"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory_cache: Dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
    
    def _get_key(self, text: str, model: str) -> str:
        """Genera chiave hash per il testo."""
        content = f"{model}:{text}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _get_cache_path(self, key: str) -> Path:
        """Percorso file cache."""
        # Organizza in sottocartelle per evitare troppi file
        return self.cache_dir / key[:2] / f"{key}.npy"
    
    def get(self, text: str, model: str) -> Optional[np.ndarray]:
        """Recupera embedding dalla cache."""
        key = self._get_key(text, model)
        
        # Check memory cache
        with self._lock:
            if key in self._memory_cache:
                return self._memory_cache[key]
        
        # Check disk cache
        cache_path = self._get_cache_path(key)
        if cache_path.exists():
            try:
                embedding = np.load(cache_path)
                with self._lock:
                    self._memory_cache[key] = embedding
                return embedding
            except Exception:
                pass
        
        return None
    
    def set(self, text: str, model: str, embedding: np.ndarray):
        """Salva embedding in cache."""
        key = self._get_key(text, model)
        
        # Salva in memoria
        with self._lock:
            self._memory_cache[key] = embedding
        
        # Salva su disco
        cache_path = self._get_cache_path(key)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            np.save(cache_path, embedding)
        except Exception as e:
            print(f"⚠️ Errore cache: {e}")
    
    def get_batch(
        self, 
        texts: List[str], 
        model: str
    ) -> tuple[List[str], List[int]]:
        """
        Recupera batch di embeddings dalla cache.
        
        Returns:
            Tuple di (embeddings trovati, indici mancanti)
        """
        embeddings = []
        missing_indices = []
        
        for i, text in enumerate(texts):
            cached = self.get(text, model)
            if cached is not None:
                embeddings.append((i, cached))
            else:
                missing_indices.append(i)
        
        return embeddings, missing_indices
    
    def set_batch(self, texts: List[str], model: str, embeddings: np.ndarray):
        """Salva batch di embeddings in cache."""
        for i, text in enumerate(texts):
            self.set(text, model, embeddings[i])
    
    def clear_memory_cache(self):
        """Pulisci cache in memoria."""
        with self._lock:
            self._memory_cache.clear()


class EmbeddingManagerFast:
    """Gestisce embeddings con caching avanzato e batch processing."""
    
    def __init__(
        self, 
        backend: str = "ollama",
        model: str = None,
        cache_dir: str = "./cache",
        max_workers: int = 8
    ):
        self.backend = backend
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        if backend == "ollama":
            model = model or OllamaEmbeddingsFast.DEFAULT_MODEL
            self.embedder = OllamaEmbeddingsFast(model=model, max_workers=max_workers)
        else:
            raise ValueError(f"Backend non supportato: {backend}")
        
        self.model_name = model
        self.cache = EmbeddingCache(str(self.cache_dir / "embeddings"))
        self._stats = {"cache_hits": 0, "cache_misses": 0, "api_calls": 0}
    
    def embed(self, text: str, use_cache: bool = True) -> np.ndarray:
        """Genera embedding singolo con caching."""
        if use_cache:
            cached = self.cache.get(text, self.model_name)
            if cached is not None:
                self._stats["cache_hits"] += 1
                return cached
            self._stats["cache_misses"] += 1
        
        embedding = self.embedder.embed(text)
        self._stats["api_calls"] += 1
        
        if use_cache:
            self.cache.set(text, self.model_name, embedding)
        
        return embedding
    
    def embed_batch(
        self, 
        texts: List[str], 
        batch_size: int = 32,
        show_progress: bool = True,
        use_cache: bool = True
    ) -> np.ndarray:
        """
        Genera embeddings batch con caching avanzato.
        
        Strategia:
        1. Controlla cache per tutti i testi
        2. Genera solo i mancanti in parallelo
        3. Salva nuovi embeddings in cache
        """
        if not texts:
            return np.array([])
        
        # Risultati finali
        embeddings = [None] * len(texts)
        
        if use_cache:
            # Recupera dalla cache
            cached_embeddings, missing_indices = self.cache.get_batch(texts, self.model_name)
            
            for idx, emb in cached_embeddings:
                embeddings[idx] = emb
            
            self._stats["cache_hits"] += len(cached_embeddings)
            self._stats["cache_misses"] += len(missing_indices)
            
            if not missing_indices:
                print(f"✅ Tutti gli embeddings dalla cache ({len(texts)} hit)")
                return np.array(embeddings, dtype=np.float32)
            
            print(f"📝 Cache: {len(cached_embeddings)} hit, {len(missing_indices)} miss")
            
            # Estrai solo i testi mancanti
            texts_to_embed = [texts[i] for i in missing_indices]
        else:
            texts_to_embed = texts
            missing_indices = list(range(len(texts)))
        
        # Genera embeddings mancanti
        new_embeddings = self.embedder.embed_batch_parallel(
            texts_to_embed,
            batch_size=batch_size,
            show_progress=show_progress
        )
        
        self._stats["api_calls"] += len(texts_to_embed)
        
        # Inserisci nei risultati
        for i, emb in enumerate(new_embeddings):
            original_idx = missing_indices[i]
            embeddings[original_idx] = emb
        
        # Salva in cache
        if use_cache:
            self.cache.set_batch(texts_to_embed, self.model_name, new_embeddings)
        
        return np.array(embeddings, dtype=np.float32)
    
    def get_dimension(self) -> int:
        return self.embedder.get_dimension()
    
    def get_stats(self) -> dict:
        """Restituisce statistiche di utilizzo."""
        total = self._stats["cache_hits"] + self._stats["cache_misses"]
        hit_rate = self._stats["cache_hits"] / total if total > 0 else 0
        return {
            **self._stats,
            "hit_rate": f"{hit_rate:.1%}",
            "total_requests": total
        }
    
    def print_stats(self):
        """Stampa statistiche."""
        stats = self.get_stats()
        print(f"\n📊 Embedding Stats:")
        print(f"   Cache hits: {stats['cache_hits']}")
        print(f"   Cache misses: {stats['cache_misses']}")
        print(f"   Hit rate: {stats['hit_rate']}")
        print(f"   API calls: {stats['api_calls']}")


# Backward compatibility
EmbeddingManager = EmbeddingManagerFast
OllamaEmbeddings = OllamaEmbeddingsFast


if __name__ == "__main__":
    # Test performance
    print("="*60)
    print("TEST EMBEDDINGS VELOCI")
    print("="*60)
    
    manager = EmbeddingManagerFast(backend="ollama")
    
    # Test testi
    test_texts = [
        f"Questo è un test di embedding numero {i} per verificare la velocità."
        for i in range(100)
    ]
    
    # Prima run (cache miss)
    print("\n1️⃣  Prima run (cache miss):")
    start = time.time()
    embeddings1 = manager.embed_batch(test_texts, batch_size=16)
    print(f"   Tempo: {time.time()-start:.2f}s")
    print(f"   Shape: {embeddings1.shape}")
    
    # Seconda run (cache hit)
    print("\n2️⃣  Seconda run (cache hit):")
    start = time.time()
    embeddings2 = manager.embed_batch(test_texts, batch_size=16)
    print(f"   Tempo: {time.time()-start:.2f}s")
    
    manager.print_stats()
