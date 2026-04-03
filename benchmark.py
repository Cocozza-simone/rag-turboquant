"""
Benchmark per confrontare prestazioni RAG ottimizzato vs originale.
"""

import time
import numpy as np
from pathlib import Path


def benchmark_embeddings():
    """Benchmark sistema embeddings."""
    print("="*60)
    print("BENCHMARK EMBEDDINGS")
    print("="*60)
    
    test_texts = [
        f"Questo è un test di embedding per valutare le prestazioni del sistema. Test numero {i}."
        for i in range(50)
    ]
    
    # Test nuovo sistema
    print("\n🚀 Nuovo sistema (con cache + parallelismo):")
    from embeddings_optimized import EmbeddingManagerFast
    
    manager = EmbeddingManagerFast(backend="ollama")
    
    # Prima run (API calls)
    start = time.time()
    emb1 = manager.embed_batch(test_texts, batch_size=16)
    t1 = time.time() - start
    print(f"   Prima run: {t1:.2f}s ({len(test_texts)/t1:.1f} testi/s)")
    
    # Seconda run (cache)
    start = time.time()
    emb2 = manager.embed_batch(test_texts, batch_size=16)
    t2 = time.time() - start
    print(f"   Seconda run (cache): {t2:.2f}s ({t1/t2:.1f}x più veloce)")
    
    manager.print_stats()


def benchmark_vector_store():
    """Benchmark vector store."""
    print("\n" + "="*60)
    print("BENCHMARK VECTOR STORE")
    print("="*60)
    
    dimension = 768
    n_vectors = 5000
    
    # Genera dati
    print(f"\nGenerando {n_vectors} vettori...")
    vectors = np.random.randn(n_vectors, dimension).astype(np.float32)
    chunks = [f"Chunk {i}" for i in range(n_vectors)]
    
    # Test HNSW
    from vector_store_optimized import FAISSVectorStoreFast
    
    print("\n📊 HNSW Index:")
    store_hnsw = FAISSVectorStoreFast(dimension=dimension, index_type="hnsw")
    store_hnsw.add_embeddings(vectors, chunks)
    
    query = np.random.randn(dimension).astype(np.float32)
    
    # Warmup
    for _ in range(10):
        store_hnsw.search(query, k=5)
    
    # Benchmark
    start = time.time()
    for _ in range(100):
        store_hnsw.search(query, k=5)
    t_hnsw = (time.time() - start) / 100 * 1000
    print(f"   Tempo medio ricerca: {t_hnsw:.2f}ms")
    
    # Test Flat
    print("\n📊 Flat Index (confronto):")
    store_flat = FAISSVectorStoreFast(dimension=dimension, index_type="flat")
    store_flat.add_embeddings(vectors, chunks)
    
    start = time.time()
    for _ in range(100):
        store_flat.search(query, k=5)
    t_flat = (time.time() - start) / 100 * 1000
    print(f"   Tempo medio ricerca: {t_flat:.2f}ms")
    
    speedup = t_flat / t_hnsw
    print(f"\n⚡ Speedup HNSW: {speedup:.1f}x più veloce")


def benchmark_full_query():
    """Benchmark query completa."""
    print("\n" + "="*60)
    print("BENCHMARK QUERY COMPLETA")
    print("="*60)
    
    # Verifica indice esistente
    store_path = Path("./vector_store")
    if not store_path.exists() or not (store_path / "index.faiss").exists():
        print("\n⚠️  Nessun indice trovato. Salto benchmark query.")
        print("   Esegui prima: python main.py index <pdf>")
        return
    
    from rag_engine_optimized import OllamaRAGFast
    
    print("\n🚀 Inizializzazione RAG ottimizzato...")
    rag = OllamaRAGFast(
        embedding_model="nomic-embed-text",
        llm_model="qwen3.5:2b",
        index_type="hnsw"
    )
    
    print("\n📂 Caricamento indice...")
    start = time.time()
    rag.load_index()
    print(f"   Tempo caricamento: {time.time()-start:.2f}s")
    
    # Test query
    questions = [
        "Cos'è TurboQuant?",
        "Quali sono i vantaggi?",
        "Spiega l'algoritmo",
    ]
    
    print("\n🔍 Test query:")
    times = []
    for q in questions:
        start = time.time()
        response = rag.query(q, k=5, show_sources=False)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"   '{q[:30]}...' -> {elapsed:.2f}s")
    
    print(f"\n⏱️  Tempo medio: {np.mean(times):.2f}s")


if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                 TURBOQUANT RAG BENCHMARK                      ║
╚═══════════════════════════════════════════════════════════════╝
    """)
    
    try:
        benchmark_embeddings()
    except Exception as e:
        print(f"❌ Errore embeddings: {e}")
    
    try:
        benchmark_vector_store()
    except Exception as e:
        print(f"❌ Errore vector store: {e}")
    
    try:
        benchmark_full_query()
    except Exception as e:
        print(f"❌ Errore query: {e}")
    
    print("\n" + "="*60)
    print("Benchmark completato!")
    print("="*60)
