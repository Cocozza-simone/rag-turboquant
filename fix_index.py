"""
Script per ricreare l'indice dai chunk esistenti.
"""
import json
from pathlib import Path
import numpy as np

from embeddings_optimized import EmbeddingManagerFast
from vector_store_optimized import FAISSVectorStoreFast

def recreate_index():
    print("="*60)
    print("RICREAZIONE INDICE DAI CHUNK ESISTENTI")
    print("="*60)
    
    # Carica chunk
    chunks_path = Path("data/chunks.json")
    if not chunks_path.exists():
        print("❌ Nessun chunk trovato in data/chunks.json")
        print("   Devi prima indicizzare un PDF:")
        print("   python main.py index <percorso_pdf>")
        return
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks_data = json.load(f)
    
    print(f"📂 Caricati {len(chunks_data)} chunk")
    
    # Inizializza
    embedding_manager = EmbeddingManagerFast(backend="ollama")
    vector_store = FAISSVectorStoreFast(
        dimension=embedding_manager.get_dimension(),
        index_type="hnsw"
    )
    
    # Estrai testi
    texts = [c['content'] for c in chunks_data]
    
    # Genera embeddings
    print("\n🔮 Generazione embeddings...")
    embeddings = embedding_manager.embed_batch(
        texts,
        batch_size=32,
        show_progress=True
    )
    
    # Prepara metadati
    metadata = [
        {
            'page': c['page_number'],
            'section': c['section'],
            'chunk_index': c['chunk_index']
        }
        for c in chunks_data
    ]
    
    # Usa namedtuple per chunk serializzabili
    from collections import namedtuple
    Chunk = namedtuple('Chunk', ['content', 'page_number', 'section', 'chunk_index', 'char_start', 'char_end'])
    
    chunks = []
    for c in chunks_data:
        chunk = Chunk(
            content=c['content'],
            page_number=c['page_number'],
            section=c['section'],
            chunk_index=c['chunk_index'],
            char_start=c.get('char_start', 0),
            char_end=c.get('char_end', 0)
        )
        chunks.append(chunk)
    
    # Aggiungi al vector store
    vector_store.add_embeddings(embeddings, chunks, metadata)
    
    # Salva
    vector_store_dir = Path("vector_store")
    vector_store_dir.mkdir(exist_ok=True)
    vector_store.save(vector_store_dir)
    
    print("\n✅ Indice ricreato con successo!")
    print(f"   Vettori: {len(chunks_data)}")
    print(f"   Directory: {vector_store_dir}")
    
    # Salva anche chunks.json
    with open(vector_store_dir / "chunks.json", 'w', encoding='utf-8') as f:
        json.dump(chunks_data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    recreate_index()
