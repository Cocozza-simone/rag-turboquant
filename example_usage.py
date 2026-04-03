#!/usr/bin/env python3
"""
Esempi di utilizzo del TurboQuant RAG System
"""

from rag_engine import OllamaRAG
from pdf_extractor import PDFExtractor


def example_1_basic_query():
    """Esempio 1: Query di base."""
    print("="*60)
    print("Esempio 1: Query di Base")
    print("="*60)
    
    # Inizializza
    rag = OllamaRAG()
    
    # Carica indice esistente
    rag.load_index()
    
    # Fai una domanda
    response = rag.query(
        "Cos'è TurboQuant?",
        k=3,
        temperature=0.3
    )
    
    print(f"Risposta: {response.answer[:300]}...")
    print(f"Fonti: {len(response.sources)}")
    print(f"Tempo: {response.time_taken:.2f}s")


def example_2_index_new_pdf():
    """Esempio 2: Indicizzare un nuovo PDF."""
    print("\n" + "="*60)
    print("Esempio 2: Indicizzazione Nuovo PDF")
    print("="*60)
    
    rag = OllamaRAG()
    
    # Indicizza
    rag.index_document(
        "/mnt/okcomputer/upload/2504.19874v1.pdf",
        chunk_size=800,
        chunk_overlap=150
    )
    
    print("PDF indicizzato con successo!")


def example_3_custom_config():
    """Esempio 3: Configurazione personalizzata."""
    print("\n" + "="*60)
    print("Esempio 3: Configurazione Personalizzata")
    print("="*60)
    
    # Usa modelli diversi
    rag = OllamaRAG(
        embedding_backend="ollama",
        embedding_model="mxbai-embed-large",  # Migliore qualità
        llm_model="mistral",  # Migliore ragionamento
        vector_store_dir="./vector_store_advanced"
    )
    
    rag.load_index()
    
    response = rag.query(
        "Spiega il Theorem 1 in dettaglio",
        k=5,
        temperature=0.2  # Più deterministico
    )
    
    print(f"Risposta: {response.answer[:400]}...")


def example_4_extract_info():
    """Esempio 4: Estrarre informazioni specifiche."""
    print("\n" + "="*60)
    print("Esempio 4: Estrazione Informazioni")
    print("="*60)
    
    rag = OllamaRAG()
    rag.load_index()
    
    # Lista di domande
    questions = [
        "Quali sono i teoremi principali?",
        "Quali algoritmi sono descritti?",
        "Quali sono i risultati sperimentali?",
    ]
    
    for q in questions:
        print(f"\nQ: {q}")
        response = rag.query(q, k=3, show_sources=False)
        print(f"A: {response.answer[:200]}...")


def example_5_compare_methods():
    """Esempio 5: Confronto metodi."""
    print("\n" + "="*60)
    print("Esempio 5: Confronto Metodi")
    print("="*60)
    
    rag = OllamaRAG()
    rag.load_index()
    
    response = rag.query(
        "Confronta TurboQuant con Product Quantization: vantaggi e svantaggi",
        k=5,
        temperature=0.4
    )
    
    print(response.answer)


def example_6_streaming_response():
    """Esempio 6: Risposta in streaming."""
    print("\n" + "="*60)
    print("Esempio 6: Streaming Response")
    print("="*60)
    
    rag = OllamaRAG()
    rag.load_index()
    
    # Recupera contesto
    results = rag.retrieve("Come funziona l'algoritmo?", k=3)
    context = "\n\n".join([r.content for r in results])
    
    # Genera con streaming
    print("Risposta: ", end="", flush=True)
    for chunk in rag.generate(
        "Spiega l'algoritmo",
        context,
        stream=True
    ):
        print(chunk, end="", flush=True)
    print()


def example_7_batch_queries():
    """Esempio 7: Query batch."""
    print("\n" + "="*60)
    print("Esempio 7: Query Batch")
    print("="*60)
    
    rag = OllamaRAG()
    rag.load_index()
    
    questions = [
        "Cos'è la KV cache?",
        "Qual è il bound di distorsione?",
        "Come si applica ai LLM?",
    ]
    
    for q in questions:
        response = rag.query(q, k=3)
        print(f"\nQ: {q}")
        print(f"A: {response.answer[:150]}...")
        print(f"⏱️  {response.time_taken:.2f}s")


def example_8_pdf_analysis():
    """Esempio 8: Analisi PDF senza RAG."""
    print("\n" + "="*60)
    print("Esempio 8: Analisi PDF")
    print("="*60)
    
    extractor = PDFExtractor("/mnt/okcomputer/upload/2504.19874v1.pdf")
    extractor.load()
    
    # Estrai statistiche
    print(f"Pagine: {len(extractor.doc)}")
    
    # Crea chunk
    chunks = extractor.create_chunks(chunk_size=500, chunk_overlap=100)
    print(f"Chunk creati: {len(chunks)}")
    
    # Analizza distribuzione sezioni
    sections = {}
    for c in chunks:
        sections[c.section] = sections.get(c.section, 0) + 1
    
    print("\nDistribuzione sezioni:")
    for section, count in sorted(sections.items(), key=lambda x: -x[1]):
        print(f"  {section}: {count} chunk")
    
    # Estrai concetti
    concepts = extractor.extract_key_concepts(chunks)
    print(f"\nAlgoritmi trovati: {len(concepts['algorithms'])}")
    print(f"Teoremi trovati: {len(concepts['theorems'])}")
    
    extractor.close()


def main():
    """Esegue tutti gli esempi."""
    import sys
    
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   🔬 TurboQuant RAG - Esempi di Utilizzo                      ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    
    Scegli un esempio:
    1. Query di base
    2. Indicizzazione nuovo PDF
    3. Configurazione personalizzata
    4. Estrazione informazioni
    5. Confronto metodi
    6. Streaming response
    7. Query batch
    8. Analisi PDF
    9. Tutti gli esempi
    0. Esci
    """)
    
    examples = {
        '1': example_1_basic_query,
        '2': example_2_index_new_pdf,
        '3': example_3_custom_config,
        '4': example_4_extract_info,
        '5': example_5_compare_methods,
        '6': example_6_streaming_response,
        '7': example_7_batch_queries,
        '8': example_8_pdf_analysis,
    }
    
    choice = input("Scelta [0-9]: ").strip()
    
    if choice == '0':
        return
    elif choice == '9':
        for ex in examples.values():
            try:
                ex()
            except Exception as e:
                print(f"Errore: {e}")
    elif choice in examples:
        try:
            examples[choice]()
        except Exception as e:
            print(f"Errore: {e}")
    else:
        print("Scelta non valida")


if __name__ == "__main__":
    main()
