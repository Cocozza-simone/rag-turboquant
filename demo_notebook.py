#!/usr/bin/env python3
"""
Demo Notebook - TurboQuant RAG System
Script dimostrativo per l'uso del sistema RAG.
Può essere convertito in Jupyter notebook con jupytext.
"""

# %% [markdown]
# # 🔬 TurboQuant RAG System - Demo
# 
# Questo notebook dimostra l'uso del sistema RAG per interrogare il paper TurboQuant.

# %% [markdown]
# ## 1. Setup e Import

# %%
import sys
from pathlib import Path

# Aggiungi il path per gli import
sys.path.insert(0, str(Path(__file__).parent))

from rag_engine import OllamaRAG
from pdf_extractor import PDFExtractor
from embeddings import EmbeddingManager
from rich.console import Console
from rich.panel import Panel

console = Console()

# %% [markdown]
# ## 2. Verifica Sistema

# %%
console.print(Panel(
    "[bold cyan]TurboQuant RAG System - Demo[/bold cyan]\n"
    "Verifica dei componenti...",
    border_style="blue"
))

# Verifica Ollama
import requests
try:
    response = requests.get("http://localhost:11434/api/tags", timeout=5)
    if response.status_code == 200:
        models = response.json().get('models', [])
        console.print(f"✅ Ollama connesso ({len(models)} modelli)")
        for m in models[:5]:
            console.print(f"   • {m['name']}")
except:
    console.print("❌ Ollama non disponibile. Avvia con: ollama serve")
    sys.exit(1)

# %% [markdown]
# ## 3. Inizializzazione RAG

# %%
console.print("\n[bold]🚀 Inizializzazione sistema RAG...[/bold]")

rag = OllamaRAG(
    embedding_backend="ollama",
    embedding_model="nomic-embed-text",
    llm_model="llama3.2",
    vector_store_dir="./vector_store"
)

console.print("✅ Sistema RAG pronto!")

# %% [markdown]
# ## 4. Indicizzazione Documento

# %%
pdf_path = "/mnt/okcomputer/upload/2504.19874v1.pdf"

if Path("./vector_store/index.faiss").exists():
    console.print("\n[yellow]📂 Caricamento indice esistente...[/yellow]")
    rag.load_index()
else:
    console.print(f"\n[blue]📚 Indicizzazione: {pdf_path}[/blue]")
    rag.index_document(
        pdf_path,
        chunk_size=800,
        chunk_overlap=150
    )

# %% [markdown]
# ## 5. Esempi di Query

# %%
test_questions = [
    "Cos'è TurboQuant e qual è il suo obiettivo principale?",
    "Quali sono i vantaggi rispetto alla Product Quantization tradizionale?",
    "Spiega l'Algorithm 1 passo dopo passo",
    "Qual è il bound di distorsione per MSE?",
    "Come funziona la quantizzazione della KV cache?",
]

console.print(f"\n[bold]🧪 Test con {len(test_questions)} domande[/bold]")

for i, question in enumerate(test_questions, 1):
    console.print(f"\n[bold cyan]Q{i}:[/bold cyan] {question}")
    console.print("-" * 60)
    
    response = rag.query(question, k=3, temperature=0.3)
    
    console.print(f"[bold green]Risposta[/bold green] ({response.time_taken:.2f}s):")
    console.print(response.answer[:500] + "..." if len(response.answer) > 500 else response.answer)
    
    console.print(f"\n[yellow]Fonti:[/yellow]")
    for src in response.sources[:2]:
        console.print(f"  • Pagina {src.metadata.get('page', '?')} (score: {src.score:.3f})")

# %% [markdown]
# ## 6. Analisi Dettagliata

# %%
console.print("\n[bold]📊 Analisi del Vector Store[/bold]")

stats = rag.vector_store.get_stats()
console.print(f"Vettori totali: {stats['total_vectors']}")
console.print(f"Dimensione: {stats['dimension']}")
console.print(f"Tipo indice: {stats['index_type']}")

# %% [markdown]
# ## 7. Query Avanzata con Filtri

# %%
console.print("\n[bold]🔍 Ricerca avanzata[/bold]")

# Ricerca in sezione specifica
results = rag.retrieve(
    "teoremi sui bound di distorsione",
    k=5
)

console.print(f"Trovati {len(results)} risultati:")
for r in results:
    console.print(f"  • [{r.metadata.get('section', '?')}] Score: {r.score:.3f}")
    console.print(f"    {r.content[:100]}...")

# %% [markdown]
# ## 8. Test Performance

# %%
import time

console.print("\n[bold]⏱️  Test Performance[/bold]")

# Test retrieval
query = "Come funziona TurboQuant?"
start = time.time()
for _ in range(10):
    rag.retrieve(query, k=5)
retrieval_time = (time.time() - start) / 10

# Test full query
start = time.time()
response = rag.query(query, k=5)
full_time = time.time() - start

console.print(f"Tempo medio retrieval: {retrieval_time*1000:.1f}ms")
console.print(f"Tempo query completa: {full_time*1000:.1f}ms")
console.print(f"Token generati: ~{response.tokens_generated}")

# %% [markdown]
# ## 9. Esportazione Risultati

# %%
import json

# Salva esempi di query-risposta
examples = []
for q in test_questions[:3]:
    resp = rag.query(q, k=3)
    examples.append({
        'question': q,
        'answer': resp.answer,
        'sources': [
            {
                'page': s.metadata.get('page'),
                'section': s.metadata.get('section'),
                'score': s.score,
                'preview': s.content[:200]
            }
            for s in resp.sources
        ],
        'time_taken': resp.time_taken
    })

output_file = "./data/query_examples.json"
Path("./data").mkdir(exist_ok=True)
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(examples, f, ensure_ascii=False, indent=2)

console.print(f"\n💾 Esempi salvati in: {output_file}")

# %% [markdown]
# ## 10. Chat Interattiva

# %%
console.print("\n[bold]💬 Avvio chat interattiva...[/bold]")
console.print("Scrivi 'exit' per uscire, 'stats' per info\n")

while True:
    console.print("[bold cyan]❓[/bold cyan]", end=" ")
    question = input().strip()
    
    if question.lower() in ['exit', 'quit']:
        break
    
    if question.lower() == 'stats':
        stats = rag.vector_store.get_stats()
        console.print(f"Vettori: {stats['total_vectors']} | Dim: {stats['dimension']}")
        continue
    
    if not question:
        continue
    
    response = rag.query(question, k=5)
    console.print(f"\n[bold green]💡[/bold green] {response.answer}\n")

console.print("[yellow]👋 Demo completata![/yellow]")

# %% [markdown]
# ## Riepilogo
# 
# Questo demo ha mostrato:
# - ✅ Inizializzazione del sistema RAG
# - ✅ Indicizzazione del paper TurboQuant
# - ✅ Query con recupero contesto
# - ✅ Analisi delle fonti
# - ✅ Performance testing
# - ✅ Chat interattiva
# 
# Per usare il sistema da CLI:
# ```bash
# python main.py chat
# ```
