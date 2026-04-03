"""
RAG Engine Module
Motore principale per Retrieval-Augmented Generation con Ollama.
"""

import requests
import json
from typing import List, Dict, Optional, Generator, Union
from dataclasses import dataclass
from pathlib import Path
import time

from pdf_extractor import PDFExtractor, TextChunk
from embeddings import EmbeddingManager
from vector_store import FAISSVectorStore, SearchResult


@dataclass
class RAGResponse:
    """Risposta del sistema RAG."""
    answer: str
    sources: List[SearchResult]
    model: str
    tokens_generated: int
    time_taken: float


class OllamaRAG:
    """
    Sistema RAG completo per interrogare documenti con Ollama.
    """
    
    DEFAULT_SYSTEM_PROMPT = """Sei un assistente esperto che risponde a domande basandosi sul contesto fornito.

ISTRUZIONI:
1. Rispondi SOLO usando le informazioni dal contesto fornito
2. Se l'informazione non è nel contesto, dillo chiaramente
3. Cita le fonti quando possibile (es. "Secondo il paper...")
4. Sii preciso e tecnico quando appropriato
5. Se la domanda riguarda formule o algoritmi, spiega il ragionamento

CONTESTO DEL PAPER TURBOQUANT:
Il documento descrive TurboQuant, un metodo di quantizzazione vettoriale per comprimere vettori ad alta dimensionalità minimizzando la distorsione. È applicabile a:
- Quantizzazione KV cache in LLM
- Nearest neighbor search
- Compressione di embeddings
"""
    
    def __init__(
        self,
        embedding_backend: str = "ollama",
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        ollama_url: str = "http://localhost:11434",
        vector_store_dir: str = "./vector_store"
    ):
        """
        Inizializza il sistema RAG.
        
        Args:
            embedding_backend: 'ollama' o 'sentence-transformers'
            embedding_model: Modello per embeddings
            llm_model: Modello LLM su Ollama
            ollama_url: URL del server Ollama
            vector_store_dir: Directory per il vector store
        """
        self.ollama_url = ollama_url.rstrip('/')
        self.llm_model = llm_model
        self.vector_store_dir = Path(vector_store_dir)
        
        print("="*60)
        print("🚀 INIZIALIZZAZIONE SISTEMA RAG")
        print("="*60)
        
        # Inizializza embeddings
        print("\n📡 Configurazione Embeddings...")
        self.embedding_manager = EmbeddingManager(
            backend=embedding_backend,
            model=embedding_model
        )
        
        # Inizializza vector store
        print("\n📊 Configurazione Vector Store...")
        self.vector_store = FAISSVectorStore(
            dimension=self.embedding_manager.get_dimension(),
            index_type="flat"
        )
        
        # Verifica connessione Ollama
        self._check_ollama_connection()
        
        self.is_indexed = False
    
    def _check_ollama_connection(self):
        """Verifica la connessione con Ollama."""
        try:
            response = requests.get(
                f"{self.ollama_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                
                print(f"\n🤖 Modelli LLM disponibili:")
                for name in model_names[:10]:
                    marker = " ✅" if self.llm_model in name else ""
                    print(f"   • {name}{marker}")
                
                if not any(self.llm_model in m for m in model_names):
                    print(f"\n⚠️  Modello '{self.llm_model}' non trovato!")
                    print(f"   Scaricalo con: ollama pull {self.llm_model}")
            else:
                print(f"⚠️  Ollama status: {response.status_code}")
        except Exception as e:
            print(f"❌ Errore connessione Ollama: {e}")
    
    def index_document(
        self, 
        pdf_path: str,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        save: bool = True
    ):
        """
        Indicizza un documento PDF.
        
        Args:
            pdf_path: Percorso al PDF
            chunk_size: Dimensione dei chunk
            chunk_overlap: Sovrapposizione chunk
            save: Se True, salva il vector store
        """
        print("\n" + "="*60)
        print("📚 INDICIZZAZIONE DOCUMENTO")
        print("="*60)
        
        # Estrai testo
        extractor = PDFExtractor(pdf_path)
        extractor.load()
        
        # Crea chunk
        chunks = extractor.create_chunks(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        # Estrai testo per embeddings
        texts = [c.content for c in chunks]
        
        # Genera embeddings
        print("\n🔮 Generazione embeddings...")
        embeddings = self.embedding_manager.embed_batch(
            texts,
            batch_size=16,
            show_progress=True
        )
        
        # Prepara metadati
        metadata = [
            {
                'page': c.page_number,
                'section': c.section,
                'chunk_index': c.chunk_index
            }
            for c in chunks
        ]
        
        # Aggiungi al vector store
        self.vector_store.add_embeddings(embeddings, chunks, metadata)
        
        # Salva
        if save:
            self.vector_store_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store.save(self.vector_store_dir)
            
            # Salva anche i chunk
            extractor.save_chunks(
                chunks, 
                self.vector_store_dir / "chunks.json"
            )
        
        extractor.close()
        self.is_indexed = True
        
        print("\n✅ Documento indicizzato con successo!")
        print(f"   Chunk: {len(chunks)}")
        print(f"   Embeddings: {embeddings.shape}")
    
    def load_index(self, directory: str = None):
        """Carica un indice esistente."""
        directory = directory or self.vector_store_dir
        
        print(f"\n📂 Caricamento indice da: {directory}")
        self.vector_store.load(directory)
        self.is_indexed = True
        
        print("✅ Indice caricato!")
    
    def retrieve(
        self, 
        query: str, 
        k: int = 5,
        filter_section: str = None
    ) -> List[SearchResult]:
        """
        Recupera i chunk più rilevanti per una query.
        
        Args:
            query: Query testuale
            k: Numero di risultati
            filter_section: Filtra per sezione specifica
        """
        if not self.is_indexed:
            raise ValueError("Devi prima indicizzare o caricare un documento!")
        
        # Genera embedding della query
        query_emb = self.embedding_manager.embed(query)
        
        # Filtraggio opzionale
        filter_fn = None
        if filter_section:
            filter_fn = lambda chunk, meta: meta.get('section') == filter_section
        
        # Cerca
        results = self.vector_store.search(query_emb, k=k, filter_fn=filter_fn)
        
        return results
    
    def generate(
        self,
        query: str,
        context: str,
        system_prompt: str = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        stream: bool = False
    ) -> Union[str, Generator]:
        """
        Genera una risposta con Ollama.
        
        Args:
            query: Domanda dell'utente
            context: Contesto dal documento
            system_prompt: Prompt di sistema personalizzato
            temperature: Temperatura di generazione
            max_tokens: Max token da generare
            stream: Se True, streama la risposta
        """
        system = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        
        # Costruisci il prompt
        prompt = f"""{system}

CONTESTO:
{context}

DOMANDA:
{query}

RISPOSTA:"""
        
        # Chiamata a Ollama
        response = requests.post(
            f"{self.ollama_url}/api/generate",
            json={
                "model": self.llm_model,
                "prompt": prompt,
                "stream": stream,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            },
            stream=stream,
            timeout=300
        )
        
        if stream:
            return self._stream_response(response)
        else:
            result = response.json()
            return result.get('response', '')
    
    def _stream_response(self, response) -> Generator[str, None, None]:
        """Streama la risposta da Ollama."""
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if 'response' in data:
                    yield data['response']
    
    def query(
        self,
        question: str,
        k: int = 5,
        temperature: float = 0.3,
        show_sources: bool = True,
        stream: bool = False
    ) -> Union[RAGResponse, Generator]:
        """
        Esegue una query completa: retrieval + generation.
        
        Args:
            question: Domanda dell'utente
            k: Numero di chunk da recuperare
            temperature: Temperatura LLM
            show_sources: Se True, include le fonti
            stream: Se True, streama la risposta
        """
        start_time = time.time()
        
        # 1. Retrieval
        print(f"\n🔍 Ricerca: '{question[:60]}...'")
        results = self.retrieve(question, k=k)
        
        if not results:
            return RAGResponse(
                answer="Non ho trovato informazioni rilevanti nel documento.",
                sources=[],
                model=self.llm_model,
                tokens_generated=0,
                time_taken=time.time() - start_time
            )
        
        # 2. Costruisci contesto
        context_parts = []
        for i, r in enumerate(results):
            source_info = f"[Fonte {i+1}: Pagina {r.metadata.get('page', '?')}, Sezione: {r.metadata.get('section', '?')}]"
            context_parts.append(f"{source_info}\n{r.content}")
        
        context = "\n\n---\n\n".join(context_parts)
        
        if show_sources:
            print(f"\n📚 Fonti trovate:")
            for r in results:
                print(f"   • Pagina {r.metadata.get('page', '?')} | Score: {r.score:.3f} | {r.content[:80]}...")
        
        # 3. Generazione
        print(f"\n🤖 Generazione risposta con {self.llm_model}...")
        
        if stream:
            return self.generate(
                question, context, 
                temperature=temperature,
                stream=True
            )
        else:
            answer = self.generate(
                question, context,
                temperature=temperature
            )
            
            elapsed = time.time() - start_time
            
            return RAGResponse(
                answer=answer,
                sources=results,
                model=self.llm_model,
                tokens_generated=len(answer.split()),  # Stima
                time_taken=elapsed
            )
    
    def chat_loop(self):
        """Avvia un loop di chat interattivo."""
        from rich.console import Console
        from rich.panel import Panel
        from rich.markdown import Markdown
        
        console = Console()
        
        console.print(Panel.fit(
            "🤖 TurboQuant RAG System\n"
            "Fai domande sul paper TurboQuant. Scrivi 'exit' per uscire.",
            title="Benvenuto",
            border_style="blue"
        ))
        
        while True:
            console.print("\n[bold cyan]❓ Domanda:[/bold cyan]", end=" ")
            question = input().strip()
            
            if question.lower() in ['exit', 'quit', 'q', 'esci']:
                console.print("[yellow]👋 Arrivederci![/yellow]")
                break
            
            if not question:
                continue
            
            try:
                response = self.query(question, k=5)
                
                console.print(f"\n[bold green]💡 Risposta ({response.model}, {response.time_taken:.2f}s):[/bold green]")
                console.print(Markdown(response.answer))
                
                # Mostra fonti
                console.print("\n[bold yellow]📚 Fonti:[/bold yellow]")
                for i, src in enumerate(response.sources[:3], 1):
                    page = src.metadata.get('page', '?')
                    section = src.metadata.get('section', '?')
                    preview = src.content[:100].replace('\n', ' ')
                    console.print(f"  {i}. Pagina {page} ({section}) - {preview}...")
                
            except Exception as e:
                console.print(f"[red]❌ Errore: {e}[/red]")


def main():
    """Demo del sistema RAG."""
    import sys
    
    # Inizializza RAG
    rag = OllamaRAG(
        embedding_backend="ollama",
        embedding_model="nomic-embed-text",
        llm_model="llama3.2"
    )
    
    # Verifica argomenti
    pdf_path = "/mnt/okcomputer/upload/2504.19874v1.pdf"
    
    # Indicizza o carica
    store_path = Path("./vector_store")
    if store_path.exists() and (store_path / "index.faiss").exists():
        print("\n📂 Trovato indice esistente, lo carico...")
        rag.load_index()
    else:
        rag.index_document(pdf_path, chunk_size=800, chunk_overlap=150)
    
    # Test query
    test_questions = [
        "Cos'è TurboQuant e qual è il suo obiettivo principale?",
        "Quali sono i vantaggi di TurboQuant rispetto alla Product Quantization?",
        "Spiega l'Algorithm 1 del paper.",
    ]
    
    print("\n" + "="*60)
    print("🧪 TEST QUERY")
    print("="*60)
    
    for q in test_questions[:2]:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print('='*60)
        
        response = rag.query(q, k=3)
        print(f"\nA: {response.answer[:500]}...")
        print(f"\n⏱️  Tempo: {response.time_taken:.2f}s")
    
    # Avvia chat interattiva
    print("\n" + "="*60)
    rag.chat_loop()


if __name__ == "__main__":
    main()
