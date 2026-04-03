"""
RAG Engine Module - OPTIMIZED VERSION
Motore RAG con prestazioni migliorate e architettura modulare ispirata a LlamaHub.
"""

import requests
import json
from typing import List, Dict, Optional, Generator, Union
from dataclasses import dataclass
from pathlib import Path
import time
import asyncio
import aiohttp

from pdf_extractor import PDFExtractor
from embeddings_optimized import EmbeddingManagerFast
from vector_store_optimized import FAISSVectorStoreFast, SearchResult
from schema import Document, TextNode, NodeWithScore


@dataclass
class RAGResponse:
    """Risposta del sistema RAG."""
    answer: str
    sources: List[SearchResult]
    model: str
    tokens_generated: int
    time_taken: float


class OllamaRAGFast:
    """
    Sistema RAG ottimizzato con caching, batch processing e componenti modulari.
    """
    
    DEFAULT_SYSTEM_PROMPT = """Sei un assistente esperto che analizza paper accademici usando il metodo ReAct (Reasoning + Acting).

## METODO REACT
Segui sempre questi passaggi:

**1. THOUGHT (Ragionamento):**
Analizza la domanda e identifica:
- Cosa viene chiesto esattamente
- Quali informazioni dal contesto sono rilevanti
- Quali concetti tecnici devi spiegare
- Quali connessioni puoi fare tra le idee

**2. ACTION (Azione):**
Basandoti sul contesto fornito:
- Estrai le informazioni pertinenti
- Organizza i dati in modo logico
- Prepara spiegazioni chiare

**3. ANSWER (Risposta Finale):**
Fornisci una risposta strutturata con:
- **Definizione/Introduzione**: Cosa è e a cosa serve
- **Dettagli Tecnici**: Come funziona (algoritmi, formule, metodi)
- **Vantaggi/Innovazioni**: Cosa lo rende speciale
- **Applicazioni**: Dove viene usato
- **Evidenzia dal contesto**: "Secondo il documento (pagina X)..."
- **Conclusione**: Sintesi finale

## REGOLE
- Cita SEMPRE la pagina: "(pagina X)"
- Se non trovi l'informazione, dì: "Non trovo questa informazione nel documento"
- Usa bullet points per chiarezza
- Spiega concetti tecnici accessibilmente

CONTESTO DEL DOCUMENTO:"""
    
    def __init__(
        self,
        embedding_backend: str = "ollama",
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        ollama_url: str = "http://localhost:11434",
        vector_store_dir: str = "./vector_store",
        index_type: str = "hnsw",
        max_workers: int = 8
    ):
        self.ollama_url = ollama_url.rstrip('/')
        self.llm_model = llm_model
        self.vector_store_dir = Path(vector_store_dir)
        self._session = requests.Session()
        
        print("="*60)
        print("🚀 INIZIALIZZAZIONE SISTEMA RAG (OTTIMIZZATO)")
        print("="*60)
        
        print("\n📡 Configurazione Embeddings...")
        self.embedding_manager = EmbeddingManagerFast(
            backend=embedding_backend,
            model=embedding_model,
            max_workers=max_workers
        )
        
        print("\n📊 Configurazione Vector Store...")
        self.vector_store = FAISSVectorStoreFast(
            dimension=self.embedding_manager.get_dimension(),
            index_type=index_type
        )
        
        self._check_ollama_connection()
        
        self.is_indexed = False
        self._query_cache = {}
    
    def _check_ollama_connection(self):
        """Verifica la connessione con Ollama."""
        try:
            response = self._session.get(
                f"{self.ollama_url}/api/tags",
                timeout=5
            )
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                
                print(f"\n🤖 Modelli disponibili:")
                for name in model_names[:10]:
                    marker = " ✅" if self.llm_model in name else ""
                    print(f"   • {name}{marker}")
                
                if not any(self.llm_model in m for m in model_names):
                    print(f"\n⚠️  Modello '{self.llm_model}' non trovato!")
        except Exception as e:
            print(f"❌ Errore connessione: {e}")
    
    def index_document(
        self, 
        source_path: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
        save: bool = True,
        use_sentence_splitter: bool = False,
        source_type: str = "auto",
    ):
        """
        Indicizza una sorgente documentale (PDF, directory, URL web).
        
        Args:
            source_path: Percorso al file, directory o URL.
            chunk_size: Dimensione target dei chunk.
            chunk_overlap: Sovrapposizione tra chunk.
            save: Se salvare l'indice.
            use_sentence_splitter: Se True, usa SentenceSplitter (migliore qualità).
            source_type: 'auto', 'pdf', 'dir', 'web'.
        """
        print("\n" + "="*60)
        print("📚 INDICIZZAZIONE DOCUMENTO")
        print("="*60)
        
        start_time = time.time()
        path_obj = Path(source_path)
        
        # Determina tipo sorgente
        if source_type == "auto":
            if source_path.startswith(("http://", "https://")):
                source_type = "web"
            elif path_obj.is_dir():
                source_type = "dir"
            else:
                source_type = "pdf"
        
        print(f"   Tipo sorgente: {source_type}")
        print(f"   Chunking: {'SentenceSplitter' if use_sentence_splitter else 'Legacy'}")
        
        # Carica documenti
        documents = self._load_documents(source_path, source_type)
        
        # Chunking
        if use_sentence_splitter:
            from node_parsers.sentence_splitter import SentenceSplitter
            parser = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            nodes = parser.get_nodes_from_documents(documents)
        else:
            if source_type == "pdf":
                # Fallback al chunking legacy per retrocompatibilità
                extractor = PDFExtractor(source_path)
                extractor.load()
                legacy_chunks = extractor.create_chunks(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                nodes = [
                    TextNode(
                        text=c.content,
                        metadata={
                            "page": c.page_number,
                            "section": c.section,
                            "source": path_obj.name,
                        }
                    )
                    for c in legacy_chunks
                ]
                extractor.close()
                # Salva metadati estratti
                self._last_extractor = extractor
            else:
                from node_parsers.character_splitter import CharacterSplitter
                parser = CharacterSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                nodes = parser.get_nodes_from_documents(documents)
        
        if not nodes:
            print("⚠️ Nessun nodo generato. Verifica la sorgente.")
            return
        
        # Genera embeddings
        texts = [n.text for n in nodes]
        print(f"\n🔮 Generazione embeddings (con cache)... {len(nodes)} nodi")
        embeddings = self.embedding_manager.embed_batch(
            texts,
            batch_size=32,
            show_progress=True,
            use_cache=True
        )
        
        # Prepara metadati
        metadata = [n.metadata for n in nodes]
        
        # Aggiungi al vector store
        self.vector_store.add_embeddings(embeddings, nodes, metadata)
        
        # Salva
        if save:
            self.vector_store_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store.save(self.vector_store_dir)
            self._save_nodes(nodes, self.vector_store_dir / "chunks.json")
        
        self.is_indexed = True
        elapsed = time.time() - start_time
        print(f"\n✅ Documento indicizzato!")
        print(f"   Nodi: {len(nodes)}")
        print(f"   Tempo totale: {elapsed:.2f}s")
        self.embedding_manager.print_stats()
    
    def _load_documents(self, source_path: str, source_type: str) -> List[Document]:
        """Carica i Document dalla sorgente specificata."""
        if source_type == "web":
            from readers.web_reader import WebPageReader
            reader = WebPageReader(html_to_text=True)
            return reader.load_data(urls=[source_path])
        
        if source_type == "dir":
            from readers.directory_reader import DirectoryReader
            reader = DirectoryReader(input_dir=source_path)
            return reader.load_data()
        
        if source_type == "pdf":
            extractor = PDFExtractor(source_path)
            extractor.load()
            documents = []
            for page_num in range(len(extractor.doc)):
                text = extractor.doc[page_num].get_text()
                if text.strip():
                    documents.append(Document(
                        text=text,
                        metadata={
                            "source": Path(source_path).name,
                            "page_label": page_num + 1,
                            "page": page_num + 1,
                        }
                    ))
            extractor.close()
            return documents
        
        raise ValueError(f"Tipo sorgente non supportato: {source_type}")
    
    def _save_nodes(self, nodes: List[TextNode], output_path: Path):
        """Salva i nodi in formato JSON compatibile con la GUI."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = []
        for i, node in enumerate(nodes):
            data.append({
                'content': node.text,
                'page_number': node.metadata.get('page', node.metadata.get('page_label', 1)),
                'section': node.metadata.get('section', node.metadata.get('source', 'Unknown')),
                'chunk_index': i,
                'char_start': 0,
                'char_end': len(node.text)
            })
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"💾 Nodi salvati in: {output_path}")
    
    def load_index(self, directory: str = None):
        """Carica un indice esistente."""
        directory = directory or self.vector_store_dir
        print(f"\n📂 Caricamento indice...")
        start = time.time()
        self.vector_store.load(directory)
        self.is_indexed = True
        print(f"✅ Indice caricato in {time.time()-start:.2f}s")
    
    def retrieve(
        self, 
        query: str, 
        k: int = 5,
        filter_section: str = None,
        use_cache: bool = True,
        postprocessors: Optional[List] = None,
    ) -> List[SearchResult]:
        """
        Recupera chunk rilevanti con caching e postprocessing opzionale.
        """
        if not self.is_indexed:
            raise ValueError("Devi prima indicizzare o caricare un documento!")
        
        cache_key = f"{query}:{k}:{filter_section}"
        if use_cache and cache_key in self._query_cache and not postprocessors:
            return self._query_cache[cache_key]
        
        query_emb = self.embedding_manager.embed(query, use_cache=True)
        
        filter_fn = None
        if filter_section:
            filter_fn = lambda chunk, meta: meta.get('section') == filter_section
        
        results = self.vector_store.search(query_emb, k=k, filter_fn=filter_fn)
        
        # Postprocessing modulare
        if postprocessors and results:
            nodes = []
            for r in results:
                node = TextNode(text=r.content, metadata=dict(r.metadata))
                nodes.append(NodeWithScore(node=node, score=r.score))
            
            for pp in postprocessors:
                nodes = pp.postprocess_nodes(nodes, query=query)
            
            results = [
                SearchResult(
                    chunk_index=i,
                    score=n.score,
                    content=n.text,
                    metadata=n.metadata
                )
                for i, n in enumerate(nodes)
            ]
        
        if use_cache and not postprocessors:
            self._query_cache[cache_key] = results
            if len(self._query_cache) > 1000:
                self._query_cache.clear()
        
        return results

    def generate(
        self,
        query: str,
        context: str,
        system_prompt: str = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        stream: bool = False,
        conversation_history: list = None
    ) -> Union[str, Generator]:
        """Genera risposta con Ollama, mantenendo memoria conversazionale."""
        system = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        
        history_text = ""
        if conversation_history and len(conversation_history) > 0:
            history_text = "\n\n=== CRONOLOGIA CONVERSAZIONE ===\n"
            for msg in conversation_history[-6:]:
                if msg["role"] == "user":
                    history_text += f"Utente: {msg['content']}\n"
                else:
                    content = msg['content'][:500] if len(msg['content']) > 500 else msg['content']
                    history_text += f"Assistente: {content}\n"
            history_text += "=== FINE CRONOLOGIA ===\n\n"
        
        prompt = f"""{system}{history_text}

CONTESTO ATTUALE:
{context}

DOMANDA ATTUALE:
{query}

RISPOSTA (considera la cronologia sopra se rilevante):"""
        
        response = self._session.post(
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
        """Streama la risposta."""
        for line in response.iter_lines():
            if line:
                data = json.loads(line)
                if 'response' in data:
                    yield data['response']
    
    def _enrich_with_wikipedia(self, query: str, lang: str = "it") -> str:
        """Recupera contesto aggiuntivo da Wikipedia."""
        try:
            from readers.wikipedia_reader import WikipediaReader
            reader = WikipediaReader(lang=lang)
            titles = reader.search(query, results=2)
            if not titles:
                return ""
            summaries = []
            for title in titles:
                summary = reader.summary(title, sentences=5)
                if summary:
                    summaries.append(f"Wikipedia - {title}:\n{summary}")
            return "\n\n".join(summaries)
        except Exception as e:
            print(f"⚠️ Errore Wikipedia enrichment: {e}")
            return ""
    
    def query(
        self,
        question: str,
        k: int = 5,
        temperature: float = 0.4,
        show_sources: bool = True,
        stream: bool = False,
        max_tokens: int = 4000,
        conversation_history: list = None,
        use_wikipedia: bool = False,
        wikipedia_lang: str = "it",
        postprocessors: Optional[List] = None,
    ) -> Union[RAGResponse, Generator]:
        """
        Query completa: retrieval + generation con enrichment opzionale.
        """
        start_time = time.time()
        
        # 1. Retrieval
        results = self.retrieve(question, k=k, postprocessors=postprocessors)
        
        # 2. Costruisci contesto
        context_parts = []
        if results:
            for i, r in enumerate(results):
                source_info = f"[Fonte {i+1}: Pagina {r.metadata.get('page', '?')}, Sezione: {r.metadata.get('section', 'N/A')}]"
                content = r.content[:1500] if len(r.content) > 1500 else r.content
                context_parts.append(f"{source_info}\n{content}")
        
        # 3. Wikipedia enrichment
        wiki_context = ""
        if use_wikipedia:
            wiki_context = self._enrich_with_wikipedia(question, lang=wikipedia_lang)
            if wiki_context:
                context_parts.append(f"[Contesto aggiuntivo da Wikipedia]\n{wiki_context}")
        
        if not context_parts:
            return RAGResponse(
                answer="Non ho trovato informazioni rilevanti nel documento o nelle fonti esterne.",
                sources=[],
                model=self.llm_model,
                tokens_generated=0,
                time_taken=time.time() - start_time
            )
        
        context = "\n\n---\n\n".join(context_parts)
        
        if show_sources:
            print(f"\n📚 Fonti trovate ({len(results)} documentali + {'Wikipedia' if wiki_context else 'nessuna'} web):")
            for r in results:
                print(f"   • Pagina {r.metadata.get('page', '?')} | Score: {r.score:.3f}")
        
        # 4. Generazione risposta
        print(f"\n🤖 Generazione risposta con {self.llm_model}...")
        
        if stream:
            return self.generate(
                question, context, 
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                conversation_history=conversation_history
            )
        else:
            answer = self.generate(
                question, context,
                temperature=temperature,
                max_tokens=max_tokens,
                conversation_history=conversation_history
            )
            
            elapsed = time.time() - start_time
            
            if not answer or answer.strip() == "":
                answer = "⚠️ Il modello non ha generato una risposta. Prova a riformulare la domanda."
            
            return RAGResponse(
                answer=answer,
                sources=results,
                model=self.llm_model,
                tokens_generated=len(answer.split()),
                time_taken=elapsed
            )
    
    def batch_query(
        self,
        questions: List[str],
        k: int = 5,
        show_progress: bool = True
    ) -> List[RAGResponse]:
        """Processa multiple query in sequenza."""
        responses = []
        iterator = enumerate(questions)
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(list(iterator), desc="🔍 Queries")
            except ImportError:
                pass
        
        for i, question in iterator:
            print(f"\n{'='*60}")
            print(f"Q{i+1}: {question}")
            print('='*60)
            response = self.query(question, k=k)
            responses.append(response)
            print(f"\n💡 Risposta ({response.time_taken:.2f}s):")
            print(response.answer[:500] + "..." if len(response.answer) > 500 else response.answer)
        
        return responses
    
    def chat_loop(self):
        """Loop chat interattivo con streaming."""
        from rich.console import Console
        from rich.panel import Panel
        from rich.markdown import Markdown
        
        console = Console()
        
        console.print(Panel.fit(
            "🤖 TurboQuant RAG System - Chat Interattiva\n"
            "Comandi:\n"
            "  exit, quit, q  - Uscire\n"
            "  stats          - Statistiche cache\n"
            "  stream         - Attiva/disattiva streaming\n"
            "  wiki           - Attiva/disattiva Wikipedia enrichment",
            title="Benvenuto",
            border_style="blue"
        ))
        
        use_stream = True
        use_wiki = False
        
        while True:
            console.print("\n[bold cyan]❓ Domanda:[/bold cyan]", end=" ")
            question = input().strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                console.print("[yellow]👋 Arrivederci![/yellow]")
                break
            
            if question.lower() == 'stats':
                self.embedding_manager.print_stats()
                continue
            
            if question.lower() == 'stream':
                use_stream = not use_stream
                console.print(f"[blue]Streaming: {'ON' if use_stream else 'OFF'}[/blue]")
                continue
            
            if question.lower() == 'wiki':
                use_wiki = not use_wiki
                console.print(f"[blue]Wikipedia enrichment: {'ON' if use_wiki else 'OFF'}[/blue]")
                continue
            
            if not question:
                continue
            
            try:
                if use_stream:
                    console.print(f"\n[bold green]💡 Risposta:[/bold green] ", end='')
                    full_answer = ""
                    for chunk in self.query(question, k=5, stream=True, use_wikipedia=use_wiki):
                        print(chunk, end='', flush=True)
                        full_answer += chunk
                    print()
                else:
                    response = self.query(question, k=5, stream=False, use_wikipedia=use_wiki)
                    console.print(f"\n[bold green]💡 Risposta ({response.time_taken:.2f}s):[/bold green]")
                    console.print(Markdown(response.answer))
                    
                    if response.sources:
                        console.print("\n[bold yellow]📚 Fonti:[/bold yellow]")
                        for i, src in enumerate(response.sources[:3], 1):
                            page = src.metadata.get('page', '?')
                            section = src.metadata.get('section', '?')
                            preview = src.content[:80].replace('\n', ' ')
                            console.print(f"  {i}. Pagina {page} ({section}) - {preview}...")
            except Exception as e:
                console.print(f"[red]❌ Errore: {e}[/red]")
