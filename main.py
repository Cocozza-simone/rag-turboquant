#!/usr/bin/env python3
"""
TurboQuant Ollama RAG System - CLI Principale

Sistema completo per interrogare il paper TurboQuant con Ollama.

Usage:
    python main.py index <pdf_path>              # Indicizza un PDF
    python main.py query "domanda"               # Fai una domanda
    python main.py chat                          # Chat interattiva
    python main.py info                          # Info sul sistema
"""

import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from rag_engine_optimized import OllamaRAGFast as OllamaRAG
from pdf_extractor import PDFExtractor


console = Console()


def print_banner():
    """Stampa il banner di benvenuto."""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║   🔬 TurboQuant RAG System                                    ║
    ║   Interroga paper accademici con Ollama                       ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    console.print(banner, style="cyan")


def cmd_index(args):
    """Comando: indicizza una sorgente."""
    source_path = args.source_path
    path_obj = Path(source_path)
    is_url = source_path.startswith(("http://", "https://"))
    
    if not is_url and not path_obj.exists():
        console.print(f"[red]❌ Sorgente non trovata: {source_path}[/red]")
        sys.exit(1)
    
    display_name = path_obj.name if not is_url else source_path
    console.print(Panel(
        f"📚 Indicizzazione: [bold]{display_name}[/bold]\n"
        f"Tipo: {args.source_type} | Chunk size: {args.chunk_size} | Overlap: {args.chunk_overlap}\n"
        f"SentenceSplitter: {'Sì' if args.use_sentence_splitter else 'No'}",
        title="Indexing",
        border_style="blue"
    ))
    
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        progress.add_task("Inizializzazione...", total=None)
        
        rag = OllamaRAG(
            embedding_backend=args.embedding_backend,
            embedding_model=args.embedding_model,
            llm_model=args.llm_model,
            vector_store_dir=args.store_dir,
            index_type=args.index_type
        )
    
    rag.index_document(
        source_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        save=True,
        use_sentence_splitter=args.use_sentence_splitter,
        source_type=args.source_type,
    )
    
    console.print("\n[green]✅ Indicizzazione completata![/green]")
    console.print(f"   Vector store: {args.store_dir}")


def cmd_query(args):
    """Comando: fai una domanda."""
    store_path = Path(args.store_dir)
    
    if not store_path.exists():
        console.print(f"[red]❌ Indice non trovato in: {store_path}[/red]")
        console.print("   Esegui prima: python main.py index <pdf_path>")
        sys.exit(1)
    
    rag = OllamaRAG(
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        vector_store_dir=args.store_dir,
        index_type=args.index_type
    )
    
    console.print(f"[blue]📂 Caricamento indice...[/blue]")
    rag.load_index()
    
    console.print(Panel(
        f"[bold]{args.question}[/bold]",
        title="❓ Domanda",
        border_style="cyan"
    ))
    
    if args.stream:
        # Modalità streaming - mostra risposta in tempo reale
        console.print(f"\n[bold green]💡 Risposta ({args.llm_model}):[/bold green]")
        full_response = ""
        for chunk in rag.query(
            args.question,
            k=args.top_k,
            temperature=args.temperature,
            show_sources=args.show_sources,
            stream=True,
            use_wikipedia=args.use_wikipedia
        ):
            print(chunk, end='', flush=True)
            full_response += chunk
        print()  # newline
        response = type('obj', (object,), {'answer': full_response, 'sources': [], 'model': args.llm_model, 'time_taken': 0})()
    else:
        # Modalità normale
        response = rag.query(
            args.question,
            k=args.top_k,
            temperature=args.temperature,
            show_sources=args.show_sources,
            use_wikipedia=args.use_wikipedia
        )
        
        console.print(Panel(
            response.answer,
            title=f"💡 Risposta ({response.model}, {response.time_taken:.2f}s)",
            border_style="green"
        ))
    
    if args.show_sources:
        table = Table(title="📚 Fonti")
        table.add_column("#", style="cyan", justify="right")
        table.add_column("Pagina", style="magenta")
        table.add_column("Sezione", style="yellow")
        table.add_column("Score", style="green")
        table.add_column("Preview", style="white")
        
        for i, src in enumerate(response.sources, 1):
            preview = src.content[:60].replace('\n', ' ') + "..."
            table.add_row(
                str(i),
                str(src.metadata.get('page', '?')),
                src.metadata.get('section', '?')[:20],
                f"{src.score:.3f}",
                preview
            )
        
        console.print(table)


def cmd_chat(args):
    """Comando: chat interattiva."""
    store_path = Path(args.store_dir)
    
    rag = OllamaRAG(
        embedding_backend=args.embedding_backend,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        vector_store_dir=args.store_dir,
        index_type=args.index_type
    )
    
    if store_path.exists() and (store_path / "index.faiss").exists():
        console.print("[blue]📂 Caricamento indice esistente...[/blue]")
        rag.load_index()
    else:
        console.print("[yellow]⚠️  Nessun indice trovato. Devi prima indicizzare un PDF.[/yellow]")
        console.print("   Esegui: python main.py index <pdf_path>")
        sys.exit(1)
    
    rag.chat_loop()


def cmd_info(args):
    """Comando: mostra informazioni."""
    print_banner()
    
    table = Table(title="Configurazione Sistema")
    table.add_column("Parametro", style="cyan")
    table.add_column("Valore", style="green")
    
    table.add_row("Embedding Backend", args.embedding_backend)
    table.add_row("Embedding Model", args.embedding_model)
    table.add_row("LLM Model", args.llm_model)
    table.add_row("Vector Store", args.store_dir)
    
    console.print(table)
    
    # Info sul PDF
    pdf_path = Path("/mnt/okcomputer/upload/2504.19874v1.pdf")
    if pdf_path.exists():
        extractor = PDFExtractor(str(pdf_path))
        extractor.load()
        
        info_table = Table(title="📄 Informazioni PDF")
        info_table.add_column("Proprietà", style="cyan")
        info_table.add_column("Valore", style="green")
        
        info_table.add_row("Nome", pdf_path.name)
        info_table.add_row("Pagine", str(len(extractor.doc)))
        info_table.add_row("Dimensione", f"{pdf_path.stat().st_size / 1024:.1f} KB")
        
        console.print(info_table)
        extractor.close()
    
    # Stato indice
    store_path = Path(args.store_dir)
    if store_path.exists():
        status = "[green]✅ Presente[/green]" if (store_path / "index.faiss").exists() else "[yellow]⚠️  Incompleto[/yellow]"
    else:
        status = "[red]❌ Non creato[/red]"
    
    console.print(f"\nIndice: {status}")
    
    # Modelli Ollama consigliati
    models_table = Table(title="🤖 Modelli Ollama Consigliati")
    models_table.add_column("Modello", style="cyan")
    models_table.add_column("Uso", style="green")
    models_table.add_column("Download", style="yellow")
    
    models_table.add_row("llama3.2", "Chat generale (3B params)", "ollama pull llama3.2")
    models_table.add_row("mistral", "Ragionamento avanzato (7B)", "ollama pull mistral")
    models_table.add_row("nomic-embed-text", "Embeddings", "ollama pull nomic-embed-text")
    models_table.add_row("mxbai-embed-large", "Embeddings (migliore)", "ollama pull mxbai-embed-large")
    
    console.print(models_table)


def main():
    """Entry point principale."""
    parser = argparse.ArgumentParser(
        description="TurboQuant Ollama RAG System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Esempi:
  # Indicizza il paper
  python main.py index /mnt/okcomputer/upload/2504.19874v1.pdf
  
  # Fai una domanda
  python main.py query "Cos'è TurboQuant?"
  
  # Chat interattiva
  python main.py chat
  
  # Info sistema
  python main.py info
        """
    )
    
    # Argomenti globali
    parser.add_argument(
        '--embedding-backend',
        default='ollama',
        choices=['ollama', 'sentence-transformers'],
        help='Backend per embeddings'
    )
    parser.add_argument(
        '--embedding-model',
        default='nomic-embed-text',
        help='Modello per embeddings'
    ) 
    parser.add_argument(
        '--llm-model',
        default='llama3.2',
        help='Modello LLM (llama3.2=default, tinyllama=veloce)'
    )
    parser.add_argument(
        '--store-dir',
        default='./vector_store',
        help='Directory per il vector store'
    )
    parser.add_argument(
        '--index-type',
        default='hnsw',
        choices=['flat', 'hnsw', 'ivf'],
        help='Tipo indice FAISS (hnsw=veloce, flat=preciso)'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Comandi disponibili')
    
    # Comando: index
    index_parser = subparsers.add_parser('index', help='Indicizza un documento, una directory o un URL')
    index_parser.add_argument('source_path', help='Percorso al PDF, directory o URL')
    index_parser.add_argument('--chunk-size', type=int, default=800, help='Dimensione chunk')
    index_parser.add_argument('--chunk-overlap', type=int, default=150, help='Sovrapposizione')
    index_parser.add_argument('--use-sentence-splitter', action='store_true', help='Usa SentenceSplitter')
    index_parser.add_argument('--source-type', default='auto', choices=['auto', 'pdf', 'dir', 'web'], help='Tipo sorgente')
    index_parser.set_defaults(func=cmd_index)
    
    # Comando: query
    query_parser = subparsers.add_parser('query', help='Fai una domanda')
    query_parser.add_argument('question', help='Domanda da fare')
    query_parser.add_argument('-k', '--top-k', type=int, default=5, help='Numero di fonti')
    query_parser.add_argument('-t', '--temperature', type=float, default=0.3, help='Temperatura LLM')
    query_parser.add_argument('--stream', action='store_true', help='Stream risposta in tempo reale')
    query_parser.add_argument('--no-sources', dest='show_sources', action='store_false', help='Nascondi fonti')
    query_parser.add_argument('--use-wikipedia', action='store_true', help='Arricchisci risposta con Wikipedia')
    query_parser.set_defaults(func=cmd_query, show_sources=True)
    
    # Comando: chat
    chat_parser = subparsers.add_parser('chat', help='Chat interattiva')
    chat_parser.set_defaults(func=cmd_chat)
    
    # Comando: info
    info_parser = subparsers.add_parser('info', help='Info sul sistema')
    info_parser.set_defaults(func=cmd_info)
    
    args = parser.parse_args()
    
    if not args.command:
        print_banner()
        parser.print_help()
        sys.exit(0)
    
    args.func(args)


if __name__ == "__main__":
    main()
