"""
Utility Functions per TurboQuant RAG System
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Any
import hashlib
from datetime import datetime


def get_file_hash(filepath: str) -> str:
    """Calcola hash MD5 di un file."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def ensure_dir(path: str):
    """Crea directory se non esiste."""
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data: Any, filepath: str, indent: int = 2):
    """Salva dati in JSON."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(filepath: str) -> Any:
    """Carica dati da JSON."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_pickle(data: Any, filepath: str):
    """Salva dati in pickle."""
    filepath = Path(filepath)
    ensure_dir(filepath.parent)
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_pickle(filepath: str) -> Any:
    """Carica dati da pickle."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def format_time(seconds: float) -> str:
    """Formatta tempo in formato leggibile."""
    if seconds < 1:
        return f"{seconds*1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Tronca testo a lunghezza massima."""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def count_tokens_approx(text: str) -> int:
    """Stima approssimativa del numero di token."""
    # Approssimazione: ~4 caratteri per token (inglese)
    return len(text) // 4


def split_long_text(text: str, max_tokens: int = 1500) -> List[str]:
    """Divide testo lungo in parti gestibili."""
    words = text.split()
    chunks = []
    current_chunk = []
    current_tokens = 0
    
    for word in words:
        word_tokens = len(word) // 4 + 1
        if current_tokens + word_tokens > max_tokens:
            chunks.append(' '.join(current_chunk))
            current_chunk = [word]
            current_tokens = word_tokens
        else:
            current_chunk.append(word)
            current_tokens += word_tokens
    
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks


def create_prompt_template(system_msg: str, context: str, query: str) -> str:
    """Crea un prompt formattato per LLM."""
    return f"""{system_msg}

CONTESTO:
{context}

DOMANDA:
{query}

RISPOSTA:"""


def log_query(
    query: str, 
    response: str, 
    sources: List[Dict],
    model: str,
    time_taken: float,
    log_file: str = "./data/query_log.jsonl"
):
    """Logga una query per analisi."""
    ensure_dir("./data")
    
    log_entry = {
        'timestamp': datetime.now().isoformat(),
        'query': query,
        'response': response,
        'sources_count': len(sources),
        'model': model,
        'time_taken': time_taken
    }
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')


def get_system_info() -> Dict:
    """Raccoglie informazioni sul sistema."""
    import platform
    import psutil
    
    return {
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'cpu_count': os.cpu_count(),
        'memory_gb': psutil.virtual_memory().total / (1024**3),
        'memory_available_gb': psutil.virtual_memory().available / (1024**3),
    }


def print_colored(text: str, color: str = "white"):
    """Stampa testo colorato (se supportato)."""
    colors = {
        'red': '\033[91m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'magenta': '\033[95m',
        'cyan': '\033[96m',
        'white': '\033[97m',
        'reset': '\033[0m'
    }
    
    color_code = colors.get(color, colors['white'])
    reset_code = colors['reset']
    
    print(f"{color_code}{text}{reset_code}")


def benchmark_embedding_speed(
    embedder,
    texts: List[str],
    batch_sizes: List[int] = [1, 8, 16, 32]
) -> Dict:
    """Benchmark velocità embeddings."""
    import time
    
    results = {}
    
    for batch_size in batch_sizes:
        start = time.time()
        embedder.embed_batch(texts[:batch_size], batch_size=batch_size, show_progress=False)
        elapsed = time.time() - start
        
        results[batch_size] = {
            'time': elapsed,
            'texts_per_second': batch_size / elapsed
        }
    
    return results


class ProgressTracker:
    """Tracker per operazioni lunghe."""
    
    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = datetime.now()
    
    def update(self, n: int = 1):
        """Aggiorna progresso."""
        self.current += n
        percent = (self.current / self.total) * 100
        elapsed = (datetime.now() - self.start_time).total_seconds()
        
        if self.current > 0:
            eta = (elapsed / self.current) * (self.total - self.current)
            eta_str = format_time(eta)
        else:
            eta_str = "N/A"
        
        print(f"\r{self.description}: {self.current}/{self.total} ({percent:.1f}%) - ETA: {eta_str}", end='')
    
    def finish(self):
        """Completa il tracking."""
        elapsed = (datetime.now() - self.start_time).total_seconds()
        print(f"\n✅ Completato in {format_time(elapsed)}")


def validate_pdf_path(path: str) -> bool:
    """Valida percorso PDF."""
    p = Path(path)
    if not p.exists():
        print_colored(f"❌ File non trovato: {path}", "red")
        return False
    if not p.suffix.lower() == '.pdf':
        print_colored(f"❌ Non è un PDF: {path}", "red")
        return False
    return True


def get_cache_path(key: str, cache_dir: str = "./cache") -> Path:
    """Restituisce path per file di cache."""
    cache_key = hashlib.md5(key.encode()).hexdigest()
    return Path(cache_dir) / f"{cache_key}.pkl"


def clear_cache(cache_dir: str = "./cache"):
    """Pulisce la cache."""
    cache_path = Path(cache_dir)
    if cache_path.exists():
        for f in cache_path.glob("*.pkl"):
            f.unlink()
        print_colored("✅ Cache pulita", "green")
    else:
        print_colored("ℹ️ Nessuna cache da pulire", "yellow")


# Esempi di uso
if __name__ == "__main__":
    print("Utility Functions Demo")
    print("=" * 50)
    
    # Test formattazione tempo
    print(f"1.5s -> {format_time(1.5)}")
    print(f"0.1s -> {format_time(0.1)}")
    print(f"120s -> {format_time(120)}")
    
    # Test truncate
    long_text = "Questo è un testo molto lungo che verrà troncato"
    print(f"\nTruncate: {truncate_text(long_text, 30)}")
    
    # Test token count
    print(f"\nToken stimati: {count_tokens_approx(long_text)}")
    
    # Test system info
    info = get_system_info()
    print(f"\nSystem Info:")
    for k, v in info.items():
        print(f"  {k}: {v}")
