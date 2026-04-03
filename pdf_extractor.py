"""
PDF Extractor Module
Estrae e processa il testo dal paper TurboQuant per il sistema RAG.
"""

import fitz  # PyMuPDF
import re
from typing import List, Dict, Tuple
from dataclasses import dataclass
from pathlib import Path
import json


@dataclass
class TextChunk:
    """Rappresenta un chunk di testo con metadati."""
    content: str
    page_number: int
    section: str
    chunk_index: int
    char_start: int
    char_end: int


class PDFExtractor:
    """Estrattore avanzato per paper accademici."""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = Path(pdf_path)
        self.doc = None
        self.sections = []
        
    def load(self) -> 'PDFExtractor':
        """Carica il documento PDF."""
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF non trovato: {self.pdf_path}")
        self.doc = fitz.open(self.pdf_path)
        print(f"📄 PDF caricato: {self.pdf_path.name}")
        print(f"   Pagine: {len(self.doc)}")
        return self
    
    def close(self):
        """Chiude il documento."""
        if self.doc:
            self.doc.close()
    
    def extract_text(self, start_page: int = 0, end_page: int = None) -> str:
        """Estrae il testo grezzo dalle pagine specificate."""
        if not self.doc:
            raise ValueError("Carica prima il PDF con .load()")
        
        end_page = end_page or len(self.doc)
        text_parts = []
        
        for page_num in range(start_page, min(end_page, len(self.doc))):
            page = self.doc[page_num]
            text = page.get_text()
            text_parts.append(f"\n--- Pagina {page_num + 1} ---\n{text}")
        
        return "\n".join(text_parts)
    
    def identify_sections(self, text: str) -> List[Tuple[str, str]]:
        """Identifica le sezioni principali del paper."""
        # Pattern comuni nei paper accademici
        section_patterns = [
            r'\n\s*(\d+\s+[A-Z][A-Za-z\s]+)\n',  # "1 Introduction"
            r'\n\s*(Abstract)\s*\n',
            r'\n\s*(References)\s*\n',
            r'\n\s*(Appendix)\s*\n',
            r'\n\s*(Theorem\s+\d+[:.]?)\s*\n',
            r'\n\s*(Algorithm\s+\d+[:.]?)\s*\n',
        ]
        
        sections = []
        current_pos = 0
        
        # Trova tutte le sezioni
        all_matches = []
        for pattern in section_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                all_matches.append((match.start(), match.group(1).strip()))
        
        all_matches.sort(key=lambda x: x[0])
        
        # Estrai contenuto per ogni sezione
        for i, (pos, section_name) in enumerate(all_matches):
            next_pos = all_matches[i + 1][0] if i + 1 < len(all_matches) else len(text)
            section_content = text[pos:next_pos].strip()
            sections.append((section_name, section_content))
        
        return sections
    
    def clean_text(self, text: str) -> str:
        """Pulisce il testo da artefatti e formattazione."""
        # Rimuovi riferimenti a immagini/tabelle
        text = re.sub(r'\[\d+\]\([^\)]+\)', '', text)
        # Rimuovi linee di separatori
        text = re.sub(r'[-=]{3,}', '', text)
        # Normalizza spazi
        text = re.sub(r'\s+', ' ', text)
        # Rimuovi riferimenti arXiv
        text = re.sub(r'\d{4}\s+rpA\s+\d+', '', text)
        text = re.sub(r'\]GL\.sc\[\s+\d+v[\d.]+:viXra', '', text)
        return text.strip()
    
    def create_chunks(
        self, 
        chunk_size: int = 1000, 
        chunk_overlap: int = 200,
        respect_sections: bool = True
    ) -> List[TextChunk]:
        """
        Crea chunk di testo ottimizzati per RAG.
        
        Args:
            chunk_size: Dimensione target per ogni chunk (caratteri)
            chunk_overlap: Sovrapposizione tra chunk consecutivi
            respect_sections: Se True, non spezza le sezioni
        """
        if not self.doc:
            raise ValueError("Carica prima il PDF con .load()")
        
        chunks = []
        chunk_index = 0
        
        for page_num in range(len(self.doc)):
            page = self.doc[page_num]
            text = page.get_text()
            text = self.clean_text(text)
            
            if not text or len(text) < 50:
                continue
            
            # Identifica sezione corrente (semplificato)
            section = self._detect_section(text)
            
            # Crea chunk con sovrapposizione
            start = 0
            while start < len(text):
                end = min(start + chunk_size, len(text))
                
                # Cerca un punto di spezzatura naturale
                if end < len(text):
                    # Cerca fine frase o paragrafo
                    natural_break = text.rfind('. ', start, end)
                    if natural_break > start + chunk_size // 2:
                        end = natural_break + 1
                    else:
                        # Cerca a capo
                        natural_break = text.rfind('\n', start, end)
                        if natural_break > start + chunk_size // 2:
                            end = natural_break
                
                chunk_content = text[start:end].strip()
                if len(chunk_content) > 50:
                    chunks.append(TextChunk(
                        content=chunk_content,
                        page_number=page_num + 1,
                        section=section,
                        chunk_index=chunk_index,
                        char_start=start,
                        char_end=end
                    ))
                    chunk_index += 1
                
                start = end - chunk_overlap if end < len(text) else end
        
        print(f"✂️  Creati {len(chunks)} chunk (size={chunk_size}, overlap={chunk_overlap})")
        return chunks
    
    def _detect_section(self, text: str) -> str:
        """Rileva la sezione dal contenuto del testo."""
        section_keywords = {
            'Abstract': ['abstract'],
            'Introduction': ['introduction', '1 introduction'],
            'Related Work': ['related work', '2 related work'],
            'Methods': ['methods', 'methodology', '3 methods'],
            'Experiments': ['experiments', 'experimental', '4 experiments'],
            'Results': ['results', '5 results'],
            'Conclusion': ['conclusion', 'conclusions', '6 conclusion'],
            'References': ['references', 'bibliography'],
        }
        
        text_lower = text.lower()[:500]  # Controlla solo l'inizio
        
        for section, keywords in section_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return section
        
        return "Unknown"
    
    def extract_key_concepts(self, chunks: List[TextChunk]) -> Dict:
        """Estrae concetti chiave dai chunk per metadati aggiuntivi."""
        concepts = {
            'algorithms': [],
            'theorems': [],
            'equations': [],
            'datasets': [],
            'metrics': []
        }
        
        for chunk in chunks:
            text = chunk.content
            
            # Trova algoritmi
            algo_matches = re.findall(r'Algorithm\s+(\d+)[:\s]*([^\n]+)', text, re.IGNORECASE)
            for match in algo_matches:
                concepts['algorithms'].append(f"Algorithm {match[0]}: {match[1]}")
            
            # Trova teoremi
            theorem_matches = re.findall(r'Theorem\s+(\d+)[:\s]*([^\n]*)', text, re.IGNORECASE)
            for match in theorem_matches:
                concepts['theorems'].append(f"Theorem {match[0]}: {match[1]}")
            
            # Trova equazioni (semplificato)
            eq_matches = re.findall(r'\(\d+\)\s*([^\n]+=[^\n]+)', text)
            concepts['equations'].extend(eq_matches[:3])  # Limita a 3 per chunk
        
        # Rimuovi duplicati
        for key in concepts:
            concepts[key] = list(set(concepts[key]))[:10]  # Max 10 per categoria
        
        return concepts
    
    def save_chunks(self, chunks: List[TextChunk], output_path: str):
        """Salva i chunk in formato JSON."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        data = [
            {
                'content': c.content,
                'page_number': c.page_number,
                'section': c.section,
                'chunk_index': c.chunk_index,
                'char_start': c.char_start,
                'char_end': c.char_end
            }
            for c in chunks
        ]
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 Chunk salvati in: {output_path}")
    
    def load_chunks(self, input_path: str) -> List[TextChunk]:
        """Carica i chunk da file JSON."""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        chunks = [
            TextChunk(
                content=c['content'],
                page_number=c['page_number'],
                section=c['section'],
                chunk_index=c['chunk_index'],
                char_start=c['char_start'],
                char_end=c['char_end']
            )
            for c in data
        ]
        
        print(f"📂 Caricati {len(chunks)} chunk da: {input_path}")
        return chunks


def main():
    """Demo dell'estrattore."""
    import sys
    
    pdf_path = "/mnt/okcomputer/upload/2504.19874v1.pdf"
    
    extractor = PDFExtractor(pdf_path)
    extractor.load()
    
    # Estrai e mostra info
    print("\n" + "="*60)
    print("ESTRAZIONE PDF - TurboQuant Paper")
    print("="*60)
    
    # Crea chunk
    chunks = extractor.create_chunks(chunk_size=800, chunk_overlap=150)
    
    # Estrai concetti chiave
    concepts = extractor.extract_key_concepts(chunks)
    
    print("\n📚 Concetti chiave trovati:")
    for category, items in concepts.items():
        if items:
            print(f"\n  {category.upper()}:")
            for item in items[:5]:
                print(f"    - {item[:80]}...")
    
    # Salva chunk
    extractor.save_chunks(chunks, "/mnt/okcomputer/output/turboquant_ollama_system/data/chunks.json")
    
    # Mostra esempio di chunk
    print("\n" + "="*60)
    print("ESEMPIO DI CHUNK:")
    print("="*60)
    if chunks:
        sample = chunks[5] if len(chunks) > 5 else chunks[0]
        print(f"Chunk #{sample.chunk_index} | Pagina {sample.page_number} | Sezione: {sample.section}")
        print("-" * 60)
        print(sample.content[:500] + "...")
    
    extractor.close()


if __name__ == "__main__":
    main()
