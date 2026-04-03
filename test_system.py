#!/usr/bin/env python3
"""
Test Suite per TurboQuant RAG System
"""

import unittest
import sys
from pathlib import Path
import numpy as np
import tempfile
import shutil

sys.path.insert(0, str(Path(__file__).parent))

from pdf_extractor import PDFExtractor, TextChunk
from embeddings import EmbeddingManager
from vector_store import FAISSVectorStore
from utils import *


class TestPDFExtractor(unittest.TestCase):
    """Test per PDFExtractor."""
    
    @classmethod
    def setUpClass(cls):
        cls.pdf_path = "/mnt/okcomputer/upload/2504.19874v1.pdf"
        cls.extractor = PDFExtractor(cls.pdf_path)
        cls.extractor.load()
    
    @classmethod
    def tearDownClass(cls):
        cls.extractor.close()
    
    def test_pdf_loaded(self):
        """Verifica che il PDF sia caricato."""
        self.assertIsNotNone(self.extractor.doc)
        self.assertGreater(len(self.extractor.doc), 0)
    
    def test_extract_text(self):
        """Test estrazione testo."""
        text = self.extractor.extract_text(0, 2)
        self.assertIn("TurboQuant", text)
        self.assertIn("Abstract", text)
    
    def test_create_chunks(self):
        """Test creazione chunk."""
        chunks = self.extractor.create_chunks(chunk_size=500, chunk_overlap=100)
        self.assertGreater(len(chunks), 0)
        self.assertIsInstance(chunks[0], TextChunk)
        self.assertTrue(hasattr(chunks[0], 'content'))
        self.assertTrue(hasattr(chunks[0], 'page_number'))


class TestEmbeddings(unittest.TestCase):
    """Test per EmbeddingManager."""
    
    @classmethod
    def setUpClass(cls):
        # Usa sentence-transformers per i test (non richiede Ollama)
        try:
            cls.manager = EmbeddingManager(
                backend="sentence-transformers",
                model="all-MiniLM-L6-v2"
            )
        except:
            cls.manager = None
    
    def test_embedding_dimension(self):
        """Test dimensione embeddings."""
        if self.manager is None:
            self.skipTest("EmbeddingManager non disponibile")
        
        text = "Test embedding"
        emb = self.manager.embed(text)
        self.assertEqual(len(emb), self.manager.get_dimension())
    
    def test_embedding_batch(self):
        """Test batch embeddings."""
        if self.manager is None:
            self.skipTest("EmbeddingManager non disponibile")
        
        texts = ["Test 1", "Test 2", "Test 3"]
        embeddings = self.manager.embed_batch(texts, show_progress=False)
        self.assertEqual(len(embeddings), len(texts))
        self.assertEqual(embeddings.shape[1], self.manager.get_dimension())
    
    def test_similarity(self):
        """Test calcolo similarità."""
        if self.manager is None:
            self.skipTest("EmbeddingManager non disponibile")
        
        query = self.manager.embed("machine learning")
        docs = self.manager.embed_batch(
            ["deep learning", "pizza margherita", "neural networks"],
            show_progress=False
        )
        
        similarities = self.manager.compute_similarity(query, docs)
        self.assertEqual(len(similarities), 3)
        # "deep learning" dovrebbe essere più simile di "pizza"
        self.assertGreater(similarities[0], similarities[1])


class TestVectorStore(unittest.TestCase):
    """Test per FAISSVectorStore."""
    
    def setUp(self):
        self.dim = 128
        self.store = FAISSVectorStore(dimension=self.dim, index_type="flat")
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_add_embeddings(self):
        """Test aggiunta embeddings."""
        n_vectors = 100
        embeddings = np.random.randn(n_vectors, self.dim).astype(np.float32)
        chunks = [f"chunk_{i}" for i in range(n_vectors)]
        
        self.store.add_embeddings(embeddings, chunks)
        self.assertEqual(self.store.index.ntotal, n_vectors)
    
    def test_search(self):
        """Test ricerca."""
        # Aggiungi vettori
        n_vectors = 100
        embeddings = np.random.randn(n_vectors, self.dim).astype(np.float32)
        chunks = [f"chunk_{i}" for i in range(n_vectors)]
        self.store.add_embeddings(embeddings, chunks)
        
        # Cerca
        query = np.random.randn(self.dim).astype(np.float32)
        results = self.store.search(query, k=5)
        
        self.assertEqual(len(results), 5)
        self.assertTrue(all(hasattr(r, 'score') for r in results))
        self.assertTrue(all(hasattr(r, 'content') for r in results))
    
    def test_save_load(self):
        """Test salvataggio e caricamento."""
        # Aggiungi e salva
        embeddings = np.random.randn(50, self.dim).astype(np.float32)
        chunks = [f"chunk_{i}" for i in range(50)]
        self.store.add_embeddings(embeddings, chunks)
        
        self.store.save(self.temp_dir)
        
        # Carica
        new_store = FAISSVectorStore(dimension=self.dim)
        new_store.load(self.temp_dir)
        
        self.assertEqual(new_store.index.ntotal, 50)


class TestUtils(unittest.TestCase):
    """Test per funzioni utility."""
    
    def test_format_time(self):
        """Test formattazione tempo."""
        self.assertEqual(format_time(0.5), "500ms")
        self.assertEqual(format_time(5), "5.00s")
        self.assertIn("m", format_time(120))
    
    def test_truncate_text(self):
        """Test troncamento testo."""
        text = "Questo è un testo molto lungo"
        truncated = truncate_text(text, 20)
        self.assertLessEqual(len(truncated), 20)
        self.assertTrue(truncated.endswith("..."))
    
    def test_count_tokens_approx(self):
        """Test conteggio token."""
        text = "Hello world"
        tokens = count_tokens_approx(text)
        self.assertGreater(tokens, 0)
    
    def test_ensure_dir(self):
        """Test creazione directory."""
        test_dir = tempfile.mkdtemp()
        new_dir = Path(test_dir) / "test_subdir"
        ensure_dir(new_dir)
        self.assertTrue(new_dir.exists())
        shutil.rmtree(test_dir)


class TestIntegration(unittest.TestCase):
    """Test di integrazione."""
    
    def test_full_pipeline(self):
        """Test pipeline completa."""
        pdf_path = "/mnt/okcomputer/upload/2504.19874v1.pdf"
        
        if not Path(pdf_path).exists():
            self.skipTest("PDF non disponibile")
        
        # 1. Estrazione
        extractor = PDFExtractor(pdf_path)
        extractor.load()
        chunks = extractor.create_chunks(chunk_size=300, chunk_overlap=50)
        self.assertGreater(len(chunks), 0)
        
        # 2. Embeddings (usa sentence-transformers)
        try:
            manager = EmbeddingManager(backend="sentence-transformers")
        except:
            extractor.close()
            self.skipTest("EmbeddingManager non disponibile")
        
        texts = [c.content for c in chunks[:10]]  # Limita per velocità
        embeddings = manager.embed_batch(texts, show_progress=False)
        
        # 3. Vector Store
        store = FAISSVectorStore(dimension=manager.get_dimension())
        store.add_embeddings(embeddings, texts)
        
        # 4. Ricerca
        query_emb = manager.embed("What is TurboQuant?")
        results = store.search(query_emb, k=3)
        
        self.assertEqual(len(results), 3)
        
        extractor.close()


def run_tests():
    """Esegue tutti i test."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Aggiungi tutti i test
    suite.addTests(loader.loadTestsFromTestCase(TestPDFExtractor))
    suite.addTests(loader.loadTestsFromTestCase(TestEmbeddings))
    suite.addTests(loader.loadTestsFromTestCase(TestVectorStore))
    suite.addTests(loader.loadTestsFromTestCase(TestUtils))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    print("="*60)
    print("🧪 TurboQuant RAG - Test Suite")
    print("="*60)
    print()
    
    success = run_tests()
    
    print()
    print("="*60)
    if success:
        print("✅ Tutti i test passati!")
    else:
        print("❌ Alcuni test falliti")
    print("="*60)
    
    sys.exit(0 if success else 1)
