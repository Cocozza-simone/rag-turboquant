# 🚀 Quick Start Guide

Guida rapida per iniziare con TurboQuant RAG System in 5 minuti.

## ⚡ 5 Minuti Setup

### 1. Installa Ollama
```bash
# macOS/Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: scarica da https://ollama.com/download
```

### 2. Avvia Ollama
```bash
ollama serve
```

### 3. Scarica Modelli
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### 4. Installa il Sistema
```bash
cd turboquant_ollama_system

# Linux/Mac
chmod +x install.sh && ./install.sh

# Windows
install.bat
```

## 🎯 Primi Passi

### Indicizza il Paper
```bash
python main.py index /mnt/okcomputer/upload/2504.19874v1.pdf
```

### Fai la Prima Domanda
```bash
python main.py query "Cos'è TurboQuant?"
```

### Chat Interattiva
```bash
python main.py chat
```

## 💬 Esempi di Domande

```bash
# Concetti base
python main.py query "Spiega la quantizzazione vettoriale"

# Algoritmi
python main.py query "Descrivi l'Algorithm 1"

# Teoremi
python main.py query "Qual è il Theorem 1?"

# Applicazioni
python main.py query "Come si usa per la KV cache?"

# Confronti
python main.py query "Confronta con Product Quantization"
```

## 🔧 Configurazione Veloce

### Usa Modelli Diversi
```bash
# Migliore qualità embeddings
python main.py query "..." --embedding-model mxbai-embed-large

# Migliore ragionamento LLM
python main.py query "..." --llm-model mistral

# Più fonti
python main.py query "..." --top-k 10

# Più creativo
python main.py query "..." --temperature 0.5
```

## 📊 Monitoraggio

### Info Sistema
```bash
python main.py info
```

### Test Sistema
```bash
python test_system.py
```

## 🆘 Troubleshooting

### Ollama non risponde
```bash
# Verifica
ollama serve

# Verifica modelli
ollama list
```

### Errore "Modello non trovato"
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### Ricrea Indice
```bash
rm -rf vector_store/
python main.py index /mnt/okcomputer/upload/2504.19874v1.pdf
```

## 🎓 Workflow Tipico

```bash
# 1. Setup (una volta)
./install.sh

# 2. Indicizza (una volta per PDF)
python main.py index paper.pdf

# 3. Esplora (tante volte)
python main.py chat

# 4. Domande specifiche
python main.py query "Spiega il teorema principale"
```

## 📈 Performance Tips

- **Velocità**: Usa `llama3.2` (3B params)
- **Qualità**: Usa `mistral` (7B params)
- **Embeddings**: `nomic-embed-text` è veloce
- **Chunk size**: 800 è un buon default
- **Top-k**: 5 fonti sono sufficienti

## 🎉 Sei Pronto!

Ora puoi interrogare il paper TurboQuant come se parlassi con un esperto!

```bash
python main.py chat
```

Buon apprendimento! 🚀📚
