#!/bin/bash
# Script di installazione per TurboQuant Ollama RAG System

set -e

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                                                               ║"
echo "║   🔬 TurboQuant RAG - Script di Installazione                 ║"
echo "║                                                               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo

# Colori
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Verifica Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python 3 non trovato!${NC}"
    echo "   Installa Python 3.8+ da https://python.org"
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo -e "${GREEN}✅ Python versione: $PYTHON_VERSION${NC}"

# Verifica Ollama
echo
echo -e "${BLUE}🔍 Verifica Ollama...${NC}"
if ! command -v ollama &> /dev/null; then
    echo -e "${YELLOW}⚠️  Ollama non trovato!${NC}"
    echo
    echo "Installa Ollama:"
    echo "  • macOS/Linux: curl -fsSL https://ollama.com/install.sh | sh"
    echo "  • Windows: scarica da https://ollama.com/download"
    echo
    echo "Dopo l'installazione, riavvia questo script."
    exit 1
fi

echo -e "${GREEN}✅ Ollama trovato${NC}"

# Verifica se Ollama è in esecuzione
echo
echo -e "${BLUE}🔍 Verifica servizio Ollama...${NC}"
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${YELLOW}⚠️  Ollama non è in esecuzione!${NC}"
    echo
    echo "Avvia Ollama con:"
    echo "  ollama serve"
    echo
    exit 1
fi

echo -e "${GREEN}✅ Ollama in esecuzione${NC}"

# Crea ambiente virtuale
echo
echo -e "${BLUE}📦 Creazione ambiente virtuale...${NC}"
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo -e "${GREEN}✅ Ambiente virtuale creato${NC}"
else
    echo -e "${YELLOW}⚠️  Ambiente virtuale già esistente${NC}"
fi

# Attiva ambiente
echo
echo -e "${BLUE}🚀 Attivazione ambiente...${NC}"
source venv/bin/activate

# Aggiorna pip
echo
echo -e "${BLUE}⬆️  Aggiornamento pip...${NC}"
pip install --upgrade pip -q

# Installa dipendenze
echo
echo -e "${BLUE}📥 Installazione dipendenze...${NC}"
pip install -r requirements.txt -q

echo -e "${GREEN}✅ Dipendenze installate${NC}"

# Scarica modelli Ollama consigliati
echo
echo -e "${BLUE}🤖 Download modelli Ollama...${NC}"
echo "Questo potrebbe richiedere alcuni minuti..."
echo

# Verifica e scarica modelli
MODELS=("nomic-embed-text" "llama3.2")
for model in "${MODELS[@]}"; do
    echo -e "${BLUE}  Scaricando $model...${NC}"
    if ollama list | grep -q "$model"; then
        echo -e "${GREEN}  ✅ $model già presente${NC}"
    else
        ollama pull "$model"
        echo -e "${GREEN}  ✅ $model scaricato${NC}"
    fi
    echo
done

# Crea directory dati
echo -e "${BLUE}📁 Creazione directory...${NC}"
mkdir -p data
mkdir -p vector_store
mkdir -p cache
echo -e "${GREEN}✅ Directory create${NC}"

# Verifica PDF
echo
echo -e "${BLUE}📄 Verifica PDF TurboQuant...${NC}"
PDF_PATH="/mnt/okcomputer/upload/2504.19874v1.pdf"
if [ -f "$PDF_PATH" ]; then
    echo -e "${GREEN}✅ PDF trovato: $PDF_PATH${NC}"
else
    echo -e "${YELLOW}⚠️  PDF non trovato in: $PDF_PATH${NC}"
    echo "   Puoi indicizzare un altro PDF con:"
    echo "   python main.py index <percorso_pdf>"
fi

echo
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                                                               ║"
echo "║   ✅ Installazione completata!                                ║"
echo "║                                                               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo
echo "Comandi disponibili:"
echo
echo "  1. Indicizza il PDF:"
echo "     python main.py index $PDF_PATH"
echo
echo "  2. Fai una domanda:"
echo "     python main.py query 'Cos'è TurboQuant?'"
echo
echo "  3. Chat interattiva:"
echo "     python main.py chat"
echo
echo "  4. Info sistema:"
echo "     python main.py info"
echo
echo "Per attivare l'ambiente in futuro:"
echo "  source venv/bin/activate"
echo
