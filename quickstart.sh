#!/bin/bash
# Quickstart script - Avvio rapido del sistema

set -e

# Colori
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${BLUE}🚀 TurboQuant RAG - Quickstart${NC}"
echo

# Attiva ambiente
if [ -d "venv" ]; then
    source venv/bin/activate
    echo -e "${GREEN}✅ Ambiente attivato${NC}"
else
    echo -e "${YELLOW}⚠️  Ambiente non trovato. Esegui prima ./install.sh${NC}"
    exit 1
fi

# Verifica Ollama
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo -e "${YELLOW}⚠️  Ollama non in esecuzione${NC}"
    echo "Avvio Ollama..."
    ollama serve &
    sleep 3
fi

PDF_PATH="/mnt/okcomputer/upload/2504.19874v1.pdf"

# Verifica/indicizza
if [ ! -d "vector_store" ] || [ ! -f "vector_store/index.faiss" ]; then
    echo -e "${BLUE}📚 Indicizzazione documento...${NC}"
    python main.py index "$PDF_PATH"
fi

# Menu
echo
echo "Scegli un'opzione:"
echo "  1) Chat interattiva"
echo "  2) Domanda rapida"
echo "  3) Info sistema"
echo "  4) Esci"
echo
read -p "Scelta [1-4]: " choice

case $choice in
    1)
        python main.py chat
        ;;
    2)
        echo
        read -p "Domanda: " question
        python main.py query "$question"
        ;;
    3)
        python main.py info
        ;;
    4)
        echo "👋 Arrivederci!"
        exit 0
        ;;
    *)
        echo "Scelta non valida"
        exit 1
        ;;
esac
