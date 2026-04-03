@echo off
chcp 65001 >nul
REM Script di installazione per Windows

echo ╔═══════════════════════════════════════════════════════════════╗
echo ║                                                               ║
echo ║   🔬 TurboQuant RAG - Installazione Windows                   ║
echo ║                                                               ║
echo ╚═══════════════════════════════════════════════════════════════╝
echo.

REM Verifica Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python non trovato!
    echo    Installa Python 3.8+ da https://python.org
    exit /b 1
)
echo ✅ Python trovato

REM Verifica Ollama
curl -s http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    echo ⚠️  Ollama non in esecuzione!
    echo    Avvia Ollama prima di continuare.
    exit /b 1
)
echo ✅ Ollama in esecuzione

REM Crea ambiente virtuale
echo.
echo 📦 Creazione ambiente virtuale...
if not exist venv (
    python -m venv venv
    echo ✅ Ambiente creato
) else (
    echo ⚠️  Ambiente già esistente
)

REM Attiva ambiente
call venv\Scripts\activate

REM Installa dipendenze
echo.
echo 📥 Installazione dipendenze...
uv pip install -q --upgrade pip
uv pip install -q -r requirements.txt
echo ✅ Dipendenze installate

REM Crea directory
echo.
echo 📁 Creazione directory...
if not exist data mkdir data
if not exist vector_store mkdir vector_store
if not exist cache mkdir cache
echo ✅ Directory create

echo.
echo ╔═══════════════════════════════════════════════════════════════╗
echo ║                                                               ║
echo ║   ✅ Installazione completata!                                ║
echo ║                                                               ║
echo ╚═══════════════════════════════════════════════════════════════╝
echo.
echo Comandi disponibili:
echo.
echo   1. Indicizza il PDF:
echo      python main.py index ^<percorso_pdf^>
echo.
echo   2. Fai una domanda:
echo      python main.py query "Cos'è TurboQuant?"
echo.
echo   3. Chat interattiva:
echo      python main.py chat
echo.
echo   4. Info sistema:
echo      python main.py info
echo.

REM Disattiva ambiente
call venv\Scripts\deactivate
