"""
TurboQuant RAG - GUI Moderna e Professionale
Interfaccia web elegante per interrogare il paper.
"""

import streamlit as st
from pathlib import Path
import time

# =============================================================================
# CONFIGURAZIONE PAGINA
# =============================================================================
st.set_page_config(
    page_title="TurboQuant RAG",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CSS PERSONALIZZATO - STILE MODERNO
# =============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* {
    font-family: 'Inter', sans-serif !important;
}

/* Header Principale */
.main-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 3rem;
    font-weight: 700;
    text-align: center;
    margin-bottom: 0.5rem;
    letter-spacing: -0.02em;
}

.sub-header {
    font-size: 1.2rem;
    color: #64748b;
    text-align: center;
    margin-bottom: 2rem;
    font-weight: 400;
}

/* Card Statistiche */
.stat-container {
    display: flex;
    gap: 1rem;
    margin-bottom: 2rem;
}

.stat-card {
    background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
    border: 1px solid #e2e8f0;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    transition: transform 0.2s, box-shadow 0.2s;
    flex: 1;
}

.stat-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
}

.stat-icon {
    font-size: 2rem;
    margin-bottom: 0.5rem;
}

.stat-number {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.stat-label {
    font-size: 0.875rem;
    color: #64748b;
    font-weight: 500;
}

/* Area Chat */
.chat-container {
    background: #f8fafc;
    border-radius: 20px;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

/* Messaggi Utente */
.user-message {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 1rem 1.25rem;
    border-radius: 18px 18px 4px 18px;
    margin: 1rem 0;
    margin-left: 2rem;
    box-shadow: 0 4px 6px -1px rgba(102, 126, 234, 0.3);
    animation: slideInRight 0.3s ease-out;
}

.user-message b {
    color: rgba(255, 255, 255, 0.9);
    font-size: 0.875rem;
    display: block;
    margin-bottom: 0.25rem;
}

/* Messaggi Assistente */
.assistant-message {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 1.25rem;
    border-radius: 18px 18px 18px 4px;
    margin: 1rem 0;
    margin-right: 2rem;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    animation: slideInLeft 0.3s ease-out;
}

.assistant-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.75rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid #f1f5f9;
}

.assistant-icon {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    width: 28px;
    height: 28px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.875rem;
}

.assistant-name {
    font-weight: 600;
    color: #1e293b;
}

.assistant-content {
    color: #334155;
    line-height: 1.7;
    font-size: 0.95rem;
}

/* Fonti */
.source-container {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem;
    margin-top: 1rem;
}

.source-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    color: #64748b;
    font-size: 0.875rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
}

.source-item {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.75rem;
    margin: 0.5rem 0;
    font-size: 0.85rem;
    transition: all 0.2s;
}

.source-item:hover {
    border-color: #667eea;
    box-shadow: 0 2px 4px rgba(102, 126, 234, 0.1);
}

.source-meta {
    display: flex;
    gap: 1rem;
    margin-bottom: 0.5rem;
    flex-wrap: wrap;
}

.source-badge {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 0.125rem 0.5rem;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
}

.source-page {
    color: #64748b;
    font-weight: 500;
}

.source-score {
    color: #10b981;
    font-weight: 600;
}

.source-text {
    color: #475569;
    line-height: 1.5;
}

/* Input Area */
.input-container {
    background: white;
    border: 2px solid #e2e8f0;
    border-radius: 16px;
    padding: 1rem;
    margin-top: 1rem;
    transition: border-color 0.2s;
}

.input-container:focus-within {
    border-color: #667eea;
    box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
}

/* Bottoni */
.stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 600 !important;
    transition: all 0.2s !important;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4) !important;
}

.stButton > button:active {
    transform: translateY(0);
}

/* Sidebar */
.css-1d391kg {
    background: #f8fafc !important;
}

.sidebar-header {
    font-size: 1.25rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 2px solid #e2e8f0;
}

/* Status Badge */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 1rem;
    border-radius: 20px;
    font-size: 0.875rem;
    font-weight: 600;
}

.status-success {
    background: #dcfce7;
    color: #166534;
}

.status-error {
    background: #fee2e2;
    color: #991b1b;
}

/* Animazioni */
@keyframes slideInRight {
    from {
        opacity: 0;
        transform: translateX(20px);
    }
    to {
        opacity: 1;
        transform: translateX(0);
    }
}

@keyframes slideInLeft {
    from {
        opacity: 0;
        transform: translateX(-20px);
    }
    to {
        opacity: 1;
        transform: translateX(0);
    }
}

/* Welcome Card */
.welcome-card {
    background: linear-gradient(145deg, #ffffff 0%, #f8fafc 100%);
    border: 2px dashed #e2e8f0;
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    margin: 2rem 0;
}

.welcome-icon {
    font-size: 3rem;
    margin-bottom: 1rem;
}

.welcome-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #1e293b;
    margin-bottom: 0.5rem;
}

.welcome-text {
    color: #64748b;
    margin-bottom: 1.5rem;
}

.example-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
}

.example-chip {
    background: #f1f5f9;
    color: #64748b;
    padding: 0.5rem 1rem;
    border-radius: 20px;
    font-size: 0.875rem;
    cursor: pointer;
    transition: all 0.2s;
    border: 1px solid transparent;
}

.example-chip:hover {
    background: #e0e7ff;
    color: #667eea;
    border-color: #667eea;
}

/* Info Footer */
.info-footer {
    background: #f8fafc;
    border-radius: 12px;
    padding: 1rem;
    margin-top: 1rem;
    font-size: 0.875rem;
    color: #64748b;
    text-align: center;
}

/* Divider personalizzato */
.custom-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #e2e8f0, transparent);
    margin: 2rem 0;
}

</style>
""", unsafe_allow_html=True)

# =============================================================================
# INIZIALIZZAZIONE SESSION STATE
# =============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_question" not in st.session_state:
    st.session_state.current_question = ""

# =============================================================================
# FUNZIONI CARICAMENTO
# =============================================================================
@st.cache_resource(show_spinner=False)
def load_rag_system(llm_model: str):
    """Carica il sistema RAG."""
    from rag_engine_optimized import OllamaRAGFast
    
    with st.spinner("🚀 Inizializzazione sistema..."):
        rag = OllamaRAGFast(
            embedding_backend="ollama",
            embedding_model="nomic-embed-text",
            llm_model=llm_model,
            vector_store_dir="./vector_store",
            index_type="hnsw"
        )
        
        store_path = Path("./vector_store")
        if store_path.exists() and (store_path / "index.faiss").exists():
            rag.load_index()
            return rag, True
        return rag, False

def get_stats():
    """Ottiene statistiche dal documento."""
    try:
        import json
        with open("data/chunks.json", "r", encoding="utf-8") as f:
            chunks = json.load(f)
        return {
            "chunks": len(chunks),
            "pages": max(c.get("page_number", 0) for c in chunks),
            "sections": len(set(c.get("section", "Unknown") for c in chunks))
        }
    except:
        return {"chunks": 0, "pages": 0, "sections": 0}

# =============================================================================
# COMPONENTI UI
# =============================================================================
def render_header():
    """Render header principale."""
    st.markdown('<div class="main-header">🔬 TurboQuant RAG</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Interroga il paper accademico con Intelligenza Artificiale</div>', unsafe_allow_html=True)

def render_stats():
    """Render card statistiche."""
    stats = get_stats()
    
    cols = st.columns(3)
    with cols[0]:
        st.markdown(f'''
        <div class="stat-card">
            <div class="stat-icon">📄</div>
            <div class="stat-number">{stats["chunks"]}</div>
            <div class="stat-label">Chunk Indicizzati</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with cols[1]:
        st.markdown(f'''
        <div class="stat-card">
            <div class="stat-icon">📖</div>
            <div class="stat-number">{stats["pages"]}</div>
            <div class="stat-label">Pagine Analizzate</div>
        </div>
        ''', unsafe_allow_html=True)
    
    with cols[2]:
        st.markdown(f'''
        <div class="stat-card">
            <div class="stat-icon">🏷️</div>
            <div class="stat-number">{stats["sections"]}</div>
            <div class="stat-label">Sezioni Identificate</div>
        </div>
        ''', unsafe_allow_html=True)

def render_sidebar():
    """Render sidebar con impostazioni."""
    with st.sidebar:
        st.markdown('<div class="sidebar-header">⚙️ Configurazione</div>', unsafe_allow_html=True)
        
        # Modello
        llm_model = st.selectbox(
            "🤖 Modello LLM",
            options=["llama3.2", "tinyllama", "qwen3.5:2b"],
            index=0,
            help="Modello per generare le risposte"
        )
        
        # Temperatura
        temperature = st.slider(
            "🌡️ Temperatura",
            0.0, 1.0, 0.4, 0.1,
            help="0 = preciso, 1 = creativo"
        )
        
        # Fonti
        top_k = st.slider(
            "📚 Numero Fonti",
            1, 10, 5,
            help="Chunk recuperati dal documento"
        )
        
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        
        # Upload sorgenti
        st.markdown('<div class="sidebar-header">📁 Sorgenti</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Carica documento",
            type=["pdf", "txt", "md", "html", "htm"],
            label_visibility="collapsed"
        )
        web_url = st.text_input(
            "URL web",
            placeholder="https://...",
            label_visibility="collapsed"
        )
        use_sentence_splitter = st.toggle(
            "🧩 Chunking avanzato",
            value=False,
            help="Usa SentenceSplitter per chunk di qualità superiore"
        )
        use_wikipedia = st.toggle(
            "🌍 Wikipedia enrichment",
            value=False,
            help="Arricchisce le risposte con Wikipedia quando serve"
        )
        index_btn = st.button("🚀 Indicizza", use_container_width=True)
        
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        
        # Stato sistema
        st.markdown('<div class="sidebar-header">📊 Stato Sistema</div>', unsafe_allow_html=True)
        
        store_path = Path("./vector_store")
        if store_path.exists() and (store_path / "index.faiss").exists():
            st.markdown('<span class="status-badge status-success">● Online</span>', unsafe_allow_html=True)
            st.success("Indice caricato correttamente")
        else:
            st.markdown('<span class="status-badge status-error">● Offline</span>', unsafe_allow_html=True)
            st.error("Indice non trovato")
            st.info("Esegui: python fix_index.py")
        
        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
        
        # Info
        st.markdown('<div class="sidebar-header">ℹ️ Guida</div>', unsafe_allow_html=True)
        st.markdown("""
        **Come usare:**
        1. Scrivi una domanda
        2. Clicca Invia
        3. Visualizza la risposta
        4. Espandi le fonti per i dettagli
        
        **🧠 Memoria Conversazionale:**
        Il sistema ricorda la conversazione! Puoi fare domande di seguito come "Spiegami meglio" o "Quali sono i vantaggi di questo?" e l'AI capirà il contesto.
        
        **Suggerimenti:**
        - Sii specifico nella domanda
        - Usa termini tecnici del paper
        - Chiedi spiegazioni su formule
        """)
        
        return llm_model, temperature, top_k, use_sentence_splitter, use_wikipedia, uploaded_file, web_url, index_btn

def render_chat_message(role: str, content: str, sources=None, meta=None):
    """Render un messaggio della chat."""
    if role == "user":
        st.markdown(f'''
        <div class="user-message">
            <b>👤 Tu</b>
            <div>{content}</div>
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'''
        <div class="assistant-message">
            <div class="assistant-header">
                <div class="assistant-icon">🤖</div>
                <span class="assistant-name">Assistente AI</span>
                {f'<span style="color: #94a3b8; font-size: 0.8rem;">⏱️ {meta.get("time", 0):.2f}s</span>' if meta else ''}
            </div>
            <div class="assistant-content">{content}</div>
        </div>
        ''', unsafe_allow_html=True)
        
        # Fonti
        if sources:
            with st.expander("📚 Visualizza fonti utilizzate"):
                st.markdown('<div class="source-container">', unsafe_allow_html=True)
                for i, src in enumerate(sources, 1):
                    st.markdown(f'''
                    <div class="source-item">
                        <div class="source-meta">
                            <span class="source-badge">#{i}</span>
                            <span class="source-page">📄 Pagina {src.metadata.get("page", "?")}</span>
                            <span class="source-page">🏷️ {src.metadata.get("section", "N/A")}</span>
                            <span class="source-score">⭐ Score: {src.score:.3f}</span>
                        </div>
                        <div class="source-text">{src.content[:400]}...</div>
                    </div>
                    ''', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

def render_welcome():
    """Render schermata di benvenuto."""
    st.markdown('''
    <div class="welcome-card">
        <div class="welcome-icon">👋</div>
        <div class="welcome-title">Benvenuto in TurboQuant RAG</div>
        <div class="welcome-text">
            Sistema di Question Answering basato su RAG (Retrieval-Augmented Generation)<br>
            per interrogare il paper "TurboQuant: Online Vector Quantization"
        </div>
        <div style="font-weight: 600; color: #475569; margin-bottom: 0.75rem;">Prova con queste domande:</div>
    </div>
    ''', unsafe_allow_html=True)
    
    # Chips esempio cliccabili
    examples = [
        "Cos'è TurboQuant?",
        "Spiega la funzione distorsione-rate",
        "Quali vantaggi offre?",
        "Confronta con Product Quantization",
        "Spiega l'algoritmo passo passo"
    ]
    
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        with cols[i]:
            if st.button(example, key=f"ex_{i}", use_container_width=True):
                st.session_state.current_question = example
                st.rerun()

def render_input_area():
    """Render area input."""
    st.markdown('<div class="chat-container">', unsafe_allow_html=True)
    
    col1, col2 = st.columns([6, 1])
    
    with col1:
        question = st.text_input(
            "Domanda",
            placeholder="Fai una domanda sul paper...",
            value=st.session_state.current_question,
            key="question_input",
            label_visibility="collapsed"
        )
    
    with col2:
        send = st.button("🚀 Invia", use_container_width=True)
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    return question, send

def process_question(rag, question: str, temperature: float, top_k: int, conversation_history: list = None, use_wikipedia: bool = False):
    """Processa domanda e mostra risultato con memoria conversazionale."""
    with st.spinner("🔍 Analisi documento in corso..."):
        try:
            start_time = time.time()
            response = rag.query(
                question,
                k=top_k,
                temperature=temperature,
                show_sources=False,
                conversation_history=conversation_history,
                use_wikipedia=use_wikipedia
            )
            elapsed = time.time() - start_time
            
            return {
                "answer": response.answer,
                "sources": response.sources,
                "time": elapsed,
                "model": response.model
            }
        except Exception as e:
            st.error(f"❌ Errore: {str(e)}")
            return None

# =============================================================================
# MAIN
# =============================================================================
def main():
    # Header
    render_header()
    
    # Sidebar
    llm_model, temperature, top_k, use_sentence_splitter, use_wikipedia, uploaded_file, web_url, index_btn = render_sidebar()
    
    # Carica RAG
    rag, index_loaded = load_rag_system(llm_model)
    
    # Gestione indicizzazione da GUI
    if index_btn:
        if uploaded_file is not None:
            save_path = Path("./data") / uploaded_file.name
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            with st.spinner("📚 Indicizzazione in corso..."):
                rag.index_document(str(save_path), use_sentence_splitter=use_sentence_splitter, source_type="auto")
            st.success(f"✅ {uploaded_file.name} indicizzato!")
            st.rerun()
        elif web_url:
            with st.spinner("🌐 Indicizzazione URL in corso..."):
                rag.index_document(web_url, use_sentence_splitter=use_sentence_splitter, source_type="web")
            st.success("✅ URL indicizzato!")
            st.rerun()
        else:
            st.warning("⚠️ Carica un file o inserisci un URL prima di indicizzare.")
    
    if not index_loaded:
        st.error("⚠️ **Indice non trovato!** Carica un documento dalla sidebar o esegui `python fix_index.py` nel terminale.")
        return
    
    # Statistiche
    render_stats()
    
    st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
    
    # Chat
    st.subheader("💬 Conversazione")
    
    # Mostra storico
    if st.session_state.messages:
        # Badge memoria attiva
        if len(st.session_state.messages) > 0:
            st.markdown(f'''
            <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 1rem; 
                        background: #e0e7ff; padding: 0.5rem 1rem; border-radius: 20px; 
                        width: fit-content; font-size: 0.85rem; color: #4338ca;">
                <span>🧠</span>
                <span>Memoria conversazionale attiva ({len([m for m in st.session_state.messages if m["role"] == "user"])} domande)</span>
            </div>
            ''', unsafe_allow_html=True)
        
        for msg in st.session_state.messages:
            render_chat_message(
                msg["role"],
                msg["content"],
                msg.get("sources"),
                msg.get("meta")
            )
    else:
        render_welcome()
    
    # Input
    question, send = render_input_area()
    
    # Pulisci chat
    if st.button("🗑️ Puliscia conversazione", type="secondary"):
        st.session_state.messages = []
        st.session_state.current_question = ""
        st.rerun()
    
    # Gestione invio
    if send and question.strip():
        # Aggiungi domanda
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })
        
        # Pulisci input
        st.session_state.current_question = ""
        
        # Processa con memoria conversazionale
        result = process_question(rag, question, temperature, top_k, st.session_state.messages, use_wikipedia=use_wikipedia)
        
        if result:
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "meta": {"time": result["time"], "model": result["model"]}
            })
        
        st.rerun()

if __name__ == "__main__":
    main()
