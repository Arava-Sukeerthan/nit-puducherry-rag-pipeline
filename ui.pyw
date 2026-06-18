import sys
import os
import time
import streamlit as st

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# =========================
# IMPORTS
# =========================
from retrieval.hybrid_retriever import load_chunks, load_faiss_mrl, load_models_mrl, initialize_bm25
from retrieval.agentic_retriever import run_agentic_retrieval
from generator.generator_model import load_llm, stream_response
from image_retrieval.image_retriever import retrieve_medical_images
from evaluation.hallucination_detector import detect_hallucination
from memory.memory_store import add_memory
from memory.session_memory import add_turn

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="LAQA-MED",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* ── Google Font import ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Global reset ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #070C18;
    color: #E2E8F0;
}

/* ── App container ── */
.block-container {
    padding: 2rem 2.5rem 4rem 2.5rem;
    max-width: 900px;
    margin: 0 auto;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #0A0F1E;
    border-right: 1px solid #1E2D45;
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

/* ── Sidebar logo ── */
.sidebar-logo {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 1.5rem;
}
.sidebar-logo-icon {
    width: 34px;
    height: 34px;
    background: linear-gradient(135deg, #0EA5E9, #6366F1);
    border-radius: 8px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    font-weight: 700;
    color: white;
    letter-spacing: -1px;
    flex-shrink: 0;
}
.sidebar-logo-text {
    font-size: 1.1rem;
    font-weight: 700;
    color: #F1F5F9;
    letter-spacing: 0.04em;
}
.sidebar-logo-sub {
    font-size: 0.65rem;
    color: #64748B;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: -2px;
}

/* ── Sidebar section labels ── */
.sidebar-section-label {
    font-size: 0.62rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #475569;
    margin: 1.2rem 0 0.5rem 0;
    padding-left: 4px;
}

/* ── Sidebar pill tags ── */
.pill-tag {
    display: inline-block;
    background: #0F1E35;
    border: 1px solid #1E3A5F;
    color: #7DD3FC;
    font-size: 0.72rem;
    padding: 3px 10px;
    border-radius: 20px;
    margin: 3px 3px 3px 0;
    font-family: 'Inter', sans-serif;
}

/* ── Main header ── */
.main-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 0.25rem;
}
.main-logo-icon {
    width: 42px;
    height: 42px;
    background: linear-gradient(135deg, #0EA5E9 0%, #6366F1 100%);
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    font-weight: 800;
    color: white;
    letter-spacing: -1px;
    flex-shrink: 0;
    box-shadow: 0 0 20px rgba(14, 165, 233, 0.25);
}
.main-title {
    font-size: 1.6rem;
    font-weight: 700;
    color: #F1F5F9;
    letter-spacing: 0.02em;
}
.main-subtitle {
    font-size: 0.8rem;
    color: #64748B;
    margin-top: 2px;
    letter-spacing: 0.02em;
}

/* ── Divider ── */
.section-divider {
    height: 1px;
    background: linear-gradient(90deg, #1E3A5F 0%, #0EA5E920 100%);
    margin: 1.5rem 0;
    border: none;
}

/* ── Query input override ── */
div[data-testid="stTextInput"] input {
    background-color: #0F1829 !important;
    border: 1.5px solid #1E3A5F !important;
    border-radius: 12px !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    padding: 0.75rem 1rem !important;
    caret-color: #0EA5E9;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stTextInput"] input:focus {
    border-color: #0EA5E9 !important;
    box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.15) !important;
    outline: none !important;
}
div[data-testid="stTextInput"] label {
    color: #94A3B8 !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
}

/* ── Section headers ── */
.section-header {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 1.8rem 0 0.8rem 0;
}
.section-header-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #0EA5E9;
    flex-shrink: 0;
    box-shadow: 0 0 8px rgba(14, 165, 233, 0.6);
}
.section-header-text {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94A3B8;
}

/* ── Response card ── */
.response-card {
    background: #0A1628;
    border: 1px solid #1E3A5F;
    border-radius: 14px;
    padding: 1.5rem;
    line-height: 1.75;
    font-size: 0.95rem;
    color: #CBD5E1;
    margin-bottom: 0.5rem;
}

/* ── Source pills ── */
.source-row {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin: 0.75rem 0;
}
.source-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    background: #0F1829;
    border: 1px solid #1E3A5F;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 0.72rem;
    color: #7DD3FC;
    font-family: 'JetBrains Mono', monospace;
    transition: border-color 0.15s ease;
}
.source-pill:hover {
    border-color: #0EA5E9;
}
.source-pill-icon {
    color: #0EA5E9;
    font-size: 0.68rem;
}

/* ── Validation bar ── */
.validation-container {
    background: #0A1628;
    border: 1px solid #1E3A5F;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin: 0.75rem 0;
}
.validation-title {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #64748B;
    margin-bottom: 0.8rem;
}
.grounding-bar-track {
    height: 6px;
    background: #1E2D45;
    border-radius: 10px;
    overflow: hidden;
    margin: 6px 0 4px 0;
}
.grounding-bar-fill-high {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #10B981, #34D399);
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.4);
    transition: width 0.8s ease;
}
.grounding-bar-fill-medium {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #F59E0B, #FCD34D);
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.4);
}
.grounding-bar-fill-low {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #EF4444, #F87171);
    box-shadow: 0 0 8px rgba(239, 68, 68, 0.4);
}
.validation-metrics {
    display: flex;
    gap: 1.5rem;
    margin-top: 0.75rem;
}
.val-metric {
    display: flex;
    flex-direction: column;
    gap: 2px;
}
.val-metric-label {
    font-size: 0.65rem;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.val-metric-value {
    font-size: 0.92rem;
    font-weight: 600;
    color: #E2E8F0;
    font-family: 'JetBrains Mono', monospace;
}
.val-status-high { color: #10B981 !important; }
.val-status-medium { color: #F59E0B !important; }
.val-status-low { color: #EF4444 !important; }

/* ── Evidence cards ── */
.evidence-card {
    background: #0A1628;
    border: 1px solid #1E3A5F;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.6rem;
    transition: border-color 0.15s ease;
}
.evidence-card:hover {
    border-color: #0EA5E9;
}
.evidence-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.5rem;
}
.evidence-card-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: #7DD3FC;
    font-family: 'JetBrains Mono', monospace;
}
.evidence-card-page {
    font-size: 0.68rem;
    color: #475569;
    background: #0F1829;
    padding: 2px 8px;
    border-radius: 4px;
}
.evidence-card-body {
    font-size: 0.8rem;
    color: #94A3B8;
    line-height: 1.6;
    font-family: 'JetBrains Mono', monospace;
    background: #070C18;
    border-radius: 6px;
    padding: 0.75rem;
    border-left: 2px solid #1E3A5F;
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Analysis tags ── */
.analysis-tag {
    display: inline-block;
    background: #0F1E35;
    border: 1px solid #1E3A5F;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 0.72rem;
    color: #93C5FD;
    margin: 3px 3px 3px 0;
    font-family: 'Inter', sans-serif;
}
.analysis-tag-intent {
    border-color: #2D3A5F;
    color: #C4B5FD;
    background: #1A1535;
}
.analysis-tag-entity {
    border-color: #1E4A3F;
    color: #6EE7B7;
    background: #0A2520;
}

/* ── Expander override ── */
div[data-testid="stExpander"] {
    background: #0A1628 !important;
    border: 1px solid #1E3A5F !important;
    border-radius: 10px !important;
}
div[data-testid="stExpander"] summary {
    color: #94A3B8 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

/* ── Spinner override ── */
div[data-testid="stSpinner"] > div {
    border-top-color: #0EA5E9 !important;
}

/* ── Image container ── */
div[data-testid="stImage"] img {
    border-radius: 10px;
    border: 1px solid #1E3A5F;
}

/* ── Info/warning/error alerts ── */
div[data-testid="stAlert"] {
    border-radius: 10px !important;
    border-left-width: 3px !important;
    font-size: 0.85rem !important;
}

/* ── Footer ── */
.app-footer {
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid #1E2D45;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.footer-left {
    font-size: 0.7rem;
    color: #334155;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.footer-right {
    font-size: 0.7rem;
    color: #334155;
    font-family: 'JetBrains Mono', monospace;
}

/* ── Metric override ── */
div[data-testid="stMetric"] {
    background: #0A1628 !important;
    border: 1px solid #1E3A5F !important;
    border-radius: 10px !important;
    padding: 1rem !important;
}
div[data-testid="stMetric"] label {
    color: #64748B !important;
    font-size: 0.7rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #E2E8F0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.1rem !important;
}

/* ── Streaming cursor animation ── */
@keyframes blink {
    0%, 100% { opacity: 1; }
    50% { opacity: 0; }
}
.streaming-cursor {
    display: inline-block;
    width: 2px;
    height: 1em;
    background: #0EA5E9;
    animation: blink 0.9s infinite;
    vertical-align: text-bottom;
    margin-left: 2px;
    box-shadow: 0 0 6px #0EA5E9;
}

/* ── Processing steps ── */
.processing-step {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0.5rem 0;
    font-size: 0.82rem;
    color: #64748B;
}
.processing-step-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #0EA5E9;
    animation: blink 1.2s infinite;
    flex-shrink: 0;
}
</style>
""", unsafe_allow_html=True)

# =========================
# CACHE SYSTEM
# =========================
@st.cache_resource
def initialize_system():
    print("\nInitializing LAQA-MED...\n")
    chunks = load_chunks()
    index = load_faiss_mrl()
    embedding_model, reranker = load_models_mrl()
    bm25 = initialize_bm25(chunks)
    llm = load_llm()
    print("\nLAQA-MED Ready\n")
    return chunks, index, embedding_model, reranker, bm25, llm

# =========================
# LOAD SYSTEM
# =========================
chunks, index, embedding_model, reranker, bm25, llm = initialize_system()

# =========================
# SIDEBAR
# =========================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-icon">LM</div>
        <div>
            <div class="sidebar-logo-text">LAQA-MED</div>
            <div class="sidebar-logo-sub">Clinical Intelligence</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label">System Architecture</div>', unsafe_allow_html=True)
    components = [
        "Agentic Query Understanding",
        "Hybrid BM25 + FAISS Retrieval",
        "Cross-Encoder Reranking",
        "Contextual Image Grounding",
        "Hallucination Detection",
        "Streaming Clinical Generation"
    ]
    pills_html = '<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;">'
    for c in components:
        pills_html += f'<span class="pill-tag">{c}</span>'
    pills_html += '</div>'
    st.markdown(pills_html, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-section-label" style="margin-top:1.8rem;">About</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.78rem;color:#475569;line-height:1.7;padding-left:4px;">
    LAQA-MED is an agentic multimodal RAG system designed for grounded clinical question answering.
    All responses are validated against retrieved evidence before presentation.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:2rem;padding-top:1rem;border-top:1px solid #1E2D45;">
        <div style="font-size:0.65rem;color:#334155;text-transform:uppercase;letter-spacing:0.08em;">
            Version 1.0 • Research Build
        </div>
    </div>
    """, unsafe_allow_html=True)

# =========================
# MAIN HEADER
# =========================
st.markdown("""
<div class="main-header">
    <div class="main-logo-icon">LM</div>
    <div>
        <div class="main-title">LAQA-MED</div>
        <div class="main-subtitle">Agentic Multimodal Medical Retrieval &amp; Grounded Response System</div>
    </div>
</div>
<hr class="section-divider" />
""", unsafe_allow_html=True)

# =========================
# QUERY INPUT
# =========================
query = st.text_input(
    "Clinical Query",
    placeholder="e.g. What are the diagnostic criteria for septic shock?",
    label_visibility="visible"
)

# =========================
# MAIN PIPELINE
# =========================
# =========================
# MAIN PIPELINE
# =========================
if query:
    # 1. Create an empty placeholder for the status steps
    status_placeholder = st.empty()
    
    # 2. Render the running status steps inside that placeholder
    status_placeholder.markdown("""
    <div style="display:flex;flex-direction:column;gap:4px;padding:0.5rem 0 1rem 0;">
        <div class="processing-step"><div class="processing-step-dot"></div>Running agentic query decomposition…</div>
        <div class="processing-step"><div class="processing-step-dot"></div>Executing hybrid BM25 + FAISS retrieval…</div>
        <div class="processing-step"><div class="processing-step-dot"></div>Reranking with cross-encoder…</div>
    </div>
    """, unsafe_allow_html=True)

    # =========================
    # AGENTIC RETRIEVAL WITH TIMER
    # =========================
    start_retrieval = time.time()

    agentic_output = run_agentic_retrieval(
        query, embedding_model, reranker, index, bm25, chunks
    )

    print("Retrieval:", round(time.time() - start_retrieval, 2))

    retrieved_chunks = agentic_output["retrieved_chunks"]
    context = agentic_output["context"]
    analysis = agentic_output["analysis"]
    
    # 3. Clear out the status steps completely now that retrieval is finished!
    status_placeholder.empty()



    # =========================
    # MEDICAL RESPONSE
    # =========================
    st.markdown("""
    <div class="section-header">
        <div class="section-header-dot"></div>
        <div class="section-header-text">Clinical Response</div>
    </div>
    """, unsafe_allow_html=True)

    response_container = st.empty()
    full_response = ""

    start_generation = time.time()

    response_stream = stream_response(llm, query, context)
    for chunk in response_stream:
        full_response += chunk
        response_container.markdown(
            f'<div class="response-card">{full_response}<span class="streaming-cursor"></span></div>',
            unsafe_allow_html=True
        )

    response_container.markdown(
        f'<div class="response-card">{full_response}</div>',
        unsafe_allow_html=True
    )
    response = full_response

    print("Generation:", round(time.time() - start_generation, 2))

    # =========================
    # ADD SESSION TURN
    # =========================
    add_turn(query, response)

    # =========================
    # MEMORY STORAGE
    # =========================
    question_types = analysis.get("question_types", [])
    if isinstance(question_types, list):
        question_type = question_types[0] if len(question_types) > 0 else "GENERAL"
    else:
        question_type = question_types

    memory_query = agentic_output.get(
        "rewritten_query",
        query
    )

    add_memory(
        query=memory_query,
        answer=response,
        entities=analysis.get("medical_entities", []),
        question_type=question_type
    )

    # =========================
    # EVIDENCE SOURCES (pills)
    # =========================
    st.markdown("""
    <div class="section-header" style="margin-top:1.2rem;">
        <div class="section-header-dot" style="background:#6366F1;box-shadow:0 0 8px rgba(99,102,241,0.6);"></div>
        <div class="section-header-text">Evidence Sources</div>
    </div>
    """, unsafe_allow_html=True)

    source_pills = ""
    seen = set()
    for chunk in retrieved_chunks[:5]:
        meta = chunk.metadata
        src = meta.get("source_file", "Unknown")
        pg = meta.get("page", "N/A")
        key = f"{src}:{pg}"
        if key not in seen:
            seen.add(key)
            short = os.path.basename(src) if src != "Unknown" else "Unknown"
            source_pills += f'<span class="source-pill"><span class="source-pill-icon">◈</span>{short} · p.{pg}</span>'

    st.markdown(f'<div class="source-row">{source_pills}</div>', unsafe_allow_html=True)

    # =========================
    # RESPONSE VALIDATION
    # =========================
    hallucination_result = detect_hallucination(response, context)
    similarity_score = hallucination_result["similarity_score"]
    confidence = hallucination_result["confidence"]
    status = hallucination_result["status"]

    st.markdown("""
    <div class="section-header" style="margin-top:1.2rem;">
        <div class="section-header-dot" style="background:#10B981;box-shadow:0 0 8px rgba(16,185,129,0.6);"></div>
        <div class="section-header-text">Grounding Validation</div>
    </div>
    """, unsafe_allow_html=True)

    fill_pct = int(similarity_score * 100)
    if confidence == "HIGH":
        bar_class = "grounding-bar-fill-high"
        status_class = "val-status-high"
    elif confidence == "MEDIUM":
        bar_class = "grounding-bar-fill-medium"
        status_class = "val-status-medium"
    else:
        bar_class = "grounding-bar-fill-low"
        status_class = "val-status-low"

    st.markdown(f"""
    <div class="validation-container">
        <div class="validation-title">Evidence Grounding Score</div>
        <div class="grounding-bar-track">
            <div class="{bar_class}" style="width:{fill_pct}%;"></div>
        </div>
        <div style="font-size:0.7rem;color:#475569;margin-bottom:0.6rem;">{fill_pct}% grounded in retrieved clinical evidence</div>
        <div class="validation-metrics">
            <div class="val-metric">
                <div class="val-metric-label">Grounding Score</div>
                <div class="val-metric-value">{similarity_score:.3f}</div>
            </div>
            <div class="val-metric">
                <div class="val-metric-label">Confidence</div>
                <div class="val-metric-value {status_class}">{confidence}</div>
            </div>
            <div class="val-metric">
                <div class="val-metric-label">Status</div>
                <div class="val-metric-value {status_class}">{status}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if confidence == "HIGH":
        st.success("Response is strongly grounded in retrieved clinical evidence.")
    elif confidence == "MEDIUM":
        st.warning("Response is partially grounded in retrieved evidence. Review sources before clinical use.")
    else:
        st.error("Potential unsupported medical content detected. Verify with primary literature.")

    # =========================
    # AGENTIC ANALYSIS
    # =========================
    with st.expander("Agentic Retrieval Analysis"):

        q_types_analysis = analysis.get("question_types", [])
        if isinstance(q_types_analysis, str):
            q_types_analysis = [q_types_analysis]

        st.markdown('<div style="font-size:0.72rem;font-weight:600;color:#64748B;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:6px;">Question Types</div>', unsafe_allow_html=True)
        tags = "".join([f'<span class="analysis-tag">{q}</span>' for q in q_types_analysis])
        st.markdown(f'<div>{tags}</div>', unsafe_allow_html=True)

        st.markdown('<div style="font-size:0.72rem;font-weight:600;color:#64748B;letter-spacing:0.1em;text-transform:uppercase;margin:12px 0 6px 0;">Clinical Intents</div>', unsafe_allow_html=True)
        intent_tags = "".join([f'<span class="analysis-tag analysis-tag-intent">{i}</span>' for i in analysis.get("clinical_intents", [])])
        st.markdown(f'<div>{intent_tags}</div>', unsafe_allow_html=True)

        st.markdown('<div style="font-size:0.72rem;font-weight:600;color:#64748B;letter-spacing:0.1em;text-transform:uppercase;margin:12px 0 6px 0;">Medical Entities</div>', unsafe_allow_html=True)
        entity_tags = ""
        for entity in analysis.get("medical_entities", []):
            if isinstance(entity, dict):
                label = entity.get("text", "Unknown")
                etype = entity.get("entity_type", "")
                entity_tags += f'<span class="analysis-tag analysis-tag-entity">{label}{(" · " + etype) if etype else ""}</span>'
            else:
                entity_tags += f'<span class="analysis-tag analysis-tag-entity">{str(entity)}</span>'
        st.markdown(f'<div>{entity_tags}</div>', unsafe_allow_html=True)

        st.markdown('<div style="font-size:0.72rem;font-weight:600;color:#64748B;letter-spacing:0.1em;text-transform:uppercase;margin:12px 0 6px 0;">Generated Subqueries</div>', unsafe_allow_html=True)
        for sq in analysis.get("generated_subqueries", []):
            st.markdown(f'<div style="font-size:0.8rem;color:#7DD3FC;padding:3px 0;font-family:JetBrains Mono,monospace;">→ {sq}</div>', unsafe_allow_html=True)

        st.markdown('<div style="font-size:0.72rem;font-weight:600;color:#64748B;letter-spacing:0.1em;text-transform:uppercase;margin:12px 0 6px 0;">Retrieval Strategy</div>', unsafe_allow_html=True)
        st.json(analysis.get("retrieval_plan", {}))

    # =========================
    # IMAGE RETRIEVAL
    # =========================
    st.markdown("""
    <div class="section-header" style="margin-top:1.5rem;">
        <div class="section-header-dot" style="background:#A78BFA;box-shadow:0 0 8px rgba(167,139,250,0.6);"></div>
        <div class="section-header-text">Relevant Medical Images</div>
    </div>
    """, unsafe_allow_html=True)

    try:
        image_results = retrieve_medical_images(query, retrieved_chunks=retrieved_chunks)

        if len(image_results) > 0:
            cols = st.columns(len(image_results))
            for col, (image_path, score) in zip(cols, image_results):
                with col:
                    if os.path.exists(image_path):
                        st.image(image_path, width=260)
                    else:
                        st.warning(f"Image not found: {image_path}")
                    st.markdown(
                        f'<div style="font-size:0.7rem;color:#64748B;text-align:center;font-family:JetBrains Mono,monospace;margin-top:4px;">Relevance: {score:.2f}</div>',
                        unsafe_allow_html=True
                    )
        else:
            st.info("No clinically relevant medical images retrieved for this query.")
    except Exception as e:
        st.warning(f"Image retrieval error: {e}")

    # =========================
    # RETRIEVED EVIDENCE
    # =========================
    st.markdown("""
    <div class="section-header" style="margin-top:1.5rem;">
        <div class="section-header-dot" style="background:#F59E0B;box-shadow:0 0 8px rgba(245,158,11,0.6);"></div>
        <div class="section-header-text">Retrieved Clinical Evidence</div>
    </div>
    """, unsafe_allow_html=True)

    for i, chunk in enumerate(retrieved_chunks[:5]):
        metadata = chunk.metadata
        source_file = metadata.get("source_file", "Unknown")
        page = metadata.get("page", "N/A")
        short_src = os.path.basename(source_file) if source_file != "Unknown" else "Unknown"

        st.markdown(f"""
        <div class="evidence-card">
            <div class="evidence-card-header">
                <div class="evidence-card-title">◈ {short_src}</div>
                <div class="evidence-card-page">Page {page}</div>
            </div>
            <div class="evidence-card-body">{chunk.page_content[:1000]}</div>
        </div>
        """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("""
<div class="app-footer">
    <div class="footer-left">LAQA-MED · Agentic Multimodal Clinical Intelligence</div>
    <div class="footer-right">Research Build · v1.0</div>
</div>
""", unsafe_allow_html=True)