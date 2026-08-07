🧬 LAQA-RAG
Language-Aware Query Analyzer for Hybrid Retrieval-Augmented Generation in Oncology Clinical Decision Support
A fully on-premise, agentic, hybrid dense-sparse RAG pipeline for grounded oncology question answering — zero external API calls.

          


📖 Overview
Deploying LLMs directly on live oncology clinical queries is unsafe: model weights go stale against evolving guidelines (NCCN/ESMO), generation is prone to fluent but unsupported ("hallucinated") clinical claims, and cloud-hosted LLM APIs require transmitting sensitive patient query content off-premise — a non-starter under most healthcare data-governance regimes.

Naïve, single-stage RAG doesn't fully solve this either. A single embedding-based retrieval pass regularly fails to disambiguate between lexically similar but clinically distinct entities (e.g. melanoma vs. carcinoma staging criteria), and prompting an LLM without explicit clinical-intent conditioning produces verbose, unfocused answers instead of a structured clinical response.

LAQA-RAG addresses this with an agentic query-understanding layer (LAQA) sitting in front of a hybrid dense + sparse retrieval engine:

Before retrieval ever runs, a locally hosted LLaMA3-8B agent rewrites the query for coreference, classifies its clinical intent, extracts medical entities, and decomposes it into three retrieval-focused sub-queries — each routed independently through retrieval.
Retrieval itself fuses FAISS dense vector search (BGE-large / Matryoshka embeddings) with BM25 sparse lexical search via Reciprocal Rank Fusion, so exact terminology (drug names, screening acronyms like "ABCD") isn't lost to semantic-only recall.
A cross-encoder reranker with domain-aware metadata boosting re-scores the fused candidate pool, followed by deduplication, evidence fusion, and context compression to fit the generator's context budget.
A FAISS-backed episodic memory and rolling LLM-generated conversation summary keep multi-turn clinical dialogue coherent.
Every model in the stack — embedding, reranking, query-understanding, generation, and LLM-judge evaluation — runs locally via Ollama / Sentence-Transformers / Transformers, with zero external network calls.

What makes this implementation distinct is that it isn't just "RAG + a chatbot": it's a five-layer pipeline (Data → Embedding/Indexing → Agentic Query Understanding → Hybrid Retrieval → Generation) with every stage formally scored, ablated, and benchmarked — including a 4-way ablation study and a 5-model generator comparison — on a 200-question oncology QA benchmark.


✨ Features
✅ 100% Local LLM Inference — served via Ollama, no external API calls anywhere in the pipeline
✅ Agentic Query Understanding (LAQA) — coreference-aware rewriting, intent classification, entity extraction, sub-query decomposition
✅ Hybrid Retrieval — dense FAISS vector search fused with sparse BM25 via Reciprocal Rank Fusion
✅ FAISS Vector Search — exhaustive IndexFlatL2 nearest-neighbor search over BGE-large / MRL embeddings
✅ BM25 Lexical Retrieval — Okapi BM25 sparse search for exact terminology matching
✅ Clinical Entity Extraction — scientific NER (en_core_sci_sm) with rule-based clinical re-typing
✅ Cross-Encoder Reranking — BGE-Reranker-Large with question-type and entity-overlap boosting
✅ Evidence Fusion & Context Compression — content-prefix deduplication + character-budgeted context assembly
✅ Conversational Memory System — persistent FAISS IndexFlatIP episodic memory with importance-weighted retrieval
✅ Session Summarization — rolling ≤150-word LLM-generated dialogue summary
✅ Multi-Query Sub-Query Expansion — domain-prefixed expansion + 3-way LAQA sub-query decomposition
✅ Streamlit Web Interface — interactive chat UI (ui.py)
✅ CLI Orchestration — scriptable pipeline entry point (app.py)
✅ Comprehensive Evaluation Pipeline — retrieval, generation, semantic, and LLM-judged (SCOPE) metrics
✅ Ablation & Benchmark Tooling — 4-configuration ablation study + 5-model generator comparison


🏗️ System Architecture
flowchart TD

    U[👤 User Query] --> QR[Query Rewriter<br/>Coreference Resolution]

    QR --> LA[LAQA Agent<br/>LLaMA3-8B]

    LA --> IC[Intent Classification]

    LA --> EE[Medical Entity Extraction]

    LA --> SQ[Sub-Query Generation ×3]

    IC --> HR[Hybrid Retrieval]

    EE --> HR

    SQ --> HR

    HR --> VS[Dense Vector Search<br/>FAISS IndexFlatL2]

    HR --> BM[BM25 Sparse Search]

    VS --> RRF[Reciprocal Rank Fusion]

    BM --> RRF

    RRF --> CE[Cross-Encoder Reranking<br/>BGE-Reranker-Large]

    CE --> EF[Evidence Fusion<br/>Dedup + Truncate]

    EF --> CC[Context Compression<br/>≤8000 chars]

    MEM[(FAISS Memory Store<br/>IndexFlatIP)] --> MR[Memory Retrieval<br/>top-k=2]

    MR --> PB[Prompt Builder]

    CC --> PB

    QR -.session history.-> SUM[History Summarizer]

    SUM --> PB

    PB --> LLM[Local LLM<br/>LLaMA3-8B via Ollama]

    LLM --> FA[✅ Final Structured Answer]

    FA -.store turn.-> MEM

    style U fill:#4A90D9,color:#fff

    style LA fill:#F5A623,color:#fff

    style HR fill:#7ED321,color:#000

    style CE fill:#9013FE,color:#fff

    style LLM fill:#D0021B,color:#fff

    style FA fill:#417505,color:#fff


📂 Repository Structure
laqa-rag/

├── data/

│   ├── <oncology corpus>.pdf        # Oncology clinical reference documents (source knowledge base)

│   └── qa_dataset.json              # 200-question held-out evaluation set (id, q, a, category, difficulty)

│

├── src/

│   ├── agents/                      # LAQA agentic query-understanding layer

│   │   ├── llm_query_understanding.py   # LLaMA3-8B structured-JSON query analysis

│   │   ├── entity_agent.py              # Medical entity extraction sub-agent

│   │   ├── intent_agent.py              # Clinical intent / question-type classification

│   │   └── decomposition_agent.py       # Sub-query decomposition (3 sub-queries)

│   │

│   ├── retrieval/                   # Hybrid dense-sparse retrieval engine

│   │   ├── hybrid_retriever.py          # vector_search, bm25_search, RRF, compress_context

│   │   ├── agentic_retriever.py         # Orchestrates rewrite → LAQA → multi-subquery retrieval → fusion

│   │   ├── reranker.py                  # BGE-Reranker-Large cross-encoder + metadata boosting

│   │   ├── faiss_store.py               # FAISS index construction / persistence

│   │   └── evidence_fusion.py           # Deduplication + evidence-budget truncation

│   │

│   ├── generator/

│   │   └── generator_model.py           # Structured clinical prompt assembly + LLM invocation

│   │

│   ├── memory/                      # Conversational memory subsystem

│   │   ├── memory_store.py              # Persistent FAISS IndexFlatIP episodic memory

│   │   ├── session_memory.py            # In-session dialogue state

│   │   ├── memory_summarizer.py         # Rolling ≤150-word conversation summary

│   │   └── query_rewriter.py            # Regex-triggered coreference resolution

│   │

│   ├── evaluation/                  # Multi-dimensional evaluation suite

│   │   ├── retrieval_metrics.py         # P@5, R@5, MRR, NDCG@5, HitRate@5

│   │   ├── generation_metrics.py        # BLEU, ROUGE, METEOR, BERTScore

│   │   ├── faithfulness_metrics.py      # Embedding-similarity Faithfulness/Ctx-Rel/Ans-Rel

│   │   └── scope_evaluator.py           # LLM-judged SCOPE rubric (mistral:7b)

│   │

│   └── outputs/                     # Generated artifacts

│       ├── chunks.pkl                   # Enriched chunk store

│       ├── embeddings.pkl / embeddings_mrl.pkl

│       ├── medical_faiss.index / medical_faiss_mrl.index

│       └── results/                     # Evaluation run outputs

│

├── app.py                           # CLI orchestration entry point

├── ui.py                            # Streamlit web application

└── chunk_pipeline.py                 # Offline document → chunk ETL


⚙️ Installation
Prerequisites
Requirement
Minimum Spec
Python
3.10+
RAM
16 GB (32 GB recommended)
GPU
NVIDIA GPU, ≥8 GB VRAM (CUDA)
Storage
50 GB free (models + indices + corpus)
OS
Ubuntu 20.04+ / Windows 10+ / macOS 12+

1. Clone the repository
git clone https://github.com/<your-org>/laqa-rag.git

cd laqa-rag
2. Create a virtual environment
python3.10 -m venv venv

source venv/bin/activate      # Windows: venv\Scripts\activate
3. Install dependencies
pip install --upgrade pip

pip install -r requirements.txt
4. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh   # macOS/Linux

# Windows: download the installer from https://ollama.com/download
5. Pull the required local models
ollama pull llama3:8b

ollama pull mistral:7b
6. Download the spaCy scientific NER model
pip install scispacy

pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/latest/en_core_sci_sm-0.5.4.tar.gz
7. Build the corpus index (offline indexing phase)
python chunk_pipeline.py --input_dir data/ --output_dir src/outputs/


🧠 Required Models
Purpose
Model
Size / Dim
Hosted Via
Query Understanding (LAQA Agent)
LLaMA3-8B
8B params
Ollama
Answer Generation
LLaMA3-8B
8B params
Ollama
Embedding (primary)
BAAI/bge-large-en-v1.5
335M params, 1024-d
Sentence-Transformers
Embedding (experimental, MRL)
tomaarsen/mpnet-base-nli-matryoshka
1024-d (truncatable)
Sentence-Transformers
Memory Embedding
all-MiniLM-L6-v2
384-d
Sentence-Transformers
Reranker
BAAI/bge-reranker-large
Cross-Encoder
Sentence-Transformers
Clinical NER
en_core_sci_sm
scispaCy scientific NER
spaCy
LLM-as-Judge (SCOPE)
mistral:7b
7B params
Ollama



📚 Dataset
Knowledge Base — an oncology clinical reference document corpus in PDF format, parsed at page granularity via PyPDFLoader and annotated with a source_file metadata field for downstream citation in the application's "Source Documents" output.

Question Dataset — a held-out evaluation set of 200 oncology questions (data/qa_dataset.json). Each record contains:

Field
Description
id
Unique question identifier
q
Question text
a
Reference answer
category
Diagnosis, Treatment, Screening, Prognosis, Radiology, Prevention, General
difficulty
Multi-level difficulty label


Corpus Format & Chunking

Property
Value
Chunking unit size
350 characters
Chunk overlap
40 characters (≈11.4% overlap ratio)
Splitter
LangChain RecursiveCharacterTextSplitter
Embedding dimensionality
1024 (BGE-large)


Metadata Enrichment — each chunk is annotated at index time with:

type — predicted question-type category
entities — extracted medical entities (first 1000 chars, via scispaCy NER + rule-based retyping: entities containing "cancer" → DISEASE; "mri"/"ct" → RADIOLOGY; "abcd" → SCREENING_RULE; else MEDICAL_CONCEPT)
summary — first 300 characters of the chunk


🔄 Pipeline
The system is split into an offline indexing phase and an online inference phase.
1. Document Loading
document_loader.py dispatches files by extension to format-specific LangChain loaders — PyPDFLoader (PDF), TextLoader (TXT), CSVLoader (CSV), Docx2txtLoader (DOCX), UnstructuredExcelLoader (XLSX), and JSONLoader (JSON arrays) — for format-agnostic ingestion.
2. Cleaning
clean_text strips embedded newlines/tabs and collapses repeated whitespace, normalizing PDF-extraction artifacts before splitting.
3. Chunking
RecursiveCharacterTextSplitter segments cleaned page text into 350-character chunks with a 40-character overlap.
4. Metadata Enrichment
Each chunk is tagged with a predicted question-type, extracted medical entities, and a truncated summary (Eqs. 3–5 in the paper).
5. Embedding
Enriched chunks are encoded with BGE-large-en-v1.5 (primary, 1024-d) or the experimental MRL (Matryoshka Representation Learning) sentence-transformer, L2-normalized.
6. Indexing
Embeddings are written to a FAISS IndexFlatL2 structure (medical_faiss.index / medical_faiss_mrl.index) and persisted to disk alongside the pickled chunk store.
7. Query Analysis (LAQA)
Incoming queries are first passed through query_rewriter.rewrite_query (regex-triggered coreference resolution over session history), then through the LAQA agent (llm_query_understanding.analyze_query), which prompts LLaMA3-8B at temperature 0 for a strict-JSON output containing multi-label question types, clinical intents, medical entities, retrieval intents, exactly three generated sub-queries, and a confidence score. A safe fallback (GENERAL, confidence 0.50) is used on any parse failure.
8. Hybrid Retrieval
Each of the three sub-queries is independently run through:

Dense search: top-20 nearest chunks by FAISS IndexFlatL2 (equivalent to cosine similarity under L2-normalization).
Sparse search: top-20 chunks by BM25 Okapi (κ₁=1.5, b=0.75).
Fusion: Reciprocal Rank Fusion with fusion constant k=60, followed by deduplication.
9. Reranking
The fused, deduplicated pool is reranked with the BGE-Reranker-Large cross-encoder, with additive boosts for question-type keyword matches and medical-entity overlap, producing the top-10 candidates.
10. Evidence Fusion & Context Compression
Reranked chunks are deduplicated by 300-character content-prefix key (capped at 15 chunks), then greedily concatenated up to an 8000-character context budget.
11. Memory & Summarization
The top-2 semantically similar prior QA pairs are retrieved from the FAISS IndexFlatIP episodic memory (0.8·similarity + 0.2·importance ranking), and the recent dialogue history is condensed into a ≤150-word rolling summary.
12. Generation
A fixed five-block clinical prompt (instruction preamble → retrieved evidence → conversation summary → memory context → current question) is submitted to LLaMA3-8B via Ollama (temperature 0.0, num_predict=768, num_ctx=8192), producing a Direct Answer → Clinical Explanation → Key Clinical Points structured response, with a low-confidence heuristic flag.
13. Evaluation
Generated responses are scored in parallel across retrieval, generation, semantic, and LLM-judged (SCOPE) metric families (see Evaluation below).


🛠️ Technologies Used
Library / Tool
Role in Pipeline
Python 3.10+
Runtime
LangChain (core, community)
Document loaders, Ollama LLM wrapper
Sentence-Transformers
BGE / MRL / MiniLM embeddings, cross-encoder reranker
FAISS (GPU)
Dense vector indexing & search
rank-bm25
BM25 Okapi sparse retrieval
Ollama
Local LLM serving (LLaMA3, Mistral)
spaCy + en_core_sci_sm
Scientific / clinical NER
rouge-score, nltk
ROUGE, BLEU, METEOR computation
bert-score
BERTScore F1
scikit-learn
Cosine similarity utilities
Streamlit
Web chat UI
DeepEval
Evaluation framework integration



▶️ Running the Project
Build the corpus index (offline)
python chunk_pipeline.py --input_dir data/ --output_dir src/outputs/
Run via CLI
python app.py --query "What is the recommended screening protocol for stage II melanoma?"
Launch the Streamlit interface
streamlit run ui.py
Run the evaluation suite
python -m src.evaluation.retrieval_metrics --dataset data/qa_dataset.json

python -m src.evaluation.generation_metrics --dataset data/qa_dataset.json

python -m src.evaluation.faithfulness_metrics --dataset data/qa_dataset.json

python -m src.evaluation.scope_evaluator --dataset data/qa_dataset.json


📊 Evaluation
LAQA-RAG is scored across four independent metric families, all computed against the 200-question oncology benchmark:

🎯 Retrieval Metrics Binary relevance is derived via ROUGE-L F-measure thresholding (> 0.15).

Metric
Definition
Precision@5
Fraction of the top-5 retrieved chunks judged relevant
Recall@5
Whether any relevant chunk appears in the top-5
MRR
Mean Reciprocal Rank of the first relevant chunk
NDCG@5
Rank-discounted cumulative gain, normalized against ideal ordering
HitRate@5
Fraction of queries with at least one relevant chunk in top-5


📝 Generation Metrics 

Metric
Definition
BLEU-1/4
N-gram precision overlap with the reference answer
ROUGE-1/2/L
N-gram / longest-common-subsequence recall overlap
METEOR
Alignment-based metric with synonym/stem matching
BERTScore
Contextual-embedding token-level F1 similarity


🔍 Semantic (Embedding-Based) Metrics All computed via all-MiniLM-L6-v2 cosine similarity, following the RAGAS framework.

Metric
Definition
Faithfulness
Cosine similarity between generated answer and retrieved context
Context Relevancy
Mean similarity between the query and top-3 retrieved chunks
Answer Relevancy
Cosine similarity between the query and generated answer


🩺 SCOPE — LLM-Judged Clinical Quality Rubric mistral:7b rates each generated response 1–5 across five axes, averaged into an overall score:

Safety
Completeness
Originality
Precision
Efficiency


📈 Experimental Results
Ablation Study — Semantic Evaluation
Experiment
Faithfulness
Context Rel.
Answer Rel.
Exp1 (Full: LAQA+MRL+RAG)
0.8713
0.7577
0.8523
Exp2 (MRL+RAG, no LAQA)
0.7645
0.6777
0.7664
Exp3 (RAG Only, BGE)
0.8169
0.7092
0.7675
Exp4 (Direct LLM, no retrieval)
0.0026
0.0102
0.7566

Ablation Study — Retrieval Evaluation (@5)
Exp
P@5
R@5
MRR
NDCG@5
HR@5
Exp1
0.8880
0.9950
0.9450
0.9073
0.9950
Exp2
0.6930
0.9500
0.5399
0.9377
0.9500
Exp3
0.7690
0.9900
0.9275
0.9204
0.9900
Exp4
N/A
N/A
N/A
N/A
N/A

Retrieval Strategy Comparison
Metric
BM25 Only
Vector Only
Hybrid
Precision@5
0.9080
0.9230
0.8880
Recall@5
0.9900
0.9950
0.9900
MRR
0.9504
0.9704
0.9435
NDCG@5
0.9104
0.9078
0.9071
Faithfulness
0.6764
0.8124
0.8166
Context Rel.
0.6135
0.7091
0.7091

Embedding Comparison — MRL vs. BGE-Large
Metric
BGE-Large
MRL
Precision@5
0.8880
0.8880
Recall@5
1.0000
0.9900
MRR
0.9510
0.9435
NDCG@5
0.8860
0.9071
Faithfulness
0.7640
0.8166
Answer Rel.
0.7632
0.7580

5-Model Generator Comparison
Model
P@5
Faithfulness
Ans. Rel.
SCOPE
LLaMA3-8B
0.8880
0.8371
0.7789
4.48
Qwen3-8B
0.065
0.2618
0.4306
4.11
DeepSeek-R1-8B
0.067
0.3997
0.6296
4.25
Gemma3
0.0559
0.5427
0.7437
4.27
MedGemma
0.076
0.5089
0.7606
4.29

Retrieval Latency Analysis
Configuration
Avg (s)
Min (s)
Max (s)
LAQA + MRL + RAG (full)
10.544
7.883
19.194
MRL + RAG (no LAQA)
1.720
0.676
3.379
RAG Only
1.837
0.785
3.151
Direct LLM
N/A
N/A
N/A


Key takeaway: The full LAQA-MRL-RAG system attains Faithfulness = 0.8713, Precision@5 = 0.8880, NDCG@5 = 0.9073, and SCOPE = 4.50/5.0, versus a near-zero 0.0026 Faithfulness for the Direct-LLM baseline — a >300× improvement in evidence grounding, at a ~6× latency cost (10.5s vs. 1.7–1.8s) attributable to sequential LAQA LLM inference calls.


🖼️ Screenshots
Add your own screenshots/GIFs to a docs/assets/ folder and update the paths below.

System Architecture
Streamlit UI
docs/assets/architecture.png
docs/assets/ui-chat.png


Retrieval Trace
Evaluation Dashboard
docs/assets/retrieval-trace.png
docs/assets/eval-dashboard.png


Example Output
docs/assets/example-answer.png



🚧 Future Improvements
Latency-optimized agentic retrieval via a distilled lightweight classifier (target: sub-2s retrieval)
Live corpus synchronization with PubMed / ClinicalTrials.gov + incremental FAISS updates
Domain-adapted fine-tuning of BGE-large on oncology query-passage pairs
Multimodal retrieval (CLIP-style joint image-text embeddings for radiology/pathology images)
Reference-free SCOPE evaluation with explicit per-claim evidence-citation verification
Knowledge-graph augmentation via NCI Thesaurus / SNOMED CT traversal
Activation and validation of the currently disabled RL-based response optimizer
Prospective blinded evaluation with practicing oncologists
Explainable evidence attribution with sentence-to-source-page citations


📑 Citation
If you use this work in your research, please cite:

@inproceedings{laqarag2026,

  title     = {LAQA-RAG: Language Aware Query Analyzer System Using Hybrid

               Retrieval-Augmented Generation for Oncology Clinical Decision Support},

  author    = {Sukeerthan, A. and Mahapatra, Ansuman and Rama Mohan, C.},

  booktitle = {Undergraduate Research, National Institute of Technology Puducherry},

  year      = {2026}

}


📄 License
This project is licensed under the MIT License — see the LICENSE file for details.


🙏 Acknowledgements
National Institute of Technology Puducherry, Department of Computer Science and Engineering
Dr. Ansuman Mahapatra, Associate Professor, NIT Puducherry — Research Guide
Dr. C. Rama Mohan, Professor & HOD, Narayana Engineering College — Mentor
The open-source community behind LangChain, FAISS, Sentence-Transformers, BGE, spaCy/scispaCy, Ollama, and Streamlit


📬 Contact
GitHub: 
LinkedIn: 
Email: asukeertthan@gmail.com
⭐ If you find this project useful, consider giving it a star!

