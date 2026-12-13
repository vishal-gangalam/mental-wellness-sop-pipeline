# Mental Wellness SOP Pipeline

An AI-assisted, multi-agent pipeline for generating, reviewing, scoring, and managing Standard Operating Procedure (SOP) chapters for mental wellness crisis response in engineering colleges.

The system uses Retrieval-Augmented Generation (RAG), configurable LLM providers, structured chapter planning, safety validation, audit scoring, checkpointing, and mandatory human approval.

> **Important:** This project is an SOP drafting and documentation support system. It does not diagnose individuals, prescribe treatment, make autonomous clinical decisions, or authorize publication without human approval. Synthetic data is used for development and testing.

## 1. Project Objectives

- Generate structured SOP chapters using a predefined ten-chapter catalog.
- Retrieve supporting evidence from a local knowledge base.
- Use specialized agents for research, planning, generation, review, scoring, and approval.
- Validate citations and safety requirements.
- Maintain execution checkpoints and support pipeline resumption.
- Require documented human approval before exporting final SOP documents.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| LLM provider | Groq API |
| Testing provider | Deterministic Mock Provider |
| Embeddings | Sentence Transformers |
| Embedding model | all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Document processing | PyMuPDF |
| Data validation | Pydantic |
| Environment configuration | python-dotenv |
| Testing | pytest |

## 3. SOP Chapter Structure

The pipeline contains ten predefined chapters:

1. CH-01 – Introduction and Scope
2. CH-02 – Roles and Responsibilities
3. CH-03 – Crisis Identification
4. CH-04 – Crisis Response Procedure
5. CH-05 – Referral and Support Services
6. CH-06 – Privacy and Confidentiality
7. CH-07 – Incident Documentation
8. CH-08 – Follow-up and Recovery Support
9. CH-09 – Training and Awareness
10. CH-10 – Review and Updates

Each chapter has a defined objective, key contents, sequence, dependencies, and supporting evidence.

## 4. System Architecture

The project is organized into modular components:

- `agents/` – Research, planning, generation, review, scoring, and human approval agents.
- `audit/` – Safety validation, execution storage, and checkpoint management.
- `config/` – Application configuration and environment settings.
- `data/` – Knowledge base documents and synthetic scenarios.
- `exporters/` – Approved SOP export functionality.
- `ingestion/` – PDF/TXT loading, text cleaning, chunking, and metadata creation.
- `models/` – Structured schemas and enumerations.
- `pipeline/` – Chapter catalog and pipeline orchestration.
- `providers/` – Mock and Groq LLM implementations.
- `rag/` – Embeddings, ChromaDB, indexing, retrieval, and citation validation.
- `tests/` – Unit, integration, and end-to-end tests.
- `main.py` – Command-line entry point.

## 5. Installation

### Prerequisites

- Python 3.12
- Git
- A Groq API key (only required when using the Groq provider)

### Set up the environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

### Configure environment variables

Copy `.env.example` to `.env` and configure the required values.

Example:

```env
LLM_PROVIDER=mock
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b
```

For Groq execution, provide your own API key locally.

**Security:** Never commit `.env` or expose API keys in source code, logs, screenshots, or public repositories.

## 6. Knowledge Base

The knowledge base is organized into four categories:

```text
data/
└── knowledge_base/
    ├── legal/
    ├── public_health/
    ├── institutional/
    └── templates/
```

Supported document formats:

- PDF
- TXT

Documents are processed through the ingestion pipeline, divided into text chunks, enriched with metadata, embedded, and indexed in ChromaDB.

Retrieved evidence is supplied to the relevant agents to support grounded chapter generation.

## 7. Running the Pipeline

### Run using the Mock Provider

```powershell
python main.py generate --provider mock
```

The Mock Provider allows deterministic testing without an API key.

### Run using Groq

```powershell
python main.py generate --provider groq
```

### Generate one chapter

```powershell
python main.py generate --provider mock --chapter CH-01
```

### Resume a previous execution

```powershell
python main.py generate --provider mock --resume
```

### View available arguments

```powershell
python main.py --help
```

**Current limitation:** Standalone `audit` mode is not implemented. Chapter review and scoring currently take place as part of the generation pipeline.

## 8. Human Approval and Export

The pipeline does not automatically approve or publish generated SOP chapters.

Each chapter passes through:

1. Research and evidence retrieval.
2. Chapter planning.
3. Content generation.
4. Review.
5. Scoring and safety validation.
6. Human approval or rejection.
7. Export authorization.

The scoring system uses a weighted 100-point rubric.

| Score | Decision |
|---|---|
| 85–100 | Eligible for human approval |
| 70–84 | Requires revision |
| Below 70 | Rejected |

Hard safety failures override the numerical score.

Even an eligible chapter requires an authorized human reviewer before export.

## 9. Checkpointing and Recovery

The pipeline supports:

- Execution snapshots.
- SHA-256 input and configuration hashes.
- Checkpoint persistence.
- Chapter-level execution recovery.
- Resuming previously completed chapters.
- Persisting human approval decisions.

These mechanisms help prevent completed work and reviewer decisions from being lost during interrupted executions.

## 10. Testing

Run the complete test suite:

```powershell
pytest -v
```

Run a particular test module:

```powershell
pytest -v tests/test_sop_pipeline.py
```

The current implementation has passed **149 automated tests**.

## 11. Safety and Limitations

- Synthetic data only.
- No autonomous clinical decisions.
- Human approval is mandatory.
- Unsupported or fabricated citations must be rejected.
- Safety hard failures override scoring.
- Generated content must not be treated as institutionally approved policy until reviewed and authorized.
- Knowledge-base evidence quality depends on the documents supplied.

## 12. Project Status

The current implementation includes document ingestion, RAG indexing and retrieval, agent orchestration, chapter generation, review, scoring, safety checks, human approval, export controls, checkpointing, and CLI integration.

Further development areas include advanced retrieval strategies, regeneration workflows, context-budget management, and expanded documentation.

---

**Project:** Mental Wellness SOP Pipeline  
**Version:** 1.0.0  
**Language:** Python  
**Execution:** Command Line Interface  
**Approval Model:** Mandatory Human Review