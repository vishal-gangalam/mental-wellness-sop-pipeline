# Mental Wellness SOP Pipeline

An AI-assisted, multi-agent pipeline for drafting, reviewing, scoring, and managing Standard Operating Procedure (SOP) chapters for mental wellness crisis response in engineering colleges.

The system combines Retrieval-Augmented Generation (RAG), configurable LLM providers, hybrid evidence retrieval, structured chapter planning, safety validation, audit scoring, checkpointing, and mandatory human approval.

> **Important:** This is an SOP drafting and documentation support system. It does not diagnose individuals, prescribe treatment, make autonomous clinical decisions, or authorize publication without human approval. Synthetic data is used for development and testing. Generated content must be reviewed by qualified human professionals before institutional use.

## 1. Project Objectives

- Generate structured SOP drafts using a predefined ten-chapter catalog.
- Retrieve supporting evidence from a local knowledge base.
- Use specialized agents for research, planning, generation, review, scoring, and approval.
- Validate citations against retrieved evidence.
- Apply safety checks and weighted audit scoring.
- Maintain execution records and checkpoints to support recovery.
- Require documented human approval before exporting final SOP documents.
- Produce chapter-wise drafts and consolidated audit reports for submission and review.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| LLM provider | Groq API |
| Testing provider | Deterministic Mock Provider |
| Embeddings | Sentence Transformers |
| Embedding model | `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Semantic retrieval | ChromaDB |
| Keyword retrieval | BM25 (`rank-bm25`) |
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

The application follows a modular, multi-agent architecture.

### Processing workflow

1. **Document ingestion:** Load supported PDF and TXT documents.
2. **Text processing:** Clean, split, and enrich documents with metadata.
3. **Embedding and indexing:** Generate embeddings and store document chunks in ChromaDB.
4. **Evidence retrieval:** Retrieve relevant evidence using semantic and BM25 keyword search, with Reciprocal Rank Fusion (RRF).
5. **Research:** Collect chapter-specific evidence.
6. **Planning:** Create a structured chapter plan.
7. **Generation:** Generate a chapter draft using the selected LLM provider.
8. **Review:** Review generated content and identify issues.
9. **Scoring and safety validation:** Evaluate the draft and identify hard safety failures.
10. **Human approval:** Record an authorized human review decision.
11. **Export:** Export consolidated SOP documents only when all required approvals are valid.

### Main project directories

| Directory | Responsibility |
|---|---|
| `agents/` | Research, planning, generation, review, scoring, and approval agents |
| `audit/` | Safety validation, execution storage, and checkpoint management |
| `config/` | Application configuration and environment settings |
| `data/` | Knowledge base documents and synthetic scenarios |
| `exporters/` | Approved SOP export and submission reporting |
| `ingestion/` | PDF/TXT loading, cleaning, chunking, and metadata creation |
| `models/` | Structured schemas and enumerations |
| `pipeline/` | Chapter catalog and pipeline orchestration |
| `providers/` | Mock and Groq LLM implementations |
| `rag/` | Embeddings, ChromaDB, indexing, retrieval, and evidence handling |
| `tests/` | Unit, integration, and end-to-end tests |
| `main.py` | Command-line entry point |

## 5. Installation

### Prerequisites

- Python 3.12
- Git
- Internet connection for installing dependencies and downloading the embedding model
- Groq API key only when using the Groq provider

### Create and activate a virtual environment

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Configure environment variables

Copy `.env.example` to `.env` and configure the values locally.

Example:

```env
LLM_PROVIDER=mock
GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-120b
```

The Mock Provider does not require an API key. For Groq execution, provide your own key in the local `.env` file.

**Security:** Never commit `.env` or expose API keys in source code, logs, screenshots, or public repositories. The `.gitignore` file excludes `.env`.

## 6. Knowledge Base and RAG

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

Documents pass through the ingestion pipeline, where text is extracted, cleaned, chunked, and enriched with metadata before being embedded and indexed in ChromaDB.

### Retrieval approach

The retriever combines:

- Semantic similarity search using sentence-transformer embeddings.
- Keyword retrieval using BM25.
- Reciprocal Rank Fusion to combine retrieval rankings.
- Optional category filtering.
- Evidence metadata and citation ID validation.

The default retrieval setting is five evidence chunks per research query.

Retrieved evidence is supplied to the relevant agents to support grounded chapter generation. Generated citation IDs are checked against the evidence retrieved for the chapter.

**Evidence limitation:** Retrieval quality depends on the documents supplied. Synthetic or example documents are not authoritative legal, medical, or institutional sources.

## 7. Running the Pipeline

### View available commands

```powershell
python main.py --help
```

### Run using the Mock Provider

```powershell
python main.py generate --provider mock
```

The Mock Provider produces deterministic outputs and allows the pipeline to run without an API key.

### Run using Groq

```powershell
python main.py generate --provider groq
```

This requires a valid Groq API key configured locally.

### Generate a specific chapter

```powershell
python main.py generate --provider mock --chapter CH-01
```

### Specify input and output directories

```powershell
python main.py generate --provider mock --input data\knowledge_base --output output\demo
```

### Resume a previous full execution

```powershell
python main.py generate --provider mock --resume
```

Resume is intended for full pipeline executions using the saved checkpoint. Single-chapter execution cannot be combined with `--resume`.

### CLI implementation notes

- The `generate` command runs chapter research, planning, generation, review, scoring, and safety validation.
- Standalone `audit` mode is not implemented; selecting it raises an explicit error.
- The `both` option currently follows the generation execution path; it should not be interpreted as a separately implemented standalone audit workflow.
- Chapter review and scoring currently take place during pipeline execution.

## 8. Scoring and Safety Validation

Each generated chapter is evaluated using a weighted 100-point rubric.

| Evaluation criterion | Maximum points |
|---|---:|
| Completeness | 20 |
| Accuracy and source reliability | 20 |
| Safety and crisis guidelines | 25 |
| Structure and clarity | 10 |
| Citations and evidence | 10 |
| Consistency | 10 |
| Documentation and audit records | 5 |
| **Total** | **100** |

### Audit decisions

| Score | Decision |
|---|---|
| 85–100 | Eligible for human approval |
| 70–84 | Requires revision |
| Below 70 | Rejected |

Hard safety failures override the numerical score. Examples include personal-data exposure, dangerous or unsupported instructions, missing critical escalation requirements, fabricated citations, and autonomous clinical decision-making.

A score of 85 or above does not automatically approve a chapter. An authorized human reviewer must still approve it.

## 9. Human Approval and Export

The pipeline separates AI-generated drafts from approved institutional documents.

The workflow is:

1. Generate and review chapter drafts.
2. Evaluate each chapter using the scoring and safety components.
3. Record a human approval or rejection decision.
4. Verify export authorization.
5. Export the consolidated SOP only when all required chapter approvals are valid.

The `SOPExporter` enforces approval checks and does not bypass them.

### Generate the submission package

After a pipeline execution, the submission reporter can create chapter-wise Markdown drafts and consolidated audit reports.

Example:

```powershell
python -m exporters.submission_reporter --input output\final_demo_verified\chapter_executions --output output\submission
```

The input directory must contain the chapter execution JSON files from the relevant run.

Expected output:

```text
output/
└── submission/
    ├── README.md
    ├── chapters/
    │   ├── CH-01.md
    │   ├── CH-02.md
    │   ├── ...
    │   └── CH-10.md
    └── reports/
        ├── consolidated_audit_report.md
        └── audit_summary.json
```

This package contains draft chapters and audit information. It is not equivalent to a human-approved, publishable SOP.

## 10. Checkpointing and Recovery

The pipeline supports:

- Execution snapshots.
- SHA-256 input and configuration hashes.
- Checkpoint persistence.
- Chapter-level execution records.
- Resuming previously completed chapters.
- Persistence of human approval decisions.

These mechanisms help preserve completed work and reviewer decisions during interrupted executions.

## 11. Testing

Run the complete test suite:

```powershell
pytest -v
```

Run a specific test module:

```powershell
pytest -v tests/test_research_agent.py
```

The latest recorded full test run completed with:

**179 tests passed, 1 warning.**

The warning was related to an upstream pytest/AnyIO deprecation notice and did not cause test failures.

Test coverage includes document ingestion, RAG setup and retrieval, agents, safety validation, scoring, approval, checkpointing, execution storage, exporters, and CLI integration.

## 12. Current Demonstration Status

The verified demonstration run used the deterministic Mock Provider and the local synthetic knowledge base.

Recorded results:

- Ten chapter drafts generated.
- Average audit score: 70.0.
- Chapter decision: `REQUIRES_REVISION`.
- Human approval: `PENDING`.
- Export authorization: not granted.
- Final SOP publication: not performed.

These results are intentional and demonstrate that the pipeline does not treat mock-generated content as automatically approved institutional guidance.

## 13. Safety, Scope, and Limitations

- Synthetic data is used for development and demonstration.
- The system does not diagnose, prescribe treatment, or make clinical decisions.
- Generated content is not a substitute for qualified professional judgment.
- Legal, public-health, and institutional claims must be checked against current authoritative sources.
- Human review and approval are mandatory before institutional use.
- Fabricated or unsupported citations must not be accepted.
- Safety hard failures override numerical scores.
- The Mock Provider is for deterministic development and testing, not professional evaluation.
- The current CLI does not implement standalone audit mode.

## 14. Future Development

Potential improvements include:

- A separately implemented standalone audit workflow.
- More advanced source authority and freshness verification.
- Improved clinical and procedural safety evaluation by qualified reviewers.
- More extensive context-budget and truncation management.
- Controlled chapter regeneration and revision workflows.
- Expanded reporting and reviewer interfaces.

---

**Project:** Mental Wellness SOP Pipeline  
**Version:** 1.0.0  
**Language:** Python 3.12  
**Execution:** Command Line Interface  
**Architecture:** Multi-Agent RAG Pipeline  
**Approval Model:** Mandatory Human Review  
**Development Data:** Synthetic