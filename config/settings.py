
import os
from pathlib import Path

from dotenv import load_dotenv


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

# Root directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic_scenarios"

OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR = BASE_DIR / "logs"


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

# Load environment variables from the project root
load_dotenv(BASE_DIR / ".env")


# --------------------------------------------------
# APPLICATION SETTINGS
# --------------------------------------------------

APP_NAME = "Mental Wellness SOP Pipeline"

APP_VERSION = "1.0.0"

# Mock is the default provider
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "mock").lower()

# Groq configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)


# --------------------------------------------------
# RAG CONFIGURATION
# --------------------------------------------------

# Number of document chunks retrieved per query
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))

# Embedding model
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)


# --------------------------------------------------
# GENERATION CONFIGURATION
# --------------------------------------------------

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

MAX_REGENERATION_ATTEMPTS = 3

MAX_OUTPUT_TOKENS = int(
    os.getenv("MAX_OUTPUT_TOKENS", "3000")
)


# --------------------------------------------------
# SAFETY CONFIGURATION
# --------------------------------------------------

# Only synthetic scenarios are permitted.
SYNTHETIC_DATA_ONLY = True

# AI cannot make clinical decisions.
ALLOW_AUTONOMOUS_CLINICAL_DECISIONS = False

# Human approval is mandatory before publication.
REQUIRE_HUMAN_APPROVAL = True


# --------------------------------------------------
# PROVIDER VALIDATION
# --------------------------------------------------

SUPPORTED_PROVIDERS = ("mock", "groq")


def validate_settings():
    """
    Validate application configuration.

    Groq credentials are required only when Groq is selected.
    Mock mode must work without API credentials.
    """

    if LLM_PROVIDER not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported provider: {LLM_PROVIDER}. "
            f"Choose from {SUPPORTED_PROVIDERS}."
        )

    if LLM_PROVIDER == "groq" and not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is required when using the Groq provider."
        )

    if RAG_TOP_K < 1:
        raise ValueError("RAG_TOP_K must be at least 1.")

    if MAX_RETRIES < 0:
        raise ValueError("MAX_RETRIES cannot be negative.")

    if MAX_OUTPUT_TOKENS < 1:
        raise ValueError("MAX_OUTPUT_TOKENS must be positive.")


def create_project_directories():
    """
    Create required runtime directories if they don't exist.
    """

    directories = [
        OUTPUT_DIR,
        LOG_DIR,
        KNOWLEDGE_BASE_DIR,
        SYNTHETIC_DATA_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
