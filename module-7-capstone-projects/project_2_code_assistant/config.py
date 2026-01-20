"""
Configuration for Code Assistant
"""

import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Repository Settings
REPO_CACHE_DIR = os.getenv("REPO_CACHE_DIR", "./repo_cache")
SUPPORTED_EXTENSIONS = [".py", ".js", ".ts", ".tsx", ".jsx"]
EXCLUDED_DIRS = ["node_modules", "venv", ".git", "__pycache__", "dist", "build", ".next"]

# Vector Store
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./code_index")

# LLM Settings
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Chunking Settings
MAX_CHUNK_TOKENS = int(os.getenv("MAX_CHUNK_TOKENS", "1500"))

# Retrieval Settings
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "10"))

# API Settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8001"))
