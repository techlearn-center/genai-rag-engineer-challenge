"""
Configuration for Multimodal Search
"""

import os
from dotenv import load_dotenv

load_dotenv()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Document Processing
MAX_PAGES = int(os.getenv("MAX_PAGES", "500"))
IMAGE_DPI = int(os.getenv("IMAGE_DPI", "150"))

# Vector Store
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./multimodal_index")

# Vision Model
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o")

# LLM Settings
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Retrieval Settings
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "10"))
MAX_IMAGES_IN_RESPONSE = int(os.getenv("MAX_IMAGES_IN_RESPONSE", "3"))

# API Settings
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8002"))

# Storage
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./uploads")
RAW_CONTENT_DIR = os.getenv("RAW_CONTENT_DIR", "./raw_content")
