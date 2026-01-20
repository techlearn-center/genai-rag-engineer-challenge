"""
Module 4: MLOps - Docker Containerization
=========================================

Learn to containerize RAG applications with Docker.
This module creates the files needed for containerization.

Key Concepts:
- Dockerfile best practices
- Multi-stage builds
- Docker Compose for services
- Environment configuration

Run: python 02_docker_containerization.py
This will generate Docker files in the current directory.
"""

import os

# ============================================
# DOCKERFILE TEMPLATE
# ============================================

DOCKERFILE = '''# RAG Application Dockerfile
# ========================
# Multi-stage build for optimized image size

# Stage 1: Builder
FROM python:3.11-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    build-essential \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip wheel --no-cache-dir --no-deps --wheel-dir /app/wheels -r requirements.txt

# Stage 2: Runtime
FROM python:3.11-slim as runtime

WORKDIR /app

# Create non-root user for security
RUN useradd --create-home --shell /bin/bash appuser

# Copy wheels from builder stage
COPY --from=builder /app/wheels /wheels
RUN pip install --no-cache /wheels/*

# Copy application code
COPY . .

# Set ownership to non-root user
RUN chown -R appuser:appuser /app
USER appuser

# Environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "01_fastapi_deployment:app", "--host", "0.0.0.0", "--port", "8000"]
'''

# ============================================
# DOCKER COMPOSE TEMPLATE
# ============================================

DOCKER_COMPOSE = '''version: '3.8'

services:
  # Main RAG API Service
  rag-api:
    build:
      context: .
      dockerfile: Dockerfile
    ports:
      - "8000:8000"
    environment:
      - USE_OLLAMA=true
      - OLLAMA_HOST=http://ollama:11434
      - CHROMA_HOST=chroma
      - REDIS_HOST=redis
    depends_on:
      - ollama
      - chroma
      - redis
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
    restart: unless-stopped
    networks:
      - rag-network

  # Ollama for local LLM inference
  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama-data:/root/.ollama
    environment:
      - OLLAMA_KEEP_ALIVE=24h
    # Pull models on startup (uncomment as needed)
    # command: >
    #   sh -c "ollama pull llama3.2 && ollama pull nomic-embed-text && ollama serve"
    restart: unless-stopped
    networks:
      - rag-network
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]

  # ChromaDB for vector storage
  chroma:
    image: chromadb/chroma:latest
    ports:
      - "8001:8000"
    volumes:
      - chroma-data:/chroma/chroma
    environment:
      - CHROMA_SERVER_AUTH_PROVIDER=chromadb.auth.token.TokenAuthServerProvider
      - CHROMA_SERVER_AUTH_CREDENTIALS=your-secret-token
      - CHROMA_SERVER_AUTH_TOKEN_TRANSPORT_HEADER=Authorization
    restart: unless-stopped
    networks:
      - rag-network

  # Redis for caching
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis-data:/data
    command: redis-server --appendonly yes
    restart: unless-stopped
    networks:
      - rag-network

  # Monitoring with Prometheus (optional)
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
    restart: unless-stopped
    networks:
      - rag-network
    profiles:
      - monitoring

  # Grafana for visualization (optional)
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    restart: unless-stopped
    networks:
      - rag-network
    profiles:
      - monitoring

networks:
  rag-network:
    driver: bridge

volumes:
  ollama-data:
  chroma-data:
  redis-data:
  prometheus-data:
  grafana-data:
'''

# ============================================
# REQUIREMENTS.TXT TEMPLATE
# ============================================

REQUIREMENTS_TXT = '''# Core dependencies
fastapi>=0.104.0
uvicorn[standard]>=0.24.0
pydantic>=2.5.0

# LangChain ecosystem
langchain>=0.1.0
langchain-community>=0.0.10
langchain-openai>=0.0.5

# Vector stores
chromadb>=0.4.0
faiss-cpu>=1.7.4

# Embeddings
sentence-transformers>=2.2.0

# HTTP client
httpx>=0.25.0
aiohttp>=3.9.0

# Caching
redis>=5.0.0

# Monitoring
prometheus-client>=0.19.0

# Utilities
python-dotenv>=1.0.0
tenacity>=8.2.0
'''

# ============================================
# PROMETHEUS CONFIG TEMPLATE
# ============================================

PROMETHEUS_CONFIG = '''global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'rag-api'
    static_configs:
      - targets: ['rag-api:8000']
    metrics_path: '/metrics'

  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']
'''

# ============================================
# .DOCKERIGNORE TEMPLATE
# ============================================

DOCKERIGNORE = '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
.venv/
env/

# IDE
.idea/
.vscode/
*.swp
*.swo

# Git
.git/
.gitignore

# Docker
Dockerfile*
docker-compose*
.docker/

# Test
.pytest_cache/
.coverage
htmlcov/

# Misc
*.md
*.txt
!requirements.txt
.env*
'''

# ============================================
# ENV EXAMPLE TEMPLATE
# ============================================

ENV_EXAMPLE = '''# LLM Configuration
USE_OLLAMA=true
OLLAMA_MODEL=llama3.2
OPENAI_API_KEY=your-key-here

# Vector Store
CHROMA_HOST=localhost
CHROMA_PORT=8001
CHROMA_AUTH_TOKEN=your-secret-token

# Redis Cache
REDIS_HOST=localhost
REDIS_PORT=6379

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=false
'''

# ============================================
# GENERATE FILES
# ============================================

def generate_docker_files(output_dir: str = "."):
    """Generate all Docker-related files."""

    files = {
        "Dockerfile": DOCKERFILE,
        "docker-compose.yml": DOCKER_COMPOSE,
        "requirements-docker.txt": REQUIREMENTS_TXT,
        "prometheus.yml": PROMETHEUS_CONFIG,
        ".dockerignore": DOCKERIGNORE,
        ".env.docker.example": ENV_EXAMPLE,
    }

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Generating Docker Files")
    print("=" * 60)

    for filename, content in files.items():
        filepath = os.path.join(output_dir, filename)
        with open(filepath, "w") as f:
            f.write(content.strip())
        print(f"✓ Created: {filepath}")

    print("\n" + "=" * 60)
    print("Docker Commands Quick Reference")
    print("=" * 60)

    commands = """
    # Build the image
    docker build -t rag-api:latest .

    # Run standalone container
    docker run -p 8000:8000 rag-api:latest

    # Run with Docker Compose (basic services)
    docker compose up -d

    # Run with monitoring stack
    docker compose --profile monitoring up -d

    # View logs
    docker compose logs -f rag-api

    # Stop all services
    docker compose down

    # Remove volumes (clean slate)
    docker compose down -v
    """
    print(commands)

    print("=" * 60)
    print("Best Practices for Production")
    print("=" * 60)

    best_practices = """
    1. SECURITY
       - Use non-root user (already in Dockerfile)
       - Scan images for vulnerabilities: docker scan rag-api:latest
       - Use secrets management (Docker secrets, Vault)
       - Never commit .env files

    2. OPTIMIZATION
       - Multi-stage builds reduce image size
       - Use .dockerignore to exclude unnecessary files
       - Pin dependency versions
       - Use slim base images

    3. MONITORING
       - Enable health checks
       - Expose metrics endpoint (/metrics)
       - Use structured logging (JSON)
       - Set up alerts on key metrics

    4. SCALING
       - Use Kubernetes for production orchestration
       - Separate stateless API from stateful services
       - Use horizontal pod autoscaling
       - Consider GPU scheduling for LLM inference

    5. CI/CD
       - Build images in CI pipeline
       - Push to container registry (ECR, GCR, Docker Hub)
       - Use image tags for versioning
       - Automate deployments with GitOps
    """
    print(best_practices)

if __name__ == "__main__":
    generate_docker_files("docker_output")

    print("\n✓ Docker files generated in 'docker_output' directory")
    print("  Copy these to your project root to use them.")
