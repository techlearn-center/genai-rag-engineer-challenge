"""
Module 1.3: Embedding Models
============================

Compare different embedding models and understand their trade-offs.

Learning Objectives:
- Understand what embeddings are
- Compare embedding models (OpenAI, HuggingFace, local)
- Measure embedding quality
- Choose the right model for your use case

Run: python 03_embedding_models.py
"""

import os
import time
from typing import List
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# What are Embeddings?
# =============================================================================

def explain_embeddings():
    """
    Explain embeddings visually.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    WHAT ARE EMBEDDINGS?                          ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  Embeddings convert text into numerical vectors that capture     ║
    ║  SEMANTIC MEANING. Similar texts have similar vectors.           ║
    ║                                                                  ║
    ║  Example:                                                        ║
    ║  ─────────                                                       ║
    ║  "dog"     → [0.2, 0.8, -0.1, 0.5, ...]                        ║
    ║  "puppy"   → [0.3, 0.7, -0.1, 0.6, ...]  (similar!)            ║
    ║  "cat"     → [0.1, 0.6, 0.2, 0.4, ...]   (somewhat similar)    ║
    ║  "car"     → [-0.5, 0.1, 0.8, -0.2, ...] (different!)          ║
    ║                                                                  ║
    ║  How similarity is measured:                                     ║
    ║  ────────────────────────────                                    ║
    ║  • Cosine Similarity: angle between vectors (most common)        ║
    ║  • Euclidean Distance: straight-line distance                    ║
    ║  • Dot Product: projection of one vector onto another            ║
    ║                                                                  ║
    ║                    Vector Space                                  ║
    ║                        │                                         ║
    ║           "puppy" •    │    • "kitten"                          ║
    ║                  •     │                                         ║
    ║              "dog"     │                                         ║
    ║                        │        • "cat"                          ║
    ║         ───────────────┼───────────────                          ║
    ║                        │                                         ║
    ║                        │    • "car"                              ║
    ║                        │         • "truck"                       ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(explanation)


# =============================================================================
# Embedding Model Loaders
# =============================================================================

def get_openai_embeddings():
    """OpenAI embeddings (best quality, paid)."""
    if not os.getenv("OPENAI_API_KEY"):
        return None, "No API key"

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model="text-embedding-3-small"), "OpenAI text-embedding-3-small"


def get_huggingface_embeddings():
    """HuggingFace embeddings (free, runs locally)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        ), "HuggingFace all-MiniLM-L6-v2"
    except ImportError:
        return None, "Install: pip install langchain-huggingface"


def get_ollama_embeddings():
    """Ollama embeddings (free, local)."""
    try:
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model="nomic-embed-text"), "Ollama nomic-embed-text"
    except Exception as e:
        return None, f"Ollama not available: {e}"


# =============================================================================
# Embedding Comparison
# =============================================================================

def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors."""
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def compare_embeddings():
    """
    Compare different embedding models on the same texts.
    """
    print("\n" + "="*60)
    print("EMBEDDING MODEL COMPARISON")
    print("="*60)

    # Test texts with known relationships
    test_texts = [
        "The quick brown fox jumps over the lazy dog",
        "A fast auburn fox leaps above a sleepy canine",  # Similar to #1
        "Machine learning is transforming technology",
        "AI and deep learning are revolutionizing tech",  # Similar to #3
        "The weather today is sunny and warm",           # Different from all
    ]

    # Get available embedding models
    models = []
    for getter, name in [
        (get_huggingface_embeddings, "HuggingFace"),  # Try free option first
        (get_openai_embeddings, "OpenAI"),
        (get_ollama_embeddings, "Ollama"),
    ]:
        embeddings, description = getter()
        if embeddings:
            models.append((name, embeddings, description))
            print(f"✓ {description}")
        else:
            print(f"✗ {name}: {description}")

    if not models:
        print("\nNo embedding models available!")
        print("Install HuggingFace: pip install langchain-huggingface sentence-transformers")
        return

    # Compare embeddings from each model
    for model_name, embeddings, description in models:
        print(f"\n{'─'*60}")
        print(f"MODEL: {description}")
        print('─'*60)

        # Time the embedding generation
        start_time = time.time()
        vectors = embeddings.embed_documents(test_texts)
        embed_time = time.time() - start_time

        print(f"Embedding dimension: {len(vectors[0])}")
        print(f"Time to embed {len(test_texts)} texts: {embed_time:.3f}s")

        # Calculate similarity matrix
        print("\nSimilarity Matrix:")
        print("    ", end="")
        for i in range(len(test_texts)):
            print(f"  T{i+1}", end="")
        print()

        for i, vec_i in enumerate(vectors):
            print(f"T{i+1}: ", end="")
            for j, vec_j in enumerate(vectors):
                sim = cosine_similarity(vec_i, vec_j)
                print(f" {sim:.2f}", end="")
            print()

        # Check if model captures expected similarities
        sim_1_2 = cosine_similarity(vectors[0], vectors[1])
        sim_3_4 = cosine_similarity(vectors[2], vectors[3])
        sim_1_5 = cosine_similarity(vectors[0], vectors[4])

        print(f"\nExpected similarities:")
        print(f"  T1 vs T2 (fox sentences): {sim_1_2:.3f} (should be HIGH)")
        print(f"  T3 vs T4 (AI sentences):  {sim_3_4:.3f} (should be HIGH)")
        print(f"  T1 vs T5 (unrelated):     {sim_1_5:.3f} (should be LOW)")


# =============================================================================
# Embedding Model Characteristics
# =============================================================================

def print_model_comparison():
    """
    Print comparison of embedding models.
    """
    comparison = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                 EMBEDDING MODEL COMPARISON                       ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  MODEL                  │ DIM   │ COST    │ QUALITY │ SPEED     ║
    ║  ──────────────────────────────────────────────────────────────  ║
    ║  OpenAI text-embedding-3-small                                   ║
    ║                         │ 1536  │ $0.02/M │ ★★★★★  │ Fast (API) ║
    ║                                                                  ║
    ║  OpenAI text-embedding-3-large                                   ║
    ║                         │ 3072  │ $0.13/M │ ★★★★★  │ Fast (API) ║
    ║                                                                  ║
    ║  all-MiniLM-L6-v2 (HuggingFace)                                 ║
    ║                         │ 384   │ FREE    │ ★★★★   │ Medium     ║
    ║                                                                  ║
    ║  all-mpnet-base-v2 (HuggingFace)                                ║
    ║                         │ 768   │ FREE    │ ★★★★☆  │ Slower     ║
    ║                                                                  ║
    ║  nomic-embed-text (Ollama)                                      ║
    ║                         │ 768   │ FREE    │ ★★★★   │ Local      ║
    ║                                                                  ║
    ║  Cohere embed-multilingual-v3.0                                 ║
    ║                         │ 1024  │ $0.10/M │ ★★★★★  │ Fast (API) ║
    ║                                                                  ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  RECOMMENDATIONS:                                                ║
    ║  ├─ Learning/Prototyping: all-MiniLM-L6-v2 (free, good enough) ║
    ║  ├─ Production: OpenAI text-embedding-3-small (best balance)    ║
    ║  ├─ Multilingual: Cohere or OpenAI                              ║
    ║  └─ Privacy/Offline: nomic-embed-text via Ollama                ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(comparison)


# =============================================================================
# Embedding Quality Tests
# =============================================================================

def test_semantic_similarity():
    """
    Test if embeddings capture semantic similarity properly.
    """
    print("\n" + "="*60)
    print("SEMANTIC SIMILARITY TEST")
    print("="*60)

    # Get embeddings (try HuggingFace first as it's free)
    embeddings, name = get_huggingface_embeddings()
    if not embeddings:
        embeddings, name = get_openai_embeddings()
    if not embeddings:
        print("No embedding model available")
        return

    print(f"Using: {name}\n")

    # Test cases: (text1, text2, expected_similarity)
    test_cases = [
        ("I love programming", "Coding is my passion", "HIGH"),
        ("The cat sat on the mat", "A feline rested on the rug", "HIGH"),
        ("Python is a programming language", "Python is a type of snake", "MEDIUM"),
        ("I love ice cream", "Quantum physics is complex", "LOW"),
        ("The stock market crashed", "Financial markets tumbled", "HIGH"),
    ]

    print("{:<35} {:<35} {:>8} {:>8}".format(
        "Text 1", "Text 2", "Expected", "Actual"
    ))
    print("-" * 90)

    for text1, text2, expected in test_cases:
        vec1 = embeddings.embed_query(text1)
        vec2 = embeddings.embed_query(text2)
        sim = cosine_similarity(vec1, vec2)

        # Categorize actual similarity
        if sim > 0.7:
            actual = "HIGH"
        elif sim > 0.4:
            actual = "MEDIUM"
        else:
            actual = "LOW"

        match = "✓" if actual == expected else "✗"

        print("{:<35} {:<35} {:>8} {:>6.3f} {}".format(
            text1[:33], text2[:33], expected, sim, match
        ))


# =============================================================================
# Query vs Document Embeddings
# =============================================================================

def explain_asymmetric_embeddings():
    """
    Explain the difference between query and document embeddings.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║             QUERY vs DOCUMENT EMBEDDINGS                         ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  Some embedding models treat queries and documents differently:  ║
    ║                                                                  ║
    ║  SYMMETRIC (same embedding for both):                            ║
    ║  ├─ OpenAI embeddings                                            ║
    ║  ├─ Most sentence-transformers                                   ║
    ║  └─ Use: embed_query() and embed_documents() are equivalent      ║
    ║                                                                  ║
    ║  ASYMMETRIC (different embeddings):                              ║
    ║  ├─ Some specialized retrieval models                            ║
    ║  ├─ Query: "What is machine learning?"                          ║
    ║  ├─ Document: "Machine learning is a subset of AI..."           ║
    ║  └─ The query embedding is optimized to find documents           ║
    ║                                                                  ║
    ║  IN PRACTICE:                                                    ║
    ║  ├─ Always use embed_query() for user questions                  ║
    ║  └─ Always use embed_documents() for your knowledge base         ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(explanation)


# =============================================================================
# Exercise
# =============================================================================

def exercise():
    """
    Hands-on exercise for students.
    """
    print("\n" + "="*60)
    print("EXERCISE: Evaluate Embedding Quality")
    print("="*60)

    exercise_text = """
    YOUR TASK:
    ----------
    Create a set of test queries and documents, then measure:
    1. Do similar documents have high similarity scores?
    2. Can the embedding find the right document for a query?

    CODE TEMPLATE:
    --------------
    ```python
    from langchain_huggingface import HuggingFaceEmbeddings
    import numpy as np

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Your documents (knowledge base)
    documents = [
        "Python is a programming language known for simplicity",
        "JavaScript runs in web browsers",
        "Machine learning uses data to make predictions",
    ]

    # Your test queries
    queries = [
        "What language is easy to learn?",
        "How do I run code in a browser?",
        "What is ML?",
    ]

    # Expected matches (query index -> document index)
    expected = {0: 0, 1: 1, 2: 2}

    # Embed everything
    doc_vectors = embeddings.embed_documents(documents)

    # Test each query
    for q_idx, query in enumerate(queries):
        q_vector = embeddings.embed_query(query)

        # Find most similar document
        similarities = []
        for d_idx, d_vector in enumerate(doc_vectors):
            sim = np.dot(q_vector, d_vector) / (
                np.linalg.norm(q_vector) * np.linalg.norm(d_vector)
            )
            similarities.append((d_idx, sim))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        best_match = similarities[0][0]

        # Check if correct
        correct = "✓" if best_match == expected[q_idx] else "✗"
        print(f"Query: '{query}'")
        print(f"  Best match: Document {best_match} ({correct})")
        print(f"  Similarity: {similarities[0][1]:.3f}")
    ```

    QUESTIONS:
    ----------
    1. What happens with ambiguous queries?
    2. How does query length affect results?
    3. Try a different embedding model - does it change results?
    """
    print(exercise_text)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("MODULE 1.3: EMBEDDING MODELS")
    print("="*60)

    # Explain embeddings
    explain_embeddings()

    # Compare embedding models
    compare_embeddings()

    # Model comparison table
    print_model_comparison()

    # Semantic similarity test
    test_semantic_similarity()

    # Query vs Document explanation
    explain_asymmetric_embeddings()

    # Exercise
    exercise()

    print("\n" + "="*60)
    print("MODULE 1.3 COMPLETE!")
    print("="*60)
    print("\nKey Takeaway: For most use cases, all-MiniLM-L6-v2 is a great")
    print("free option. Use OpenAI embeddings for production quality.")
    print("\nNext: Run 04_vector_stores.py to learn about vector databases.")
