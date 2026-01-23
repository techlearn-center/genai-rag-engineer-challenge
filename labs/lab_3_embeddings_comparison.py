"""
Lab 3: Embeddings Deep Dive
===========================

OBJECTIVE:
Understand how embeddings work and compare different embedding models.

TIME: 45 minutes
DIFFICULTY: Intermediate

WHAT YOU'LL LEARN:
- How text embeddings capture meaning
- Comparing embedding models
- Visualizing embedding spaces
- Measuring semantic similarity

INSTRUCTIONS:
1. Complete the TODOs to implement different embedding models
2. Compare their performance on semantic similarity
3. Visualize the embedding space
4. Answer the reflection questions
"""

import os
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# TODO 1: Import embedding models
# ============================================================================
# Hint: Import from langchain_ollama, langchain_openai, or langchain_huggingface

# YOUR CODE HERE:
from langchain_ollama import OllamaEmbeddings

# Optional: If you have OpenAI API key
# from langchain_openai import OpenAIEmbeddings

# Optional: HuggingFace embeddings (runs locally)
# from langchain_huggingface import HuggingFaceEmbeddings


@dataclass
class EmbeddingResult:
    """Results from embedding comparison"""
    model_name: str
    dimension: int
    embedding_time: float
    embeddings: List[List[float]]


# Test sentences for embedding comparison
# These are designed to test semantic understanding
TEST_SENTENCES = {
    "programming": [
        "Python is a popular programming language",
        "JavaScript is used for web development",
        "Machine learning models are trained on data",
    ],
    "food": [
        "Pizza is a delicious Italian dish",
        "Sushi is a traditional Japanese food",
        "Tacos are a popular Mexican meal",
    ],
    "similar_meaning": [
        "The cat sat on the mat",
        "A feline rested on the rug",
        "The dog ran in the park",  # Different meaning
    ],
    "questions": [
        "What is machine learning?",
        "How does ML work?",
        "Where is the nearest restaurant?",  # Different topic
    ],
}


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate cosine similarity between two vectors.

    Args:
        vec1: First vector
        vec2: Second vector

    Returns:
        Cosine similarity score (-1 to 1)
    """
    # ========================================================================
    # TODO 2: Implement cosine similarity
    # ========================================================================
    # Hint: Use numpy for efficient computation
    # Formula: cos(θ) = (A · B) / (||A|| × ||B||)

    # YOUR CODE HERE:
    a = np.array(vec1)
    b = np.array(vec2)

    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def euclidean_distance(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculate Euclidean distance between two vectors.

    Args:
        vec1: First vector
        vec2: Second vector

    Returns:
        Euclidean distance (0 to infinity, lower = more similar)
    """
    # ========================================================================
    # TODO 3: Implement Euclidean distance
    # ========================================================================
    # Hint: sqrt(sum((a - b)^2))

    # YOUR CODE HERE:
    a = np.array(vec1)
    b = np.array(vec2)

    return np.linalg.norm(a - b)


def get_ollama_embeddings() -> OllamaEmbeddings:
    """
    Create Ollama embeddings model.

    Returns:
        OllamaEmbeddings instance
    """
    # ========================================================================
    # TODO 4: Create Ollama embeddings
    # ========================================================================
    # Hint: Use "nomic-embed-text" or "mxbai-embed-large"

    # YOUR CODE HERE:
    return OllamaEmbeddings(model="nomic-embed-text")


def create_similarity_matrix(embeddings: List[List[float]], labels: List[str]) -> Dict:
    """
    Create a similarity matrix for a set of embeddings.

    Args:
        embeddings: List of embedding vectors
        labels: Labels for each embedding

    Returns:
        Dictionary with similarity matrix and labels
    """
    # ========================================================================
    # TODO 5: Create similarity matrix
    # ========================================================================
    # Hint: Calculate pairwise cosine similarity

    # YOUR CODE HERE:
    n = len(embeddings)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            matrix[i, j] = cosine_similarity(embeddings[i], embeddings[j])

    return {
        "matrix": matrix.tolist(),
        "labels": labels,
    }


def print_similarity_matrix(sim_data: Dict):
    """Print similarity matrix in readable format"""
    matrix = sim_data["matrix"]
    labels = sim_data["labels"]

    # Truncate labels for display
    short_labels = [l[:15] + "..." if len(l) > 15 else l for l in labels]

    print("\nSimilarity Matrix:")
    print("-" * 80)

    # Header
    print(f"{'':20}", end="")
    for label in short_labels:
        print(f"{label:>18}", end="")
    print()

    # Rows
    for i, row in enumerate(matrix):
        print(f"{short_labels[i]:20}", end="")
        for val in row:
            print(f"{val:18.3f}", end="")
        print()


def find_most_similar(query: str, documents: List[str], embeddings_model) -> List[Tuple[str, float]]:
    """
    Find most similar documents to a query.

    Args:
        query: Query string
        documents: List of documents to search
        embeddings_model: Embedding model to use

    Returns:
        List of (document, similarity_score) sorted by similarity
    """
    # ========================================================================
    # TODO 6: Implement semantic search
    # ========================================================================
    # Hint:
    # 1. Embed the query
    # 2. Embed all documents
    # 3. Calculate similarity
    # 4. Sort by similarity

    # YOUR CODE HERE:
    query_embedding = embeddings_model.embed_query(query)
    doc_embeddings = embeddings_model.embed_documents(documents)

    results = []
    for doc, doc_emb in zip(documents, doc_embeddings):
        similarity = cosine_similarity(query_embedding, doc_emb)
        results.append((doc, similarity))

    # Sort by similarity (highest first)
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def analyze_embedding_dimensions(embedding: List[float], top_n: int = 10) -> Dict:
    """
    Analyze the dimensions of an embedding.

    Args:
        embedding: Embedding vector
        top_n: Number of top dimensions to show

    Returns:
        Dictionary with analysis results
    """
    # ========================================================================
    # TODO 7: Analyze embedding properties
    # ========================================================================
    # Hint: Look at statistics like mean, std, min, max, etc.

    # YOUR CODE HERE:
    arr = np.array(embedding)

    # Find indices of highest and lowest values
    top_indices = np.argsort(arr)[-top_n:][::-1]
    bottom_indices = np.argsort(arr)[:top_n]

    return {
        "dimension": len(arr),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "top_dimensions": [(int(i), float(arr[i])) for i in top_indices],
        "bottom_dimensions": [(int(i), float(arr[i])) for i in bottom_indices],
        "l2_norm": float(np.linalg.norm(arr)),
    }


def visualize_embeddings_2d(embeddings: List[List[float]], labels: List[str], categories: List[str] = None):
    """
    Visualize embeddings in 2D using PCA (prints ASCII visualization).

    Args:
        embeddings: List of embedding vectors
        labels: Labels for each embedding
        categories: Optional category for each embedding
    """
    # ========================================================================
    # TODO 8: Implement 2D visualization using PCA
    # ========================================================================
    # Note: This creates an ASCII visualization (no matplotlib required)
    # For real projects, use matplotlib or plotly

    # YOUR CODE HERE:
    from sklearn.decomposition import PCA

    # Reduce to 2D
    pca = PCA(n_components=2)
    coords = pca.fit_transform(embeddings)

    # Normalize to 0-1 range for ASCII plotting
    x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
    y_min, y_max = coords[:, 1].min(), coords[:, 1].max()

    x_norm = (coords[:, 0] - x_min) / (x_max - x_min + 1e-10)
    y_norm = (coords[:, 1] - y_min) / (y_max - y_min + 1e-10)

    # Create ASCII grid
    width, height = 60, 20
    grid = [[' ' for _ in range(width)] for _ in range(height)]

    # Plot points
    symbols = "0123456789ABCDEFGHIJ"
    for i, (x, y) in enumerate(zip(x_norm, y_norm)):
        grid_x = min(int(x * (width - 1)), width - 1)
        grid_y = min(int((1 - y) * (height - 1)), height - 1)
        grid[grid_y][grid_x] = symbols[i % len(symbols)]

    # Print grid
    print("\n2D Embedding Visualization (PCA):")
    print("+" + "-" * width + "+")
    for row in grid:
        print("|" + "".join(row) + "|")
    print("+" + "-" * width + "+")

    # Print legend
    print("\nLegend:")
    for i, label in enumerate(labels):
        print(f"  {symbols[i % len(symbols)]}: {label[:50]}")

    print(f"\nExplained variance ratio: {pca.explained_variance_ratio_}")


def test_semantic_similarity():
    """Test that semantically similar sentences have high similarity"""
    print("\n🧪 Testing Semantic Similarity Understanding")
    print("=" * 50)

    embeddings_model = get_ollama_embeddings()

    # Test similar meanings
    sentence1 = "The cat sat on the mat"
    sentence2 = "A feline rested on the rug"
    sentence3 = "The stock market crashed today"

    emb1 = embeddings_model.embed_query(sentence1)
    emb2 = embeddings_model.embed_query(sentence2)
    emb3 = embeddings_model.embed_query(sentence3)

    sim_12 = cosine_similarity(emb1, emb2)
    sim_13 = cosine_similarity(emb1, emb3)

    print(f"\nSentence 1: {sentence1}")
    print(f"Sentence 2: {sentence2}")
    print(f"Sentence 3: {sentence3}")
    print(f"\nSimilarity (1-2): {sim_12:.4f} (should be HIGH - similar meaning)")
    print(f"Similarity (1-3): {sim_13:.4f} (should be LOW - different topic)")

    assert sim_12 > sim_13, "Similar sentences should have higher similarity!"
    print("\n✅ Semantic similarity test passed!")


def main():
    """Run the embeddings lab"""
    print("🧠 Lab 3: Embeddings Deep Dive")
    print("=" * 50)

    # Initialize embedding model
    print("\n📦 Loading embedding model...")
    embeddings_model = get_ollama_embeddings()

    # Get a test embedding
    test_text = "Machine learning is fascinating"
    print(f"\n📝 Test text: '{test_text}'")

    embedding = embeddings_model.embed_query(test_text)
    print(f"📊 Embedding dimension: {len(embedding)}")

    # Analyze embedding
    analysis = analyze_embedding_dimensions(embedding)
    print(f"\n📈 Embedding Statistics:")
    print(f"   Mean: {analysis['mean']:.4f}")
    print(f"   Std:  {analysis['std']:.4f}")
    print(f"   Min:  {analysis['min']:.4f}")
    print(f"   Max:  {analysis['max']:.4f}")
    print(f"   L2 Norm: {analysis['l2_norm']:.4f}")

    # Similarity tests
    print("\n🔍 Testing Semantic Similarity")
    print("-" * 50)

    # Test programming sentences
    print("\n📌 Category: Programming")
    prog_embeddings = embeddings_model.embed_documents(TEST_SENTENCES["programming"])
    prog_matrix = create_similarity_matrix(prog_embeddings, TEST_SENTENCES["programming"])
    print_similarity_matrix(prog_matrix)

    # Test similar meaning sentences
    print("\n📌 Category: Similar Meaning Test")
    meaning_embeddings = embeddings_model.embed_documents(TEST_SENTENCES["similar_meaning"])
    meaning_matrix = create_similarity_matrix(meaning_embeddings, TEST_SENTENCES["similar_meaning"])
    print_similarity_matrix(meaning_matrix)

    # Semantic search test
    print("\n🔎 Semantic Search Test")
    print("-" * 50)

    all_docs = (
        TEST_SENTENCES["programming"] +
        TEST_SENTENCES["food"] +
        TEST_SENTENCES["questions"]
    )

    query = "How do neural networks learn?"
    print(f"\nQuery: {query}")
    print("\nResults:")

    results = find_most_similar(query, all_docs, embeddings_model)
    for i, (doc, score) in enumerate(results[:5], 1):
        print(f"  {i}. [{score:.3f}] {doc}")

    # 2D Visualization
    print("\n📊 2D Visualization")
    print("-" * 50)

    all_labels = (
        [f"prog: {s[:20]}" for s in TEST_SENTENCES["programming"]] +
        [f"food: {s[:20]}" for s in TEST_SENTENCES["food"]]
    )
    all_embeddings = embeddings_model.embed_documents(
        TEST_SENTENCES["programming"] + TEST_SENTENCES["food"]
    )

    try:
        visualize_embeddings_2d(all_embeddings, all_labels)
    except ImportError:
        print("⚠️ sklearn not installed - skipping 2D visualization")
        print("   Install with: pip install scikit-learn")


# ============================================================================
# Reflection Questions
# ============================================================================
"""
After completing the lab, answer these questions:

1. Why do semantically similar sentences have similar embeddings?


2. What is the relationship between embedding dimension and model capability?


3. When would you prefer cosine similarity over Euclidean distance?


4. How do embedding models handle words they've never seen?


5. What are the trade-offs between different embedding models?
   - OpenAI embeddings:
   - Ollama embeddings:
   - HuggingFace embeddings:


6. How might embeddings handle different languages?


"""


# ============================================================================
# Tests
# ============================================================================

def test_lab():
    """Test the embedding implementations"""
    print("\n🧪 Running tests...\n")

    # Test 1: Cosine similarity
    vec1 = [1.0, 0.0, 0.0]
    vec2 = [1.0, 0.0, 0.0]
    vec3 = [0.0, 1.0, 0.0]

    assert abs(cosine_similarity(vec1, vec2) - 1.0) < 0.001, "Identical vectors should have similarity 1"
    assert abs(cosine_similarity(vec1, vec3)) < 0.001, "Orthogonal vectors should have similarity 0"
    print("✅ Test 1: Cosine similarity correct")

    # Test 2: Euclidean distance
    dist = euclidean_distance([0, 0], [3, 4])
    assert abs(dist - 5.0) < 0.001, "Distance should be 5 (3-4-5 triangle)"
    print("✅ Test 2: Euclidean distance correct")

    # Test 3: Embedding model works
    model = get_ollama_embeddings()
    embedding = model.embed_query("Test sentence")
    assert len(embedding) > 100, "Embedding should have many dimensions"
    print(f"✅ Test 3: Embedding model works (dim={len(embedding)})")

    # Test 4: Similarity matrix
    embeddings = [[1, 0, 0], [0.9, 0.1, 0], [0, 0, 1]]
    labels = ["a", "b", "c"]
    matrix_result = create_similarity_matrix(embeddings, labels)
    assert len(matrix_result["matrix"]) == 3, "Matrix should be 3x3"
    print("✅ Test 4: Similarity matrix works")

    # Test 5: Semantic search
    docs = ["cat", "dog", "car"]
    results = find_most_similar("pet", docs, model)
    assert len(results) == 3, "Should return all documents"
    print("✅ Test 5: Semantic search works")

    # Test 6: Semantic understanding
    test_semantic_similarity()
    print("✅ Test 6: Semantic understanding verified")

    print("\n✅ All tests passed!")
    return True


if __name__ == "__main__":
    # Run tests first
    test_lab()

    # Then run main
    print("\n" + "=" * 60)
    main()
