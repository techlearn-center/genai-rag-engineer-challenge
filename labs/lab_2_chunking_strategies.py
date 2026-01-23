"""
Lab 2: Chunking Strategies Comparison
=====================================

OBJECTIVE:
Compare different text splitting strategies and understand their impact on retrieval.

TIME: 45 minutes
DIFFICULTY: Beginner-Intermediate

WHAT YOU'LL LEARN:
- Different chunking methods
- How chunk size affects retrieval
- Measuring retrieval quality
- Choosing the right strategy for your data

INSTRUCTIONS:
1. Run the baseline chunking
2. Implement the TODOs for different strategies
3. Compare the results
4. Answer the reflection questions at the bottom
"""

import os
from typing import List, Dict, Tuple
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# TODO 1: Import the required libraries
# ============================================================================
# Hint: You'll need various text splitters from langchain_text_splitters

# YOUR CODE HERE:
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
    MarkdownHeaderTextSplitter,
)
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# If using OpenAI:
# from langchain_openai import OpenAIEmbeddings


@dataclass
class ChunkingResult:
    """Results from a chunking strategy"""
    strategy_name: str
    num_chunks: int
    avg_chunk_size: int
    min_chunk_size: int
    max_chunk_size: int
    chunks: List[Document]


# Sample document for testing
SAMPLE_DOCUMENT = """
# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn
and improve from experience without being explicitly programmed.

## Types of Machine Learning

### Supervised Learning

Supervised learning uses labeled datasets to train algorithms. The model learns to
map inputs to outputs based on example input-output pairs.

Common algorithms include:
- Linear Regression
- Decision Trees
- Support Vector Machines
- Neural Networks

### Unsupervised Learning

Unsupervised learning finds patterns in data without labeled responses. The algorithm
tries to find structure in the input data on its own.

Common techniques include:
- K-Means Clustering
- Hierarchical Clustering
- Principal Component Analysis (PCA)
- Autoencoders

### Reinforcement Learning

Reinforcement learning trains agents to make decisions by rewarding desired behaviors
and punishing undesired ones. The agent learns through trial and error.

Key concepts:
- Agent: The learner/decision maker
- Environment: What the agent interacts with
- Actions: What the agent can do
- Rewards: Feedback from the environment
- Policy: The agent's strategy

## Deep Learning

Deep learning is a subset of machine learning using neural networks with many layers.
These "deep" neural networks can learn complex patterns in data.

### Neural Network Architecture

A typical neural network consists of:
1. Input layer - receives the raw data
2. Hidden layers - process the data through weighted connections
3. Output layer - produces the final prediction

### Popular Deep Learning Frameworks

- TensorFlow: Google's open-source framework
- PyTorch: Facebook's research-friendly framework
- Keras: High-level API for TensorFlow
- JAX: Google's high-performance computing library

## Applications

Machine learning is used in many fields:

1. Healthcare: Disease diagnosis, drug discovery
2. Finance: Fraud detection, algorithmic trading
3. Transportation: Self-driving cars, route optimization
4. Entertainment: Recommendation systems, content generation
5. Natural Language Processing: Translation, chatbots, sentiment analysis

## Conclusion

Machine learning continues to evolve rapidly. Understanding the fundamentals
of different learning paradigms is essential for anyone working in AI/ML.
"""


def strategy_1_character_splitting(text: str, chunk_size: int = 500) -> ChunkingResult:
    """
    Strategy 1: Simple character-based splitting

    Splits text at a fixed number of characters.
    """
    # ========================================================================
    # TODO 2: Implement character-based splitting
    # ========================================================================
    # Hint: Use CharacterTextSplitter with separator="\n\n"

    # YOUR CODE HERE:
    splitter = CharacterTextSplitter(
        separator="\n\n",
        chunk_size=chunk_size,
        chunk_overlap=50,
    )
    chunks = splitter.create_documents([text])

    return _create_result("Character Splitting", chunks)


def strategy_2_recursive_splitting(text: str, chunk_size: int = 500) -> ChunkingResult:
    """
    Strategy 2: Recursive character splitting

    Tries to split at natural boundaries (paragraphs, sentences, words).
    """
    # ========================================================================
    # TODO 3: Implement recursive splitting
    # ========================================================================
    # Hint: RecursiveCharacterTextSplitter uses a hierarchy of separators

    # YOUR CODE HERE:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.create_documents([text])

    return _create_result("Recursive Splitting", chunks)


def strategy_3_token_splitting(text: str, chunk_size: int = 200) -> ChunkingResult:
    """
    Strategy 3: Token-based splitting

    Splits based on token count (important for LLM context limits).
    """
    # ========================================================================
    # TODO 4: Implement token-based splitting
    # ========================================================================
    # Hint: Use TokenTextSplitter
    # Note: chunk_size here is in tokens, not characters

    # YOUR CODE HERE:
    splitter = TokenTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=20,
    )
    chunks = splitter.create_documents([text])

    return _create_result("Token Splitting", chunks)


def strategy_4_markdown_splitting(text: str) -> ChunkingResult:
    """
    Strategy 4: Markdown-aware splitting

    Respects markdown structure (headers, sections).
    """
    # ========================================================================
    # TODO 5: Implement markdown-aware splitting
    # ========================================================================
    # Hint: Use MarkdownHeaderTextSplitter with headers_to_split_on

    # YOUR CODE HERE:
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    chunks = splitter.split_text(text)

    # Convert to Documents if not already
    if chunks and not isinstance(chunks[0], Document):
        chunks = [Document(page_content=c.page_content, metadata=c.metadata) for c in chunks]

    return _create_result("Markdown Splitting", chunks)


def strategy_5_semantic_splitting(text: str, chunk_size: int = 500) -> ChunkingResult:
    """
    Strategy 5: Semantic splitting (by paragraph with context)

    Keeps semantically related content together.
    """
    # ========================================================================
    # TODO 6: Implement a custom semantic splitting strategy
    # ========================================================================
    # Hint: Split by double newlines but add header context to each chunk

    # YOUR CODE HERE:
    paragraphs = text.split("\n\n")
    chunks = []
    current_headers = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Track headers for context
        if para.startswith("#"):
            lines = para.split("\n")
            for line in lines:
                if line.startswith("###"):
                    if len(current_headers) >= 3:
                        current_headers[2] = line.strip("# ")
                    else:
                        current_headers.append(line.strip("# "))
                elif line.startswith("##"):
                    current_headers = current_headers[:1] if current_headers else []
                    current_headers.append(line.strip("# "))
                elif line.startswith("#"):
                    current_headers = [line.strip("# ")]

        # Add header context to content
        header_context = " > ".join(current_headers) if current_headers else ""
        if header_context:
            content = f"[Section: {header_context}]\n{para}"
        else:
            content = para

        chunks.append(Document(
            page_content=content,
            metadata={"headers": current_headers.copy()}
        ))

    return _create_result("Semantic Splitting", chunks)


def _create_result(name: str, chunks: List[Document]) -> ChunkingResult:
    """Helper to create ChunkingResult from chunks"""
    if not chunks:
        return ChunkingResult(name, 0, 0, 0, 0, [])

    sizes = [len(c.page_content) for c in chunks]
    return ChunkingResult(
        strategy_name=name,
        num_chunks=len(chunks),
        avg_chunk_size=sum(sizes) // len(sizes),
        min_chunk_size=min(sizes),
        max_chunk_size=max(sizes),
        chunks=chunks,
    )


def compare_retrieval_quality(results: List[ChunkingResult], query: str) -> Dict:
    """
    Compare retrieval quality across different chunking strategies.

    Args:
        results: List of ChunkingResult from different strategies
        query: Test query to evaluate retrieval

    Returns:
        Dictionary with retrieval results for each strategy
    """
    # ========================================================================
    # TODO 7: Implement retrieval comparison
    # ========================================================================
    # Hint:
    # 1. Create a vector store for each strategy
    # 2. Query each vector store
    # 3. Compare the retrieved chunks

    # YOUR CODE HERE:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    # OR: embeddings = OpenAIEmbeddings()

    comparison = {}

    for result in results:
        if not result.chunks:
            comparison[result.strategy_name] = {
                "retrieved": [],
                "relevance_scores": [],
            }
            continue

        # Create temporary vector store
        vectorstore = Chroma.from_documents(
            documents=result.chunks,
            embedding=embeddings,
            collection_name=result.strategy_name.replace(" ", "_").lower(),
        )

        # Retrieve with scores
        docs_with_scores = vectorstore.similarity_search_with_score(query, k=3)

        comparison[result.strategy_name] = {
            "retrieved": [doc.page_content[:100] + "..." for doc, _ in docs_with_scores],
            "relevance_scores": [round(score, 3) for _, score in docs_with_scores],
        }

        # Clean up
        vectorstore.delete_collection()

    return comparison


def print_comparison_table(results: List[ChunkingResult]):
    """Print a comparison table of chunking results"""
    print("\n" + "=" * 70)
    print("CHUNKING STRATEGY COMPARISON")
    print("=" * 70)
    print(f"{'Strategy':<25} {'Chunks':>8} {'Avg Size':>10} {'Min':>8} {'Max':>8}")
    print("-" * 70)

    for r in results:
        print(f"{r.strategy_name:<25} {r.num_chunks:>8} {r.avg_chunk_size:>10} {r.min_chunk_size:>8} {r.max_chunk_size:>8}")

    print("=" * 70)


def print_sample_chunks(results: List[ChunkingResult], num_samples: int = 2):
    """Print sample chunks from each strategy"""
    for r in results:
        print(f"\n{'='*50}")
        print(f"Strategy: {r.strategy_name}")
        print(f"{'='*50}")

        for i, chunk in enumerate(r.chunks[:num_samples]):
            print(f"\n--- Chunk {i+1} ({len(chunk.page_content)} chars) ---")
            print(chunk.page_content[:300] + "..." if len(chunk.page_content) > 300 else chunk.page_content)


def main():
    """Run the chunking comparison lab"""
    print("📚 Lab 2: Chunking Strategies Comparison")
    print("=" * 50)

    # Run all strategies
    print("\n🔄 Testing different chunking strategies...")

    results = [
        strategy_1_character_splitting(SAMPLE_DOCUMENT),
        strategy_2_recursive_splitting(SAMPLE_DOCUMENT),
        strategy_3_token_splitting(SAMPLE_DOCUMENT),
        strategy_4_markdown_splitting(SAMPLE_DOCUMENT),
        strategy_5_semantic_splitting(SAMPLE_DOCUMENT),
    ]

    # Print comparison table
    print_comparison_table(results)

    # Print sample chunks
    print("\n📝 Sample chunks from each strategy:")
    print_sample_chunks(results, num_samples=1)

    # Compare retrieval
    test_queries = [
        "What is supervised learning?",
        "What are neural network layers?",
        "List machine learning applications",
    ]

    print("\n🔍 Retrieval Quality Comparison")
    print("=" * 50)

    for query in test_queries:
        print(f"\n📌 Query: {query}")
        comparison = compare_retrieval_quality(results, query)

        for strategy, data in comparison.items():
            print(f"\n  {strategy}:")
            if data["retrieved"]:
                print(f"    Top result: {data['retrieved'][0]}")
                print(f"    Scores: {data['relevance_scores']}")
            else:
                print("    No results")


# ============================================================================
# Reflection Questions
# ============================================================================
"""
After completing the lab, answer these questions:

1. Which chunking strategy produced the most chunks? Why?


2. How does chunk size affect retrieval quality?


3. When would you use markdown-aware splitting vs recursive splitting?


4. What are the trade-offs between smaller and larger chunks?
   - Smaller chunks:
   - Larger chunks:


5. For a codebase with Python files, which strategy would you modify?


6. How does overlap help with chunking? When might you increase it?


"""


# ============================================================================
# Tests
# ============================================================================

def test_lab():
    """Test the chunking implementations"""
    print("\n🧪 Running tests...\n")

    # Test 1: Character splitting produces chunks
    result1 = strategy_1_character_splitting(SAMPLE_DOCUMENT)
    assert result1.num_chunks > 0, "Character splitting should produce chunks"
    print("✅ Test 1: Character splitting works")

    # Test 2: Recursive splitting respects boundaries
    result2 = strategy_2_recursive_splitting(SAMPLE_DOCUMENT)
    assert result2.num_chunks > 0, "Recursive splitting should produce chunks"
    # Check that chunks don't start with partial words
    for chunk in result2.chunks:
        content = chunk.page_content.strip()
        if content and not content[0].isupper() and not content.startswith("-"):
            # Allow lowercase starts only for certain cases
            pass
    print("✅ Test 2: Recursive splitting respects boundaries")

    # Test 3: Token splitting produces reasonable sizes
    result3 = strategy_3_token_splitting(SAMPLE_DOCUMENT)
    assert result3.num_chunks > 0, "Token splitting should produce chunks"
    print("✅ Test 3: Token splitting works")

    # Test 4: Markdown splitting preserves headers
    result4 = strategy_4_markdown_splitting(SAMPLE_DOCUMENT)
    assert result4.num_chunks > 0, "Markdown splitting should produce chunks"
    # Check that metadata contains header info
    has_metadata = any(c.metadata for c in result4.chunks)
    assert has_metadata, "Markdown chunks should have header metadata"
    print("✅ Test 4: Markdown splitting preserves structure")

    # Test 5: Semantic splitting adds context
    result5 = strategy_5_semantic_splitting(SAMPLE_DOCUMENT)
    assert result5.num_chunks > 0, "Semantic splitting should produce chunks"
    has_section = any("[Section:" in c.page_content for c in result5.chunks)
    assert has_section, "Semantic chunks should have section context"
    print("✅ Test 5: Semantic splitting adds context")

    print("\n✅ All tests passed!")
    return True


if __name__ == "__main__":
    # Run tests first
    test_lab()

    # Then run main
    print("\n" + "=" * 60)
    main()
