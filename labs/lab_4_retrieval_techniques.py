"""
Lab 4: Advanced Retrieval Techniques
=====================================

OBJECTIVE:
Implement and compare different retrieval techniques beyond basic semantic search.

TIME: 60 minutes
DIFFICULTY: Intermediate

WHAT YOU'LL LEARN:
- Hybrid search (keyword + semantic)
- HyDE (Hypothetical Document Embeddings)
- Reranking retrieved results
- Query expansion techniques

INSTRUCTIONS:
1. Complete each retrieval technique implementation
2. Compare results on the test queries
3. Measure and compare retrieval quality
"""

import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# TODO 1: Import required libraries
# ============================================================================

# YOUR CODE HERE:
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

# For BM25
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# Optional: If you have OpenAI
# from langchain_openai import ChatOpenAI, OpenAIEmbeddings


# Sample knowledge base for testing
KNOWLEDGE_BASE = [
    Document(
        page_content="""
        RAG (Retrieval-Augmented Generation) is a technique that combines information
        retrieval with text generation. It first retrieves relevant documents from a
        knowledge base, then uses those documents as context for an LLM to generate
        accurate, grounded responses.
        """,
        metadata={"source": "rag_intro", "topic": "rag"}
    ),
    Document(
        page_content="""
        Vector databases store embeddings (numerical representations of text) and
        enable similarity search. Popular vector databases include Pinecone, Chroma,
        Qdrant, and Weaviate. They use algorithms like HNSW for fast nearest neighbor
        search.
        """,
        metadata={"source": "vector_db", "topic": "databases"}
    ),
    Document(
        page_content="""
        Embeddings are dense vector representations of text that capture semantic
        meaning. Similar texts have similar embeddings. Models like OpenAI's
        text-embedding-ada-002 or open-source alternatives like nomic-embed-text
        convert text into vectors of hundreds to thousands of dimensions.
        """,
        metadata={"source": "embeddings", "topic": "embeddings"}
    ),
    Document(
        page_content="""
        Chunking is the process of splitting documents into smaller pieces for
        embedding and retrieval. Good chunking preserves semantic coherence.
        Common strategies include fixed-size chunks, sentence splitting, and
        recursive character splitting with overlap.
        """,
        metadata={"source": "chunking", "topic": "preprocessing"}
    ),
    Document(
        page_content="""
        LangChain is a framework for building LLM applications. It provides
        abstractions for chains, agents, memory, and integrations with various
        LLMs and vector stores. LCEL (LangChain Expression Language) allows
        composing chains using the pipe operator.
        """,
        metadata={"source": "langchain", "topic": "frameworks"}
    ),
    Document(
        page_content="""
        Prompt engineering is the art of crafting effective prompts for LLMs.
        Techniques include few-shot learning (providing examples), chain-of-thought
        (asking for step-by-step reasoning), and role prompting (giving the model
        a persona).
        """,
        metadata={"source": "prompts", "topic": "prompts"}
    ),
    Document(
        page_content="""
        Fine-tuning adapts a pre-trained model to a specific task or domain.
        It involves training on a smaller, task-specific dataset. Techniques
        like LoRA (Low-Rank Adaptation) make fine-tuning more efficient by
        training only a small number of parameters.
        """,
        metadata={"source": "fine_tuning", "topic": "training"}
    ),
    Document(
        page_content="""
        Hallucinations occur when LLMs generate false or made-up information
        that sounds plausible. RAG helps reduce hallucinations by grounding
        responses in retrieved documents. Other techniques include confidence
        scoring and fact-checking pipelines.
        """,
        metadata={"source": "hallucinations", "topic": "safety"}
    ),
]

# Test queries
TEST_QUERIES = [
    "How does RAG work?",
    "What are the best vector databases?",
    "How do I prevent LLM hallucinations?",
    "What is the difference between embeddings and vectors?",
    "How should I split my documents?",
]


@dataclass
class RetrievalResult:
    """Result from a retrieval method"""
    method: str
    query: str
    documents: List[Document]
    scores: Optional[List[float]] = None


def setup_basic_retriever(documents: List[Document]) -> Tuple:
    """
    Set up basic vector store retriever.

    Returns:
        Tuple of (vectorstore, retriever)
    """
    # ========================================================================
    # TODO 2: Create basic vector store and retriever
    # ========================================================================

    # YOUR CODE HERE:
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    return vectorstore, retriever


def basic_semantic_search(query: str, retriever) -> RetrievalResult:
    """
    Perform basic semantic search.

    Args:
        query: Search query
        retriever: Vector store retriever

    Returns:
        RetrievalResult with retrieved documents
    """
    # ========================================================================
    # TODO 3: Implement basic semantic search
    # ========================================================================

    # YOUR CODE HERE:
    docs = retriever.invoke(query)

    return RetrievalResult(
        method="Basic Semantic Search",
        query=query,
        documents=docs,
    )


def keyword_search_bm25(query: str, documents: List[Document], k: int = 3) -> RetrievalResult:
    """
    Perform keyword-based BM25 search.

    BM25 (Best Matching 25) is a classic information retrieval algorithm
    that ranks documents based on term frequency and document length.

    Args:
        query: Search query
        documents: Documents to search
        k: Number of results

    Returns:
        RetrievalResult with retrieved documents
    """
    # ========================================================================
    # TODO 4: Implement BM25 keyword search
    # ========================================================================
    # Hint: Use BM25Retriever.from_documents()

    # YOUR CODE HERE:
    bm25_retriever = BM25Retriever.from_documents(documents, k=k)
    docs = bm25_retriever.invoke(query)

    return RetrievalResult(
        method="BM25 Keyword Search",
        query=query,
        documents=docs,
    )


def hybrid_search(
    query: str,
    documents: List[Document],
    vectorstore,
    weights: List[float] = [0.5, 0.5],
    k: int = 3
) -> RetrievalResult:
    """
    Perform hybrid search combining semantic and keyword search.

    Hybrid search combines the strengths of both approaches:
    - Semantic search finds conceptually similar content
    - Keyword search finds exact matches

    Args:
        query: Search query
        documents: Documents for BM25
        vectorstore: Vector store for semantic search
        weights: Weights for [BM25, semantic] (should sum to 1)
        k: Number of results

    Returns:
        RetrievalResult with retrieved documents
    """
    # ========================================================================
    # TODO 5: Implement hybrid search
    # ========================================================================
    # Hint: Use EnsembleRetriever to combine BM25 and vector retrievers

    # YOUR CODE HERE:
    bm25_retriever = BM25Retriever.from_documents(documents, k=k)
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=weights,
    )

    docs = ensemble_retriever.invoke(query)

    return RetrievalResult(
        method=f"Hybrid Search (BM25:{weights[0]}, Semantic:{weights[1]})",
        query=query,
        documents=docs[:k],  # Limit to k results
    )


def hyde_search(query: str, vectorstore, llm=None) -> RetrievalResult:
    """
    Perform HyDE (Hypothetical Document Embeddings) search.

    HyDE works by:
    1. Generating a hypothetical answer to the query
    2. Embedding that hypothetical answer
    3. Using it to find similar real documents

    This can improve retrieval by searching with a document-like embedding
    rather than a question-like embedding.

    Args:
        query: Search query
        vectorstore: Vector store for search
        llm: Language model for generating hypothetical document

    Returns:
        RetrievalResult with retrieved documents
    """
    # ========================================================================
    # TODO 6: Implement HyDE search
    # ========================================================================
    # Hint:
    # 1. Create a prompt to generate a hypothetical answer
    # 2. Use the LLM to generate the answer
    # 3. Search using the hypothetical answer instead of the query

    # YOUR CODE HERE:
    if llm is None:
        llm = OllamaLLM(model="llama3.2")

    # Generate hypothetical document
    hyde_prompt = ChatPromptTemplate.from_template("""
    Write a short, factual paragraph that would answer this question.
    Write it as if it were from an authoritative document on the topic.

    Question: {question}

    Answer (as a document excerpt):
    """)

    chain = hyde_prompt | llm | StrOutputParser()
    hypothetical_doc = chain.invoke({"question": query})

    print(f"  📝 HyDE generated: {hypothetical_doc[:100]}...")

    # Search using the hypothetical document
    docs = vectorstore.similarity_search(hypothetical_doc, k=3)

    return RetrievalResult(
        method="HyDE Search",
        query=query,
        documents=docs,
    )


def query_expansion_search(query: str, vectorstore, llm=None) -> RetrievalResult:
    """
    Perform search with query expansion.

    Query expansion generates multiple variations of the query
    to improve recall by catching different phrasings.

    Args:
        query: Original search query
        vectorstore: Vector store for search
        llm: Language model for query expansion

    Returns:
        RetrievalResult with retrieved documents
    """
    # ========================================================================
    # TODO 7: Implement query expansion
    # ========================================================================
    # Hint:
    # 1. Generate alternative phrasings of the query
    # 2. Search with each variant
    # 3. Combine and deduplicate results

    # YOUR CODE HERE:
    if llm is None:
        llm = OllamaLLM(model="llama3.2")

    # Generate query variations
    expansion_prompt = ChatPromptTemplate.from_template("""
    Generate 3 alternative phrasings of this search query.
    Each should capture the same intent but use different words.
    Return only the 3 queries, one per line.

    Original query: {query}

    Alternative queries:
    """)

    chain = expansion_prompt | llm | StrOutputParser()
    expanded = chain.invoke({"query": query})

    # Parse variations
    variations = [query]  # Include original
    for line in expanded.strip().split("\n"):
        line = line.strip().lstrip("123.-) ")
        if line and len(line) > 5:
            variations.append(line)

    print(f"  📝 Query variations: {variations[:3]}")

    # Search with each variation and collect unique results
    seen_contents = set()
    all_docs = []

    for var in variations[:4]:  # Limit to 4 variations
        docs = vectorstore.similarity_search(var, k=2)
        for doc in docs:
            # Deduplicate by content
            content_key = doc.page_content[:100]
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                all_docs.append(doc)

    return RetrievalResult(
        method="Query Expansion Search",
        query=query,
        documents=all_docs[:3],  # Return top 3
    )


def rerank_results(
    query: str,
    documents: List[Document],
    llm=None,
    top_k: int = 3
) -> List[Tuple[Document, float]]:
    """
    Rerank retrieved documents using an LLM.

    Reranking uses a more powerful model to score the relevance
    of retrieved documents, improving precision.

    Args:
        query: Original query
        documents: Documents to rerank
        llm: Language model for reranking
        top_k: Number of top documents to return

    Returns:
        List of (document, score) tuples sorted by relevance
    """
    # ========================================================================
    # TODO 8: Implement LLM-based reranking
    # ========================================================================
    # Hint:
    # 1. For each document, ask the LLM to score relevance (1-10)
    # 2. Parse the scores
    # 3. Sort by score

    # YOUR CODE HERE:
    if llm is None:
        llm = OllamaLLM(model="llama3.2")

    rerank_prompt = ChatPromptTemplate.from_template("""
    Rate how relevant this document is to the query on a scale of 1-10.
    Only output a single number.

    Query: {query}

    Document: {document}

    Relevance score (1-10):
    """)

    chain = rerank_prompt | llm | StrOutputParser()

    scored_docs = []
    for doc in documents:
        try:
            score_str = chain.invoke({
                "query": query,
                "document": doc.page_content[:500]
            })
            # Parse score
            score = float(''.join(c for c in score_str if c.isdigit() or c == '.') or '5')
            score = min(10, max(1, score))  # Clamp to 1-10
        except Exception:
            score = 5.0  # Default score

        scored_docs.append((doc, score))

    # Sort by score (highest first)
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return scored_docs[:top_k]


def compare_retrieval_methods(queries: List[str], documents: List[Document]) -> Dict:
    """
    Compare all retrieval methods on a set of queries.

    Args:
        queries: Test queries
        documents: Knowledge base documents

    Returns:
        Comparison results
    """
    print("\n🔬 Setting up retrievers...")
    vectorstore, basic_retriever = setup_basic_retriever(documents)
    llm = OllamaLLM(model="llama3.2")

    results = {}

    for query in queries:
        print(f"\n{'='*60}")
        print(f"📌 Query: {query}")
        print("=" * 60)

        results[query] = {}

        # Method 1: Basic semantic search
        print("\n🔍 Basic Semantic Search...")
        r1 = basic_semantic_search(query, basic_retriever)
        results[query]["basic"] = r1
        print(f"   Found: {[d.metadata.get('source', 'unknown') for d in r1.documents]}")

        # Method 2: BM25
        print("\n🔍 BM25 Keyword Search...")
        r2 = keyword_search_bm25(query, documents)
        results[query]["bm25"] = r2
        print(f"   Found: {[d.metadata.get('source', 'unknown') for d in r2.documents]}")

        # Method 3: Hybrid
        print("\n🔍 Hybrid Search...")
        r3 = hybrid_search(query, documents, vectorstore)
        results[query]["hybrid"] = r3
        print(f"   Found: {[d.metadata.get('source', 'unknown') for d in r3.documents]}")

        # Method 4: HyDE
        print("\n🔍 HyDE Search...")
        r4 = hyde_search(query, vectorstore, llm)
        results[query]["hyde"] = r4
        print(f"   Found: {[d.metadata.get('source', 'unknown') for d in r4.documents]}")

        # Method 5: Query Expansion
        print("\n🔍 Query Expansion Search...")
        r5 = query_expansion_search(query, vectorstore, llm)
        results[query]["expansion"] = r5
        print(f"   Found: {[d.metadata.get('source', 'unknown') for d in r5.documents]}")

    return results


def print_comparison_summary(results: Dict):
    """Print a summary comparing retrieval methods"""
    print("\n" + "=" * 70)
    print("RETRIEVAL METHOD COMPARISON SUMMARY")
    print("=" * 70)

    methods = ["basic", "bm25", "hybrid", "hyde", "expansion"]
    method_names = {
        "basic": "Semantic",
        "bm25": "BM25",
        "hybrid": "Hybrid",
        "hyde": "HyDE",
        "expansion": "Query Exp",
    }

    for query, method_results in results.items():
        print(f"\n📌 {query[:50]}...")

        for method in methods:
            if method in method_results:
                r = method_results[method]
                sources = [d.metadata.get("source", "?")[:10] for d in r.documents[:3]]
                print(f"   {method_names[method]:10}: {sources}")


def main():
    """Run the advanced retrieval lab"""
    print("🔬 Lab 4: Advanced Retrieval Techniques")
    print("=" * 50)

    # Compare methods
    results = compare_retrieval_methods(TEST_QUERIES[:3], KNOWLEDGE_BASE)

    # Print summary
    print_comparison_summary(results)

    # Demonstrate reranking
    print("\n" + "=" * 60)
    print("🏆 Reranking Demonstration")
    print("=" * 60)

    vectorstore, retriever = setup_basic_retriever(KNOWLEDGE_BASE)
    query = "How do I prevent hallucinations in my LLM application?"

    print(f"\nQuery: {query}")

    # Get initial results
    initial_docs = retriever.invoke(query)
    print("\n📋 Before reranking:")
    for i, doc in enumerate(initial_docs, 1):
        print(f"   {i}. {doc.metadata.get('source', 'unknown')}: {doc.page_content[:60]}...")

    # Rerank
    print("\n🔄 Reranking with LLM...")
    reranked = rerank_results(query, initial_docs)

    print("\n📋 After reranking:")
    for i, (doc, score) in enumerate(reranked, 1):
        print(f"   {i}. [Score: {score:.1f}] {doc.metadata.get('source', 'unknown')}: {doc.page_content[:50]}...")


# ============================================================================
# Reflection Questions
# ============================================================================
"""
After completing the lab, answer these questions:

1. When would you prefer BM25 over semantic search?


2. What are the advantages and disadvantages of HyDE?
   - Advantages:
   - Disadvantages:


3. Why might hybrid search perform better than either method alone?


4. What are the trade-offs of reranking?
   - Benefits:
   - Costs:


5. How would you decide which retrieval method to use in production?


6. What additional retrieval techniques could you implement?


"""


# ============================================================================
# Tests
# ============================================================================

def test_lab():
    """Test the retrieval implementations"""
    print("\n🧪 Running tests...\n")

    # Test 1: Basic retriever setup
    vectorstore, retriever = setup_basic_retriever(KNOWLEDGE_BASE[:3])
    assert retriever is not None, "Retriever should be created"
    print("✅ Test 1: Basic retriever setup works")

    # Test 2: Basic semantic search
    result = basic_semantic_search("What is RAG?", retriever)
    assert len(result.documents) > 0, "Should retrieve documents"
    print("✅ Test 2: Basic semantic search works")

    # Test 3: BM25 search
    result = keyword_search_bm25("vector database", KNOWLEDGE_BASE)
    assert len(result.documents) > 0, "BM25 should retrieve documents"
    print("✅ Test 3: BM25 search works")

    # Test 4: Hybrid search
    result = hybrid_search("embeddings", KNOWLEDGE_BASE, vectorstore)
    assert len(result.documents) > 0, "Hybrid should retrieve documents"
    print("✅ Test 4: Hybrid search works")

    print("\n✅ All tests passed!")
    return True


if __name__ == "__main__":
    # Run tests first
    test_lab()

    # Then run main
    print("\n" + "=" * 60)
    main()
