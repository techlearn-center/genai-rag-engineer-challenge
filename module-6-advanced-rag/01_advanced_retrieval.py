"""
Module 6.1: Advanced Retrieval Techniques
=========================================

This module covers advanced retrieval strategies that go beyond basic
similarity search to improve RAG quality significantly.

Learning Objectives:
- Implement HyDE (Hypothetical Document Embedding)
- Use query expansion and transformation
- Implement parent-document retrieval
- Apply reranking for better precision
- Combine multiple retrieval strategies

Prerequisites:
- Basic RAG pipeline (Module 1)
- pip install langchain langchain-openai chromadb cohere sentence-transformers
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass

# =============================================================================
# PART 1: THE RETRIEVAL PROBLEM
# =============================================================================

"""
WHY BASIC RETRIEVAL ISN'T ENOUGH
================================

Basic semantic search has limitations:

1. QUERY-DOCUMENT MISMATCH
   - User queries are questions
   - Documents are statements
   - Embedding spaces may not align well

2. VOCABULARY GAP
   - User: "How do I fix the login issue?"
   - Doc: "Authentication troubleshooting guide"
   - Same topic, different words

3. CONTEXT LOSS
   - Small chunks lose surrounding context
   - Answer might span multiple chunks
   - Parent document relationships lost

4. PRECISION vs RECALL TRADEOFF
   - More results = more noise
   - Fewer results = might miss answer

┌─────────────────────────────────────────────────────────────────────────────┐
│                    ADVANCED RETRIEVAL TECHNIQUES                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Problem                     │  Solution                                    │
│  ────────────────────────────────────────────────────────────────────────   │
│  Query-document mismatch     │  HyDE, Query Transformation                 │
│  Vocabulary gap              │  Query Expansion, Hybrid Search             │
│  Context loss                │  Parent Document Retrieval                  │
│  Precision issues            │  Reranking                                  │
│  Single strategy limits      │  Ensemble/Fusion Methods                    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""


# =============================================================================
# PART 2: HyDE (Hypothetical Document Embedding)
# =============================================================================

"""
HyDE: HYPOTHETICAL DOCUMENT EMBEDDING
=====================================

Instead of embedding the QUESTION, generate a hypothetical ANSWER
and embed that. The hypothetical answer is closer to actual documents
in embedding space.

Process:
1. User asks: "What is RAG?"
2. LLM generates hypothetical answer: "RAG (Retrieval-Augmented Generation)
   is a technique that combines information retrieval with..."
3. Embed the hypothetical answer
4. Search for similar documents
5. Use retrieved docs to generate real answer

Why it works:
- Hypothetical answers look like documents
- Better embedding alignment
- Captures more relevant terminology
"""

def hyde_implementation():
    """
    Implement HyDE retrieval.
    """

    print("HyDE (HYPOTHETICAL DOCUMENT EMBEDDING)")
    print("=" * 60)

    hyde_code = """
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma

class HyDERetriever:
    \"\"\"
    Hypothetical Document Embedding retriever.

    Instead of embedding the query directly, we first generate
    a hypothetical answer and embed that.
    \"\"\"

    def __init__(
        self,
        vectorstore: Chroma,
        llm: ChatOpenAI = None,
        k: int = 5
    ):
        self.vectorstore = vectorstore
        self.llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.k = k

        # Prompt to generate hypothetical document
        self.hyde_prompt = ChatPromptTemplate.from_template(\"\"\"
You are an expert assistant. Given a question, write a detailed
paragraph that would directly answer this question as if it were
from an authoritative document or textbook.

Question: {question}

Write a detailed, factual paragraph answering this question:
\"\"\")

        self.hyde_chain = self.hyde_prompt | self.llm | StrOutputParser()

    def retrieve(self, query: str) -> list:
        \"\"\"
        Retrieve documents using HyDE.

        1. Generate hypothetical document
        2. Embed hypothetical document
        3. Search for similar real documents
        \"\"\"
        # Step 1: Generate hypothetical answer
        hypothetical_doc = self.hyde_chain.invoke({"question": query})
        print(f"[HyDE] Hypothetical document:\\n{hypothetical_doc[:200]}...")

        # Step 2 & 3: Embed hypothetical doc and search
        # The vectorstore handles embedding internally
        results = self.vectorstore.similarity_search(
            hypothetical_doc,
            k=self.k
        )

        return results

    def retrieve_with_scores(self, query: str) -> list:
        \"\"\"Retrieve with similarity scores.\"\"\"
        hypothetical_doc = self.hyde_chain.invoke({"question": query})

        results = self.vectorstore.similarity_search_with_score(
            hypothetical_doc,
            k=self.k
        )

        return results

# Usage
embeddings = OpenAIEmbeddings()
vectorstore = Chroma(embedding_function=embeddings)

hyde_retriever = HyDERetriever(vectorstore=vectorstore, k=5)

# Original query
query = "How do I implement authentication in FastAPI?"

# HyDE retrieval - generates hypothetical answer first
docs = hyde_retriever.retrieve(query)

# The hypothetical doc might be:
# "Authentication in FastAPI is typically implemented using OAuth2
#  with JWT tokens. You can use FastAPI's security utilities..."
# This embeds better than the question itself!
"""

    print(hyde_code)

    print("\nWHEN TO USE HyDE:")
    print("  ✓ Technical Q&A where questions differ from doc style")
    print("  ✓ When basic search returns irrelevant results")
    print("  ✓ Complex questions that need interpretation")
    print("  ✗ Simple factual lookups (overkill)")
    print("  ✗ When latency is critical (adds LLM call)")


# =============================================================================
# PART 3: QUERY TRANSFORMATION
# =============================================================================

def query_transformation():
    """
    Transform queries for better retrieval.
    """

    print("\nQUERY TRANSFORMATION TECHNIQUES")
    print("=" * 60)

    transform_code = """
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import json

class QueryTransformer:
    \"\"\"
    Transform user queries to improve retrieval.
    \"\"\"

    def __init__(self, llm: ChatOpenAI = None):
        self.llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def expand_query(self, query: str) -> list:
        \"\"\"
        Generate multiple query variations.

        Example:
        Input: "How to fix memory leak?"
        Output: [
            "How to fix memory leak?",
            "memory leak debugging techniques",
            "troubleshoot high memory usage",
            "resolve memory not being freed"
        ]
        \"\"\"
        prompt = ChatPromptTemplate.from_template(\"\"\"
Generate 3 alternative versions of this search query.
Each should capture the same intent but use different words.
Return as JSON array.

Original query: {query}

Alternative queries (JSON array):
\"\"\")

        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"query": query})

        try:
            alternatives = json.loads(result)
        except:
            alternatives = []

        return [query] + alternatives

    def decompose_query(self, query: str) -> list:
        \"\"\"
        Break complex query into sub-questions.

        Example:
        Input: "Compare Python and JavaScript for web development"
        Output: [
            "What are Python's strengths for web development?",
            "What are JavaScript's strengths for web development?",
            "What are the key differences between Python and JavaScript?"
        ]
        \"\"\"
        prompt = ChatPromptTemplate.from_template(\"\"\"
Break this complex question into 2-4 simpler sub-questions
that together would help answer the original question.
Return as JSON array.

Complex question: {query}

Sub-questions (JSON array):
\"\"\")

        chain = prompt | self.llm | StrOutputParser()
        result = chain.invoke({"query": query})

        try:
            sub_questions = json.loads(result)
        except:
            sub_questions = [query]

        return sub_questions

    def step_back_query(self, query: str) -> str:
        \"\"\"
        Generate a more general "step-back" question.

        Example:
        Input: "Why does my Python list.append() not work in a loop?"
        Output: "How does Python handle mutable objects in loops?"
        \"\"\"
        prompt = ChatPromptTemplate.from_template(\"\"\"
Given this specific question, generate a more general "step-back" question
that would provide useful background context.

Specific question: {query}

Step-back question:
\"\"\")

        chain = prompt | self.llm | StrOutputParser()
        return chain.invoke({"query": query})


class MultiQueryRetriever:
    \"\"\"
    Retrieve using multiple query variations.
    \"\"\"

    def __init__(self, vectorstore, transformer: QueryTransformer):
        self.vectorstore = vectorstore
        self.transformer = transformer

    def retrieve(self, query: str, k: int = 5) -> list:
        \"\"\"
        1. Generate query variations
        2. Retrieve for each variation
        3. Merge and deduplicate results
        \"\"\"
        # Generate variations
        queries = self.transformer.expand_query(query)
        print(f"[MultiQuery] Searching with {len(queries)} queries")

        # Retrieve for each
        all_docs = []
        seen_content = set()

        for q in queries:
            docs = self.vectorstore.similarity_search(q, k=k)
            for doc in docs:
                # Deduplicate by content
                content_hash = hash(doc.page_content)
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    all_docs.append(doc)

        # Return top k unique docs
        return all_docs[:k]

# Usage
transformer = QueryTransformer()
retriever = MultiQueryRetriever(vectorstore, transformer)

query = "How to optimize database queries?"
expanded = transformer.expand_query(query)
# ["How to optimize database queries?",
#  "improve SQL query performance",
#  "database query optimization techniques",
#  "speed up slow database queries"]

docs = retriever.retrieve(query)
"""

    print(transform_code)


# =============================================================================
# PART 4: PARENT DOCUMENT RETRIEVAL
# =============================================================================

def parent_document_retrieval():
    """
    Retrieve parent documents for better context.
    """

    print("\nPARENT DOCUMENT RETRIEVAL")
    print("=" * 60)

    parent_code = """
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

class ParentDocRetriever:
    \"\"\"
    Search with small chunks, return large parent chunks.

    Problem: Small chunks for precise search, but lose context
    Solution: Store both small (child) and large (parent) chunks

    Process:
    1. Split docs into large "parent" chunks (e.g., 2000 chars)
    2. Split parents into small "child" chunks (e.g., 400 chars)
    3. Embed and search children
    4. Return parent chunks for context

    ┌─────────────────────────────────────────────────────────────────┐
    │  Original Document                                              │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │                    Parent Chunk 1                        │   │
    │  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐     │   │
    │  │  │ Child 1 │  │ Child 2 │  │ Child 3 │  │ Child 4 │     │   │
    │  │  └─────────┘  └─────────┘  └─────────┘  └─────────┘     │   │
    │  └─────────────────────────────────────────────────────────┘    │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │                    Parent Chunk 2                        │   │
    │  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐     │   │
    │  │  │ Child 5 │  │ Child 6 │  │ Child 7 │  │ Child 8 │     │   │
    │  │  └─────────┘  └─────────┘  └─────────┘  └─────────┘     │   │
    │  └─────────────────────────────────────────────────────────┘    │
    └─────────────────────────────────────────────────────────────────┘

    Search matches Child 3 → Returns Parent Chunk 1 (full context)
    \"\"\"

    def __init__(self, embedding_model=None):
        self.embeddings = embedding_model or OpenAIEmbeddings()

        # Small chunks for precise search
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50
        )

        # Large chunks for context
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,
            chunk_overlap=200
        )

        # Vector store for child chunks
        self.vectorstore = Chroma(embedding_function=self.embeddings)

        # Document store for parent chunks
        self.docstore = InMemoryStore()

        # The retriever
        self.retriever = ParentDocumentRetriever(
            vectorstore=self.vectorstore,
            docstore=self.docstore,
            child_splitter=self.child_splitter,
            parent_splitter=self.parent_splitter,
        )

    def add_documents(self, documents: list):
        \"\"\"Add documents to the retriever.\"\"\"
        self.retriever.add_documents(documents)

    def retrieve(self, query: str, k: int = 3) -> list:
        \"\"\"
        Search children, return parents.
        \"\"\"
        return self.retriever.invoke(query)

# Alternative: Manual implementation for more control
class ManualParentDocRetriever:
    \"\"\"
    Manual parent document retrieval with more control.
    \"\"\"

    def __init__(self, embeddings):
        self.embeddings = embeddings

        # Store parent chunks with IDs
        self.parent_chunks = {}  # parent_id -> content

        # Vector store maps child chunks to parent IDs
        self.vectorstore = Chroma(
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, documents: list, parent_chunk_size=2000, child_chunk_size=400):
        import uuid

        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size, chunk_overlap=200
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size, chunk_overlap=50
        )

        all_child_chunks = []

        for doc in documents:
            # Split into parents
            parents = parent_splitter.split_documents([doc])

            for parent in parents:
                parent_id = str(uuid.uuid4())
                self.parent_chunks[parent_id] = parent.page_content

                # Split parent into children
                children = child_splitter.split_documents([parent])

                for child in children:
                    # Add parent_id to metadata
                    child.metadata["parent_id"] = parent_id
                    all_child_chunks.append(child)

        # Add all children to vectorstore
        self.vectorstore.add_documents(all_child_chunks)

    def retrieve(self, query: str, k: int = 3) -> list:
        \"\"\"Search children, return unique parents.\"\"\"
        # Search children
        children = self.vectorstore.similarity_search(query, k=k*2)

        # Get unique parents
        seen_parents = set()
        parents = []

        for child in children:
            parent_id = child.metadata.get("parent_id")
            if parent_id and parent_id not in seen_parents:
                seen_parents.add(parent_id)
                parent_content = self.parent_chunks[parent_id]
                parents.append(parent_content)

                if len(parents) >= k:
                    break

        return parents

# Usage
retriever = ParentDocRetriever()
retriever.add_documents(documents)

# Search finds small relevant chunk
# Returns larger parent chunk with full context
results = retriever.retrieve("How does authentication work?")
"""

    print(parent_code)


# =============================================================================
# PART 5: RERANKING
# =============================================================================

def reranking_implementation():
    """
    Implement reranking for better precision.
    """

    print("\nRERANKING FOR BETTER PRECISION")
    print("=" * 60)

    rerank_code = """
from typing import List, Tuple
import cohere

class CohereReranker:
    \"\"\"
    Rerank retrieved documents using Cohere's reranking model.

    Process:
    1. Initial retrieval: Get top-K docs (fast, recall-focused)
    2. Reranking: Score relevance of each doc (slower, precision-focused)
    3. Return top-N reranked docs

    Why reranking helps:
    - Embedding search optimizes for similarity, not relevance
    - Reranking models are trained specifically for relevance
    - Can use cross-encoder models that see query+doc together
    \"\"\"

    def __init__(self, api_key: str = None):
        self.client = cohere.Client(api_key or os.environ["COHERE_API_KEY"])

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        \"\"\"
        Rerank documents by relevance to query.

        Args:
            query: User query
            documents: List of document texts
            top_n: Number of results to return

        Returns:
            List of (document, score) tuples
        \"\"\"
        results = self.client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=documents,
            top_n=top_n
        )

        return [
            (documents[r.index], r.relevance_score)
            for r in results.results
        ]


class CrossEncoderReranker:
    \"\"\"
    Rerank using a local cross-encoder model.

    Cross-encoders see query and document together, allowing
    better relevance judgments than bi-encoders (embeddings).

    Bi-encoder: embed(query), embed(doc), compare
    Cross-encoder: model(query + doc) → relevance score
    \"\"\"

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        \"\"\"Rerank using cross-encoder.\"\"\"
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Sort by score
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)

        return doc_scores[:top_n]


class RetrieveAndRerank:
    \"\"\"
    Complete retrieve-and-rerank pipeline.
    \"\"\"

    def __init__(self, vectorstore, reranker, initial_k: int = 20, final_k: int = 5):
        self.vectorstore = vectorstore
        self.reranker = reranker
        self.initial_k = initial_k
        self.final_k = final_k

    def retrieve(self, query: str) -> list:
        \"\"\"
        1. Retrieve more docs than needed (recall-focused)
        2. Rerank to get most relevant (precision-focused)
        \"\"\"
        # Step 1: Initial retrieval (fast, get many)
        initial_docs = self.vectorstore.similarity_search(query, k=self.initial_k)

        # Extract text
        doc_texts = [doc.page_content for doc in initial_docs]

        # Step 2: Rerank (slower, more accurate)
        reranked = self.reranker.rerank(query, doc_texts, top_n=self.final_k)

        print(f"[Rerank] Initial: {len(initial_docs)}, Final: {len(reranked)}")
        for i, (text, score) in enumerate(reranked):
            print(f"  {i+1}. Score: {score:.3f} - {text[:50]}...")

        return [text for text, score in reranked]


# Usage
reranker = CohereReranker()
# Or use local model:
# reranker = CrossEncoderReranker()

pipeline = RetrieveAndRerank(
    vectorstore=vectorstore,
    reranker=reranker,
    initial_k=20,  # Get 20 candidates
    final_k=5      # Return top 5 after reranking
)

results = pipeline.retrieve("How to implement JWT authentication?")
"""

    print(rerank_code)

    print("\nWHEN TO USE RERANKING:")
    print("  ✓ When precision is more important than latency")
    print("  ✓ High-stakes applications (legal, medical)")
    print("  ✓ When embedding search returns noisy results")
    print("  ✗ Real-time applications requiring <100ms")
    print("  ✗ Very high query volume (cost concerns)")


# =============================================================================
# PART 6: HYBRID SEARCH
# =============================================================================

def hybrid_search():
    """
    Combine dense and sparse retrieval.
    """

    print("\nHYBRID SEARCH (DENSE + SPARSE)")
    print("=" * 60)

    hybrid_code = """
from rank_bm25 import BM25Okapi
import numpy as np
from typing import List, Tuple

class HybridRetriever:
    \"\"\"
    Combine semantic search (dense) with keyword search (sparse).

    Dense (Embeddings):
    - Good at semantic similarity
    - "car" matches "automobile"
    - May miss exact keyword matches

    Sparse (BM25/TF-IDF):
    - Good at exact matching
    - "error code 500" matches exactly
    - May miss semantic relationships

    Hybrid: Best of both worlds!
    \"\"\"

    def __init__(self, vectorstore, documents: List[str], alpha: float = 0.5):
        \"\"\"
        Args:
            vectorstore: Vector store for dense retrieval
            documents: List of document texts for BM25
            alpha: Weight for dense scores (1-alpha for sparse)
        \"\"\"
        self.vectorstore = vectorstore
        self.documents = documents
        self.alpha = alpha

        # Build BM25 index
        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        \"\"\"Normalize scores to 0-1 range.\"\"\"
        if len(scores) == 0:
            return scores
        min_s, max_s = scores.min(), scores.max()
        if max_s - min_s == 0:
            return np.zeros_like(scores)
        return (scores - min_s) / (max_s - min_s)

    def retrieve(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        \"\"\"
        Hybrid retrieval combining dense and sparse scores.
        \"\"\"
        # Dense retrieval
        dense_results = self.vectorstore.similarity_search_with_score(query, k=len(self.documents))
        dense_scores = {doc.page_content: score for doc, score in dense_results}

        # Sparse retrieval (BM25)
        tokenized_query = query.lower().split()
        sparse_scores = self.bm25.get_scores(tokenized_query)

        # Combine scores
        combined = []
        for i, doc in enumerate(self.documents):
            dense_score = dense_scores.get(doc, 0)
            sparse_score = sparse_scores[i]

            # Normalize
            # Note: In practice, normalize across all docs
            combined_score = self.alpha * dense_score + (1 - self.alpha) * sparse_score
            combined.append((doc, combined_score))

        # Sort by combined score
        combined.sort(key=lambda x: x[1], reverse=True)

        return combined[:k]


class RRFHybridRetriever:
    \"\"\"
    Reciprocal Rank Fusion (RRF) for combining rankings.

    RRF doesn't need score normalization - just ranks!
    Score = sum(1 / (k + rank)) for each retriever

    More robust than score combination.
    \"\"\"

    def __init__(self, vectorstore, documents: List[str], k: int = 60):
        self.vectorstore = vectorstore
        self.documents = documents
        self.k = k  # RRF parameter (typically 60)

        tokenized_docs = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        # Get rankings from both methods
        # Dense
        dense_results = self.vectorstore.similarity_search_with_score(query, k=100)
        dense_ranking = {doc.page_content: rank for rank, (doc, _) in enumerate(dense_results)}

        # Sparse
        tokenized_query = query.lower().split()
        sparse_scores = self.bm25.get_scores(tokenized_query)
        sparse_ranking = {
            self.documents[i]: rank
            for rank, i in enumerate(np.argsort(sparse_scores)[::-1])
        }

        # Compute RRF scores
        all_docs = set(dense_ranking.keys()) | set(sparse_ranking.keys())
        rrf_scores = {}

        for doc in all_docs:
            dense_rank = dense_ranking.get(doc, 1000)  # Default to low rank
            sparse_rank = sparse_ranking.get(doc, 1000)

            rrf_score = (
                1 / (self.k + dense_rank) +
                1 / (self.k + sparse_rank)
            )
            rrf_scores[doc] = rrf_score

        # Sort by RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_docs[:top_k]


# Usage
retriever = RRFHybridRetriever(vectorstore, documents)

# Will match both:
# - Semantic: "authentication" matches "login system"
# - Keyword: "error 401" matches exactly
results = retriever.retrieve("authentication error 401")
"""

    print(hybrid_code)


# =============================================================================
# PART 7: ENSEMBLE RETRIEVER
# =============================================================================

def ensemble_retriever():
    """
    Combine multiple retrieval strategies.
    """

    print("\nENSEMBLE RETRIEVER")
    print("=" * 60)

    ensemble_code = """
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma

class AdvancedEnsembleRetriever:
    \"\"\"
    Combine multiple retrieval strategies with configurable weights.

    Strategies:
    1. Dense (embedding-based)
    2. Sparse (BM25)
    3. HyDE
    4. Multi-query

    Can also add:
    - Parent document retrieval
    - Metadata filtering
    - Temporal relevance
    \"\"\"

    def __init__(self, vectorstore, documents: list):
        self.vectorstore = vectorstore
        self.documents = documents

        # Initialize retrievers
        self.dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
        self.bm25_retriever = BM25Retriever.from_documents(documents, k=10)

        # LangChain's EnsembleRetriever
        self.ensemble = EnsembleRetriever(
            retrievers=[self.dense_retriever, self.bm25_retriever],
            weights=[0.5, 0.5]  # Equal weights
        )

    def retrieve(self, query: str, k: int = 5) -> list:
        \"\"\"Get ensemble results.\"\"\"
        results = self.ensemble.invoke(query)
        return results[:k]

    def retrieve_with_strategy(
        self,
        query: str,
        strategy: str = "ensemble",
        k: int = 5
    ) -> list:
        \"\"\"
        Retrieve with specific strategy for comparison.
        \"\"\"
        if strategy == "dense":
            return self.dense_retriever.invoke(query)[:k]
        elif strategy == "sparse":
            return self.bm25_retriever.invoke(query)[:k]
        elif strategy == "ensemble":
            return self.ensemble.invoke(query)[:k]
        else:
            raise ValueError(f"Unknown strategy: {strategy}")


# Compare strategies
retriever = AdvancedEnsembleRetriever(vectorstore, documents)

query = "How to handle JWT token expiration error?"

print("Dense retrieval:")
dense_results = retriever.retrieve_with_strategy(query, "dense")
for doc in dense_results[:3]:
    print(f"  - {doc.page_content[:50]}...")

print("\\nSparse retrieval:")
sparse_results = retriever.retrieve_with_strategy(query, "sparse")
for doc in sparse_results[:3]:
    print(f"  - {doc.page_content[:50]}...")

print("\\nEnsemble retrieval:")
ensemble_results = retriever.retrieve_with_strategy(query, "ensemble")
for doc in ensemble_results[:3]:
    print(f"  - {doc.page_content[:50]}...")
"""

    print(ensemble_code)


# =============================================================================
# PART 8: PUTTING IT ALL TOGETHER
# =============================================================================

def complete_advanced_retriever():
    """
    Complete advanced retrieval pipeline.
    """

    print("\nCOMPLETE ADVANCED RETRIEVAL PIPELINE")
    print("=" * 60)

    complete_code = """
from typing import List, Optional
from dataclasses import dataclass
from enum import Enum

class RetrievalStrategy(Enum):
    DENSE = "dense"
    HYDE = "hyde"
    MULTI_QUERY = "multi_query"
    HYBRID = "hybrid"
    PARENT_DOC = "parent_doc"

@dataclass
class RetrievalConfig:
    strategy: RetrievalStrategy = RetrievalStrategy.DENSE
    initial_k: int = 20
    final_k: int = 5
    use_reranking: bool = True
    rerank_model: str = "cohere"  # or "cross-encoder"

class AdvancedRAGRetriever:
    \"\"\"
    Production-ready advanced retrieval with configurable strategies.
    \"\"\"

    def __init__(
        self,
        vectorstore,
        documents: List,
        config: RetrievalConfig = None
    ):
        self.vectorstore = vectorstore
        self.documents = documents
        self.config = config or RetrievalConfig()

        # Initialize components based on config
        self._init_components()

    def _init_components(self):
        # Query transformer for multi-query and HyDE
        self.query_transformer = QueryTransformer()

        # Reranker
        if self.config.use_reranking:
            if self.config.rerank_model == "cohere":
                self.reranker = CohereReranker()
            else:
                self.reranker = CrossEncoderReranker()

        # Hybrid search components
        if self.config.strategy == RetrievalStrategy.HYBRID:
            self.hybrid = HybridRetriever(
                self.vectorstore,
                [d.page_content for d in self.documents]
            )

    def retrieve(self, query: str) -> List:
        \"\"\"
        Main retrieval method using configured strategy.
        \"\"\"
        # Step 1: Apply strategy-specific retrieval
        if self.config.strategy == RetrievalStrategy.DENSE:
            docs = self._dense_retrieve(query)

        elif self.config.strategy == RetrievalStrategy.HYDE:
            docs = self._hyde_retrieve(query)

        elif self.config.strategy == RetrievalStrategy.MULTI_QUERY:
            docs = self._multi_query_retrieve(query)

        elif self.config.strategy == RetrievalStrategy.HYBRID:
            docs = self._hybrid_retrieve(query)

        elif self.config.strategy == RetrievalStrategy.PARENT_DOC:
            docs = self._parent_doc_retrieve(query)

        # Step 2: Rerank if enabled
        if self.config.use_reranking and len(docs) > self.config.final_k:
            docs = self._rerank(query, docs)

        return docs[:self.config.final_k]

    def _dense_retrieve(self, query: str) -> List:
        return self.vectorstore.similarity_search(query, k=self.config.initial_k)

    def _hyde_retrieve(self, query: str) -> List:
        # Generate hypothetical answer
        hypothetical = self.query_transformer.generate_hypothetical(query)
        return self.vectorstore.similarity_search(hypothetical, k=self.config.initial_k)

    def _multi_query_retrieve(self, query: str) -> List:
        queries = self.query_transformer.expand_query(query)
        all_docs = []
        seen = set()

        for q in queries:
            docs = self.vectorstore.similarity_search(q, k=self.config.initial_k // len(queries))
            for doc in docs:
                if doc.page_content not in seen:
                    seen.add(doc.page_content)
                    all_docs.append(doc)

        return all_docs

    def _hybrid_retrieve(self, query: str) -> List:
        results = self.hybrid.retrieve(query, k=self.config.initial_k)
        # Convert to document format
        return [doc for doc, score in results]

    def _parent_doc_retrieve(self, query: str) -> List:
        return self.parent_retriever.retrieve(query)

    def _rerank(self, query: str, docs: List) -> List:
        doc_texts = [d.page_content for d in docs]
        reranked = self.reranker.rerank(query, doc_texts, top_n=self.config.final_k)
        # Reorder original docs based on reranking
        text_to_doc = {d.page_content: d for d in docs}
        return [text_to_doc[text] for text, score in reranked]


# Usage example
config = RetrievalConfig(
    strategy=RetrievalStrategy.HYBRID,
    initial_k=20,
    final_k=5,
    use_reranking=True,
    rerank_model="cross-encoder"
)

retriever = AdvancedRAGRetriever(vectorstore, documents, config)
results = retriever.retrieve("How to implement rate limiting in FastAPI?")
"""

    print(complete_code)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 6.1: ADVANCED RETRIEVAL TECHNIQUES")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: HyDE Implementation")
    print("=" * 70)
    hyde_implementation()

    print("\n" + "=" * 70)
    print("PART 2: Query Transformation")
    print("=" * 70)
    query_transformation()

    print("\n" + "=" * 70)
    print("PART 3: Parent Document Retrieval")
    print("=" * 70)
    parent_document_retrieval()

    print("\n" + "=" * 70)
    print("PART 4: Reranking")
    print("=" * 70)
    reranking_implementation()

    print("\n" + "=" * 70)
    print("PART 5: Hybrid Search")
    print("=" * 70)
    hybrid_search()

    print("\n" + "=" * 70)
    print("PART 6: Ensemble Retriever")
    print("=" * 70)
    ensemble_retriever()

    print("\n" + "=" * 70)
    print("PART 7: Complete Pipeline")
    print("=" * 70)
    complete_advanced_retriever()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. HyDE: Generate hypothetical answer, embed that instead of query
       - Best for technical Q&A with query-document mismatch

    2. Query Transformation: Expand, decompose, or step-back
       - Improves recall by searching multiple variations

    3. Parent Document Retrieval: Search small, return large
       - Best when context matters but precision is needed

    4. Reranking: Two-stage retrieval for better precision
       - Cohere API or local cross-encoder models
       - Adds latency but significantly improves relevance

    5. Hybrid Search: Combine dense (semantic) + sparse (keyword)
       - RRF is robust for combining rankings
       - Best for queries with both semantic and exact match needs

    6. Ensemble: Combine multiple strategies
       - Configure weights based on your use case
       - Test and measure to find optimal combination

    NEXT: Module 6.2 - Graph RAG
    """)
