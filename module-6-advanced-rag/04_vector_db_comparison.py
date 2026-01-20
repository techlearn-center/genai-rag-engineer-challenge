"""
Module 6.4: Vector Database Comparison
======================================

This module provides hands-on comparison of popular vector databases:
Pinecone, Weaviate, Qdrant, Milvus, and ChromaDB.

Learning Objectives:
- Understand trade-offs between vector databases
- Implement the same RAG pipeline across different DBs
- Learn when to use each database
- Benchmark performance and features

Prerequisites:
- Basic RAG pipeline (Module 1)
- pip install pinecone-client weaviate-client qdrant-client pymilvus chromadb
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
import time

# =============================================================================
# PART 1: VECTOR DATABASE LANDSCAPE
# =============================================================================

"""
VECTOR DATABASE COMPARISON
==========================

┌─────────────────────────────────────────────────────────────────────────────┐
│                    VECTOR DATABASE COMPARISON                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Database    │ Type      │ Best For           │ Key Features               │
│  ────────────────────────────────────────────────────────────────────────   │
│  ChromaDB    │ Embedded  │ Development, POC   │ Simple, local, Python-first│
│  Pinecone    │ Managed   │ Production, Scale  │ Fully managed, low latency │
│  Weaviate    │ Hybrid    │ Semantic search    │ GraphQL, hybrid search     │
│  Qdrant      │ Open      │ Filtering, perf    │ Rich filters, Rust-based   │
│  Milvus      │ Open      │ Large scale        │ GPU support, distributed   │
│  pgvector    │ Extension │ Existing Postgres  │ SQL interface, ACID        │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

QUICK DECISION GUIDE:
- Just starting / POC → ChromaDB
- Production + managed → Pinecone
- Need hybrid search → Weaviate or Qdrant
- Very large scale → Milvus
- Already using Postgres → pgvector
- Need rich filtering → Qdrant
"""


# =============================================================================
# PART 2: CHROMADB (EMBEDDED/LOCAL)
# =============================================================================

def chromadb_example():
    """
    ChromaDB: Best for development and small-scale production.
    """

    print("CHROMADB IMPLEMENTATION")
    print("=" * 60)

    chroma_code = """
import chromadb
from chromadb.utils import embedding_functions

class ChromaDBStore:
    \"\"\"
    ChromaDB vector store implementation.

    Pros:
    - Zero configuration, runs locally
    - Great for development/prototyping
    - Python-native, easy to use
    - Persistent or in-memory modes

    Cons:
    - Not designed for large scale (millions of vectors)
    - Limited distributed capabilities
    - Fewer advanced features
    \"\"\"

    def __init__(self, collection_name: str = "documents", persist_dir: str = None):
        # Initialize client
        if persist_dir:
            self.client = chromadb.PersistentClient(path=persist_dir)
        else:
            self.client = chromadb.Client()  # In-memory

        # Use OpenAI embeddings (or default)
        self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            model_name="text-embedding-3-small"
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}  # Distance metric
        )

    def add_documents(self, texts: List[str], metadatas: List[dict] = None, ids: List[str] = None):
        \"\"\"Add documents to collection.\"\"\"
        if ids is None:
            ids = [f"doc_{i}" for i in range(len(texts))]

        self.collection.add(
            documents=texts,
            metadatas=metadatas or [{}] * len(texts),
            ids=ids
        )
        return len(texts)

    def search(self, query: str, k: int = 5, filter: dict = None) -> List[dict]:
        \"\"\"Search for similar documents.\"\"\"
        results = self.collection.query(
            query_texts=[query],
            n_results=k,
            where=filter  # Metadata filtering
        )

        documents = []
        for i in range(len(results['documents'][0])):
            documents.append({
                'content': results['documents'][0][i],
                'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                'distance': results['distances'][0][i] if results['distances'] else None,
                'id': results['ids'][0][i]
            })
        return documents

    def delete(self, ids: List[str] = None, filter: dict = None):
        \"\"\"Delete documents.\"\"\"
        if ids:
            self.collection.delete(ids=ids)
        elif filter:
            self.collection.delete(where=filter)

    def count(self) -> int:
        \"\"\"Get document count.\"\"\"
        return self.collection.count()


# Usage
store = ChromaDBStore(collection_name="my_docs", persist_dir="./chroma_data")

# Add documents
store.add_documents(
    texts=["Python is great for ML", "JavaScript runs in browsers", "Rust is fast"],
    metadatas=[{"category": "ml"}, {"category": "web"}, {"category": "systems"}],
    ids=["doc1", "doc2", "doc3"]
)

# Search
results = store.search("machine learning programming", k=2)
for r in results:
    print(f"Score: {1-r['distance']:.3f} - {r['content']}")

# Search with filter
ml_results = store.search("programming", k=2, filter={"category": "ml"})
"""

    print(chroma_code)

    print("\nCHROMADB BEST PRACTICES:")
    print("  - Use persistent client for production")
    print("  - Set appropriate HNSW parameters for your data size")
    print("  - Use metadata filtering to reduce search space")
    print("  - Consider migrating to managed DB at scale")


# =============================================================================
# PART 3: PINECONE (MANAGED)
# =============================================================================

def pinecone_example():
    """
    Pinecone: Best for production-grade managed vector search.
    """

    print("\nPINECONE IMPLEMENTATION")
    print("=" * 60)

    pinecone_code = """
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
import hashlib

class PineconeStore:
    \"\"\"
    Pinecone vector store implementation.

    Pros:
    - Fully managed, highly available
    - Excellent performance at scale
    - Real-time index updates
    - Good metadata filtering

    Cons:
    - Costs money (usage-based)
    - Vendor lock-in
    - Need to manage embeddings separately
    \"\"\"

    def __init__(self, index_name: str, dimension: int = 1536):
        self.pc = Pinecone()  # Uses PINECONE_API_KEY env var
        self.openai = OpenAI()
        self.dimension = dimension

        # Create index if doesn't exist
        if index_name not in self.pc.list_indexes().names():
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )

        self.index = self.pc.Index(index_name)

    def _get_embedding(self, text: str) -> List[float]:
        \"\"\"Get embedding from OpenAI.\"\"\"
        response = self.openai.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def _generate_id(self, text: str) -> str:
        \"\"\"Generate deterministic ID from text.\"\"\"
        return hashlib.md5(text.encode()).hexdigest()

    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        \"\"\"Add documents with embeddings.\"\"\"
        vectors = []

        for i, text in enumerate(texts):
            embedding = self._get_embedding(text)
            metadata = metadatas[i] if metadatas else {}
            metadata['text'] = text  # Store original text

            vectors.append({
                'id': self._generate_id(text),
                'values': embedding,
                'metadata': metadata
            })

        # Upsert in batches
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i+batch_size]
            self.index.upsert(vectors=batch)

        return len(vectors)

    def search(self, query: str, k: int = 5, filter: dict = None) -> List[dict]:
        \"\"\"Search for similar documents.\"\"\"
        query_embedding = self._get_embedding(query)

        results = self.index.query(
            vector=query_embedding,
            top_k=k,
            filter=filter,
            include_metadata=True
        )

        documents = []
        for match in results.matches:
            documents.append({
                'content': match.metadata.get('text', ''),
                'metadata': {k: v for k, v in match.metadata.items() if k != 'text'},
                'score': match.score,
                'id': match.id
            })
        return documents

    def delete(self, ids: List[str] = None, filter: dict = None, delete_all: bool = False):
        \"\"\"Delete documents.\"\"\"
        if delete_all:
            self.index.delete(delete_all=True)
        elif ids:
            self.index.delete(ids=ids)
        elif filter:
            self.index.delete(filter=filter)

    def stats(self) -> dict:
        \"\"\"Get index statistics.\"\"\"
        return self.index.describe_index_stats()


# Usage
store = PineconeStore(index_name="my-rag-index")

# Add documents
store.add_documents(
    texts=[
        "Machine learning is a subset of AI",
        "Deep learning uses neural networks",
        "NLP processes human language"
    ],
    metadatas=[
        {"category": "ml", "year": 2024},
        {"category": "dl", "year": 2024},
        {"category": "nlp", "year": 2024}
    ]
)

# Search
results = store.search("artificial intelligence concepts", k=2)

# Search with metadata filter
ml_only = store.search(
    "learning algorithms",
    k=5,
    filter={"category": {"$eq": "ml"}}
)

# Pinecone filter syntax examples:
# {"category": {"$eq": "ml"}}           # Equals
# {"year": {"$gt": 2023}}               # Greater than
# {"category": {"$in": ["ml", "dl"]}}   # In list
# {"$and": [{"category": "ml"}, {"year": 2024}]}  # AND
"""

    print(pinecone_code)


# =============================================================================
# PART 4: QDRANT (OPEN SOURCE, RUST-BASED)
# =============================================================================

def qdrant_example():
    """
    Qdrant: Best for rich filtering and performance.
    """

    print("\nQDRANT IMPLEMENTATION")
    print("=" * 60)

    qdrant_code = """
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, Range
)
from openai import OpenAI
import uuid

class QdrantStore:
    \"\"\"
    Qdrant vector store implementation.

    Pros:
    - Excellent filtering capabilities
    - High performance (Rust-based)
    - Self-hosted or cloud options
    - Payload (metadata) indexing

    Cons:
    - More setup than ChromaDB
    - Smaller community than Pinecone
    \"\"\"

    def __init__(self, collection_name: str, url: str = "http://localhost:6333"):
        self.client = QdrantClient(url=url)
        self.openai = OpenAI()
        self.collection_name = collection_name
        self.dimension = 1536

        # Create collection if doesn't exist
        collections = self.client.get_collections().collections
        if collection_name not in [c.name for c in collections]:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.dimension,
                    distance=Distance.COSINE
                )
            )

    def _get_embedding(self, text: str) -> List[float]:
        response = self.openai.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        \"\"\"Add documents to collection.\"\"\"
        points = []

        for i, text in enumerate(texts):
            embedding = self._get_embedding(text)
            metadata = metadatas[i] if metadatas else {}
            metadata['text'] = text

            points.append(PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload=metadata
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        return len(points)

    def search(
        self,
        query: str,
        k: int = 5,
        filter: Filter = None,
        score_threshold: float = None
    ) -> List[dict]:
        \"\"\"Search with rich filtering.\"\"\"
        query_embedding = self._get_embedding(query)

        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=k,
            query_filter=filter,
            score_threshold=score_threshold
        )

        documents = []
        for result in results:
            documents.append({
                'content': result.payload.get('text', ''),
                'metadata': {k: v for k, v in result.payload.items() if k != 'text'},
                'score': result.score,
                'id': result.id
            })
        return documents

    def delete(self, ids: List[str] = None, filter: Filter = None):
        \"\"\"Delete documents.\"\"\"
        if ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=ids
            )
        elif filter:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=filter
            )


# Usage
store = QdrantStore(collection_name="my_docs")

# Add documents
store.add_documents(
    texts=["Doc about Python", "Doc about Java", "Doc about Rust"],
    metadatas=[
        {"language": "python", "difficulty": 1, "tags": ["beginner", "scripting"]},
        {"language": "java", "difficulty": 2, "tags": ["enterprise", "oop"]},
        {"language": "rust", "difficulty": 3, "tags": ["systems", "performance"]}
    ]
)

# Rich filtering examples
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

# Filter: difficulty > 1
filter_difficult = Filter(
    must=[
        FieldCondition(key="difficulty", range=Range(gt=1))
    ]
)

# Filter: language is "python" OR "rust"
filter_languages = Filter(
    should=[
        FieldCondition(key="language", match=MatchValue(value="python")),
        FieldCondition(key="language", match=MatchValue(value="rust"))
    ]
)

# Filter: has specific tag
filter_tags = Filter(
    must=[
        FieldCondition(key="tags", match=MatchValue(value="performance"))
    ]
)

results = store.search("systems programming", k=5, filter=filter_difficult)
"""

    print(qdrant_code)


# =============================================================================
# PART 5: WEAVIATE (HYBRID SEARCH)
# =============================================================================

def weaviate_example():
    """
    Weaviate: Best for hybrid search and semantic features.
    """

    print("\nWEAVIATE IMPLEMENTATION")
    print("=" * 60)

    weaviate_code = """
import weaviate
from weaviate.classes.init import Auth
from weaviate.classes.query import Filter, MetadataQuery
from weaviate.classes.config import Configure, Property, DataType

class WeaviateStore:
    \"\"\"
    Weaviate vector store implementation.

    Pros:
    - Built-in hybrid search (vector + BM25)
    - GraphQL API
    - Modules for various embeddings
    - Good for semantic search

    Cons:
    - More complex setup
    - Higher resource usage
    \"\"\"

    def __init__(self, collection_name: str, url: str = "http://localhost:8080"):
        self.client = weaviate.connect_to_local(host=url.replace("http://", "").replace(":8080", ""))
        self.collection_name = collection_name

        # Create collection if doesn't exist
        if not self.client.collections.exists(collection_name):
            self.client.collections.create(
                name=collection_name,
                vectorizer_config=Configure.Vectorizer.text2vec_openai(),  # Built-in OpenAI
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="category", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                ]
            )

        self.collection = self.client.collections.get(collection_name)

    def add_documents(self, texts: List[str], metadatas: List[dict] = None):
        \"\"\"Add documents (embeddings generated automatically).\"\"\"
        with self.collection.batch.dynamic() as batch:
            for i, text in enumerate(texts):
                metadata = metadatas[i] if metadatas else {}
                properties = {"text": text, **metadata}
                batch.add_object(properties=properties)

        return len(texts)

    def search_vector(self, query: str, k: int = 5, filter: Filter = None) -> List[dict]:
        \"\"\"Pure vector search.\"\"\"
        response = self.collection.query.near_text(
            query=query,
            limit=k,
            filters=filter,
            return_metadata=MetadataQuery(distance=True)
        )

        return self._format_results(response)

    def search_hybrid(self, query: str, k: int = 5, alpha: float = 0.5) -> List[dict]:
        \"\"\"
        Hybrid search combining vector and BM25.
        alpha: 0 = pure BM25, 1 = pure vector, 0.5 = balanced
        \"\"\"
        response = self.collection.query.hybrid(
            query=query,
            limit=k,
            alpha=alpha,
            return_metadata=MetadataQuery(score=True)
        )

        return self._format_results(response)

    def search_bm25(self, query: str, k: int = 5) -> List[dict]:
        \"\"\"Pure keyword (BM25) search.\"\"\"
        response = self.collection.query.bm25(
            query=query,
            limit=k,
            return_metadata=MetadataQuery(score=True)
        )

        return self._format_results(response)

    def _format_results(self, response) -> List[dict]:
        documents = []
        for obj in response.objects:
            documents.append({
                'content': obj.properties.get('text', ''),
                'metadata': {k: v for k, v in obj.properties.items() if k != 'text'},
                'score': getattr(obj.metadata, 'score', None) or getattr(obj.metadata, 'distance', None),
                'id': str(obj.uuid)
            })
        return documents

    def close(self):
        self.client.close()


# Usage
store = WeaviateStore(collection_name="MyDocs")

# Add documents
store.add_documents(
    texts=[
        "Machine learning algorithms learn from data",
        "Deep neural networks have multiple layers",
        "Natural language processing handles text"
    ],
    metadatas=[
        {"category": "ml"},
        {"category": "dl"},
        {"category": "nlp"}
    ]
)

# Vector search
vector_results = store.search_vector("AI techniques", k=3)

# Hybrid search (best of both worlds!)
hybrid_results = store.search_hybrid("neural network deep learning", k=3, alpha=0.7)

# BM25 keyword search
keyword_results = store.search_bm25("neural network", k=3)

store.close()
"""

    print(weaviate_code)


# =============================================================================
# PART 6: BENCHMARKING
# =============================================================================

def benchmark_comparison():
    """
    Benchmark different vector databases.
    """

    print("\nBENCHMARKING VECTOR DATABASES")
    print("=" * 60)

    benchmark_code = """
import time
from typing import List, Callable
import statistics

class VectorDBBenchmark:
    \"\"\"
    Benchmark vector database operations.
    \"\"\"

    def __init__(self):
        self.results = {}

    def benchmark_operation(
        self,
        name: str,
        operation: Callable,
        num_runs: int = 10
    ) -> dict:
        \"\"\"Run operation multiple times and collect stats.\"\"\"
        times = []

        for _ in range(num_runs):
            start = time.perf_counter()
            operation()
            elapsed = (time.perf_counter() - start) * 1000  # ms
            times.append(elapsed)

        stats = {
            "mean_ms": statistics.mean(times),
            "median_ms": statistics.median(times),
            "std_ms": statistics.stdev(times) if len(times) > 1 else 0,
            "min_ms": min(times),
            "max_ms": max(times)
        }

        self.results[name] = stats
        return stats

    def compare_search_latency(
        self,
        stores: dict,  # name -> store instance
        query: str,
        k: int = 5,
        num_runs: int = 10
    ):
        \"\"\"Compare search latency across stores.\"\"\"
        print(f"\\nSearch Latency Comparison (k={k}, {num_runs} runs)")
        print("-" * 60)

        for name, store in stores.items():
            stats = self.benchmark_operation(
                f"{name}_search",
                lambda: store.search(query, k=k),
                num_runs=num_runs
            )
            print(f"{name:15} | Mean: {stats['mean_ms']:7.2f}ms | "
                  f"P50: {stats['median_ms']:7.2f}ms | Std: {stats['std_ms']:6.2f}ms")

    def compare_insert_throughput(
        self,
        stores: dict,
        documents: List[str],
        metadatas: List[dict] = None
    ):
        \"\"\"Compare insert throughput.\"\"\"
        print(f"\\nInsert Throughput ({len(documents)} documents)")
        print("-" * 60)

        for name, store in stores.items():
            start = time.perf_counter()
            store.add_documents(documents, metadatas)
            elapsed = time.perf_counter() - start

            throughput = len(documents) / elapsed
            print(f"{name:15} | Time: {elapsed:.2f}s | "
                  f"Throughput: {throughput:.1f} docs/sec")

    def print_summary(self):
        \"\"\"Print benchmark summary.\"\"\"
        print("\\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)

        for name, stats in self.results.items():
            print(f"\\n{name}:")
            for metric, value in stats.items():
                print(f"  {metric}: {value:.2f}")


# Example benchmark
benchmark = VectorDBBenchmark()

# Initialize stores
stores = {
    "ChromaDB": ChromaDBStore("bench_chroma"),
    "Qdrant": QdrantStore("bench_qdrant"),
    # Add others as available
}

# Generate test data
test_docs = [f"This is test document number {i} about topic {i % 10}" for i in range(1000)]
test_metadata = [{"doc_id": i, "topic": i % 10} for i in range(1000)]

# Compare
benchmark.compare_insert_throughput(stores, test_docs, test_metadata)
benchmark.compare_search_latency(stores, "test document topic", k=10)
benchmark.print_summary()
"""

    print(benchmark_code)


# =============================================================================
# PART 7: DECISION GUIDE
# =============================================================================

def decision_guide():
    """
    Guide for choosing the right vector database.
    """

    print("\nVECTOR DATABASE DECISION GUIDE")
    print("=" * 60)

    guide = """
DECISION FLOWCHART:

1. What's your scale?
   │
   ├─ < 100K vectors → ChromaDB (simple, local)
   │
   ├─ 100K - 10M vectors
   │   │
   │   ├─ Want managed? → Pinecone
   │   └─ Self-host OK? → Qdrant or Weaviate
   │
   └─ > 10M vectors → Milvus or Pinecone Enterprise


2. What features do you need?

   Need hybrid search (vector + keyword)?
   → Weaviate or Qdrant

   Need rich metadata filtering?
   → Qdrant (best) or Pinecone

   Need to minimize costs?
   → Qdrant (self-hosted) or ChromaDB

   Need zero ops?
   → Pinecone (fully managed)

   Already using Postgres?
   → pgvector


3. Performance requirements?

   Ultra-low latency (<10ms)?
   → Pinecone or Qdrant

   GPU acceleration?
   → Milvus

   Memory constrained?
   → Qdrant (efficient) or Milvus (disk-based)


RECOMMENDATIONS BY USE CASE:
─────────────────────────────

POC / Development:
→ ChromaDB
  Simple, no setup, great DX

Small Production App:
→ Pinecone Starter or Qdrant Cloud
  Managed, affordable, reliable

Enterprise / High Scale:
→ Pinecone or Milvus
  Proven at scale, good support

Privacy / On-Premise:
→ Qdrant or Weaviate (self-hosted)
  Full control, no data leaving

Existing Postgres Stack:
→ pgvector
  SQL interface, familiar tooling

Need Hybrid Search:
→ Weaviate
  Best built-in hybrid capabilities
"""

    print(guide)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 6.4: VECTOR DATABASE COMPARISON")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: ChromaDB")
    print("=" * 70)
    chromadb_example()

    print("\n" + "=" * 70)
    print("PART 2: Pinecone")
    print("=" * 70)
    pinecone_example()

    print("\n" + "=" * 70)
    print("PART 3: Qdrant")
    print("=" * 70)
    qdrant_example()

    print("\n" + "=" * 70)
    print("PART 4: Weaviate")
    print("=" * 70)
    weaviate_example()

    print("\n" + "=" * 70)
    print("PART 5: Benchmarking")
    print("=" * 70)
    benchmark_comparison()

    print("\n" + "=" * 70)
    print("PART 6: Decision Guide")
    print("=" * 70)
    decision_guide()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. START SIMPLE: ChromaDB for development/POC

    2. PRODUCTION CHOICES:
       - Managed & zero-ops → Pinecone
       - Self-hosted + features → Qdrant
       - Hybrid search focus → Weaviate
       - Massive scale → Milvus

    3. ALL SUPPORT:
       - Cosine/Euclidean/Dot product similarity
       - Metadata filtering
       - Batch operations
       - Python clients

    4. KEY DIFFERENTIATORS:
       - Qdrant: Best filtering, Rust performance
       - Weaviate: Best hybrid search
       - Pinecone: Best managed experience
       - Milvus: Best for very large scale

    5. MIGRATION: APIs are similar, migration is feasible
       - Abstract your vector store interface
       - Test thoroughly before switching

    NEXT: Module 6.5 - LlamaIndex Deep Dive
    """)
