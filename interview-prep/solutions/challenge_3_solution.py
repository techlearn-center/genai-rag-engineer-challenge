"""
Challenge 3 Solution: Evaluate Retrieval Quality
================================================

Task: Create an evaluation framework for a RAG system.

Requirements:
1. Generate test queries and expected documents
2. Measure Recall@K
3. Measure MRR (Mean Reciprocal Rank)
4. Compare two embedding models

Time: 30 minutes
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

# ============================================
# PART 1: Evaluation Data Structure
# ============================================

@dataclass
class RetrievalTestCase:
    """A single test case for retrieval evaluation."""
    query: str
    relevant_doc_ids: List[str]  # IDs of documents that should be retrieved

@dataclass
class RetrievalResult:
    """Result of a retrieval operation."""
    query: str
    retrieved_doc_ids: List[str]  # IDs of retrieved documents, in rank order
    scores: Optional[List[float]] = None  # Similarity scores

# ============================================
# PART 2: Evaluation Metrics
# ============================================

class RetrievalEvaluator:
    """Evaluate retrieval quality with standard IR metrics."""

    @staticmethod
    def recall_at_k(relevant: List[str], retrieved: List[str], k: int) -> float:
        """
        Calculate Recall@K.

        Recall@K = (# of relevant docs in top K) / (total # of relevant docs)

        Args:
            relevant: List of relevant document IDs
            retrieved: List of retrieved document IDs (in rank order)
            k: Number of top results to consider

        Returns:
            Recall@K score (0.0 to 1.0)
        """
        if not relevant:
            return 0.0

        top_k = set(retrieved[:k])
        relevant_set = set(relevant)

        retrieved_relevant = len(top_k & relevant_set)
        return retrieved_relevant / len(relevant_set)

    @staticmethod
    def precision_at_k(relevant: List[str], retrieved: List[str], k: int) -> float:
        """
        Calculate Precision@K.

        Precision@K = (# of relevant docs in top K) / K

        Args:
            relevant: List of relevant document IDs
            retrieved: List of retrieved document IDs (in rank order)
            k: Number of top results to consider

        Returns:
            Precision@K score (0.0 to 1.0)
        """
        if k == 0:
            return 0.0

        top_k = retrieved[:k]
        relevant_set = set(relevant)

        retrieved_relevant = sum(1 for doc in top_k if doc in relevant_set)
        return retrieved_relevant / k

    @staticmethod
    def reciprocal_rank(relevant: List[str], retrieved: List[str]) -> float:
        """
        Calculate Reciprocal Rank.

        RR = 1 / (rank of first relevant document)

        Args:
            relevant: List of relevant document IDs
            retrieved: List of retrieved document IDs (in rank order)

        Returns:
            Reciprocal rank (0.0 to 1.0)
        """
        relevant_set = set(relevant)

        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant_set:
                return 1.0 / rank

        return 0.0  # No relevant document found

    @staticmethod
    def ndcg_at_k(relevant: List[str], retrieved: List[str], k: int) -> float:
        """
        Calculate Normalized Discounted Cumulative Gain at K.

        NDCG@K = DCG@K / IDCG@K

        Args:
            relevant: List of relevant document IDs
            retrieved: List of retrieved document IDs (in rank order)
            k: Number of top results to consider

        Returns:
            NDCG@K score (0.0 to 1.0)
        """
        def dcg(relevances: List[int], k: int) -> float:
            """Calculate DCG."""
            relevances = relevances[:k]
            return sum(
                rel / np.log2(rank + 2)  # +2 because rank starts at 0
                for rank, rel in enumerate(relevances)
            )

        relevant_set = set(relevant)

        # Get relevance scores for retrieved docs (1 if relevant, 0 otherwise)
        retrieved_relevances = [
            1 if doc in relevant_set else 0
            for doc in retrieved[:k]
        ]

        # Ideal relevances (all relevant docs at top)
        ideal_relevances = [1] * min(len(relevant), k)

        dcg_score = dcg(retrieved_relevances, k)
        idcg_score = dcg(ideal_relevances, k)

        if idcg_score == 0:
            return 0.0

        return dcg_score / idcg_score

    def evaluate_single(
        self,
        test_case: RetrievalTestCase,
        result: RetrievalResult,
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict:
        """Evaluate a single retrieval result."""
        metrics = {
            "query": test_case.query,
            "num_relevant": len(test_case.relevant_doc_ids),
            "num_retrieved": len(result.retrieved_doc_ids),
            "reciprocal_rank": self.reciprocal_rank(
                test_case.relevant_doc_ids,
                result.retrieved_doc_ids
            )
        }

        for k in k_values:
            metrics[f"recall@{k}"] = self.recall_at_k(
                test_case.relevant_doc_ids,
                result.retrieved_doc_ids,
                k
            )
            metrics[f"precision@{k}"] = self.precision_at_k(
                test_case.relevant_doc_ids,
                result.retrieved_doc_ids,
                k
            )
            metrics[f"ndcg@{k}"] = self.ndcg_at_k(
                test_case.relevant_doc_ids,
                result.retrieved_doc_ids,
                k
            )

        return metrics

    def evaluate_batch(
        self,
        test_cases: List[RetrievalTestCase],
        results: List[RetrievalResult],
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict:
        """Evaluate a batch of retrieval results."""
        if len(test_cases) != len(results):
            raise ValueError("Number of test cases must match number of results")

        all_metrics = [
            self.evaluate_single(tc, res, k_values)
            for tc, res in zip(test_cases, results)
        ]

        # Aggregate metrics
        aggregate = {
            "num_queries": len(test_cases),
            "mrr": np.mean([m["reciprocal_rank"] for m in all_metrics]),
        }

        for k in k_values:
            aggregate[f"mean_recall@{k}"] = np.mean([m[f"recall@{k}"] for m in all_metrics])
            aggregate[f"mean_precision@{k}"] = np.mean([m[f"precision@{k}"] for m in all_metrics])
            aggregate[f"mean_ndcg@{k}"] = np.mean([m[f"ndcg@{k}"] for m in all_metrics])

        return {
            "aggregate": aggregate,
            "per_query": all_metrics
        }

# ============================================
# PART 3: Simulated Retrieval System
# ============================================

class SimpleRetriever:
    """Simple retriever for demonstration."""

    def __init__(self, documents: Dict[str, str], embedding_model: str = "simple"):
        """
        Initialize retriever.

        Args:
            documents: Dictionary of doc_id -> doc_content
            embedding_model: Which embedding approach to use
        """
        self.documents = documents
        self.embedding_model = embedding_model
        self.embeddings = self._compute_embeddings()

    def _compute_embeddings(self) -> Dict[str, np.ndarray]:
        """Compute embeddings for all documents."""
        if self.embedding_model == "simple":
            # Simple word overlap "embedding"
            return {
                doc_id: self._simple_embed(content)
                for doc_id, content in self.documents.items()
            }
        elif self.embedding_model == "tfidf":
            # TF-IDF style embedding
            return self._compute_tfidf_embeddings()
        else:
            raise ValueError(f"Unknown embedding model: {self.embedding_model}")

    def _simple_embed(self, text: str) -> np.ndarray:
        """Simple bag-of-words style embedding."""
        words = set(text.lower().split())
        # Create a simple hash-based embedding
        embedding = np.zeros(100)
        for word in words:
            idx = hash(word) % 100
            embedding[idx] += 1
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

    def _compute_tfidf_embeddings(self) -> Dict[str, np.ndarray]:
        """Compute TF-IDF style embeddings."""
        # Build vocabulary
        all_words = set()
        doc_words = {}
        for doc_id, content in self.documents.items():
            words = content.lower().split()
            doc_words[doc_id] = words
            all_words.update(words)

        vocab = list(all_words)
        word_to_idx = {w: i for i, w in enumerate(vocab)}

        # Compute TF-IDF
        embeddings = {}
        num_docs = len(self.documents)

        # Document frequency
        df = np.zeros(len(vocab))
        for words in doc_words.values():
            for word in set(words):
                df[word_to_idx[word]] += 1

        idf = np.log(num_docs / (df + 1))

        for doc_id, words in doc_words.items():
            tf = np.zeros(len(vocab))
            for word in words:
                tf[word_to_idx[word]] += 1
            tf = tf / (len(words) + 1)

            tfidf = tf * idf
            norm = np.linalg.norm(tfidf)
            if norm > 0:
                tfidf = tfidf / norm
            embeddings[doc_id] = tfidf

        return embeddings

    def retrieve(self, query: str, k: int = 5) -> RetrievalResult:
        """Retrieve top-k documents for a query."""
        if self.embedding_model == "simple":
            query_embedding = self._simple_embed(query)
        else:
            # For TF-IDF, use simple embedding for query
            query_embedding = self._simple_embed(query)

        # Compute similarities
        similarities = {}
        for doc_id, doc_embedding in self.embeddings.items():
            # Cosine similarity (embeddings are normalized)
            sim = np.dot(query_embedding, doc_embedding[:len(query_embedding)])
            similarities[doc_id] = sim

        # Sort by similarity
        sorted_docs = sorted(similarities.items(), key=lambda x: x[1], reverse=True)

        retrieved_ids = [doc_id for doc_id, _ in sorted_docs[:k]]
        scores = [score for _, score in sorted_docs[:k]]

        return RetrievalResult(
            query=query,
            retrieved_doc_ids=retrieved_ids,
            scores=scores
        )

# ============================================
# PART 4: Comparison Framework
# ============================================

def compare_embedding_models(
    documents: Dict[str, str],
    test_cases: List[RetrievalTestCase],
    models: List[str] = ["simple", "tfidf"],
    k_values: List[int] = [1, 3, 5]
) -> Dict:
    """
    Compare multiple embedding models on the same test set.

    Returns:
        Comparison results for each model
    """
    evaluator = RetrievalEvaluator()
    results = {}

    for model in models:
        print(f"Evaluating model: {model}")

        # Create retriever with this model
        retriever = SimpleRetriever(documents, embedding_model=model)

        # Run retrieval for all test cases
        retrieval_results = [
            retriever.retrieve(tc.query, k=max(k_values))
            for tc in test_cases
        ]

        # Evaluate
        eval_results = evaluator.evaluate_batch(test_cases, retrieval_results, k_values)
        results[model] = eval_results

    return results

def print_comparison(results: Dict, k_values: List[int] = [1, 3, 5]):
    """Pretty print comparison results."""
    print("\n" + "=" * 70)
    print("EMBEDDING MODEL COMPARISON")
    print("=" * 70)

    models = list(results.keys())

    # Header
    header = f"{'Metric':<20}"
    for model in models:
        header += f"{model:>15}"
    print(header)
    print("-" * 70)

    # MRR
    row = f"{'MRR':<20}"
    for model in models:
        mrr = results[model]["aggregate"]["mrr"]
        row += f"{mrr:>15.3f}"
    print(row)

    # Recall@K
    for k in k_values:
        row = f"{f'Recall@{k}':<20}"
        for model in models:
            recall = results[model]["aggregate"][f"mean_recall@{k}"]
            row += f"{recall:>15.3f}"
        print(row)

    # Precision@K
    for k in k_values:
        row = f"{f'Precision@{k}':<20}"
        for model in models:
            precision = results[model]["aggregate"][f"mean_precision@{k}"]
            row += f"{precision:>15.3f}"
        print(row)

    # NDCG@K
    for k in k_values:
        row = f"{f'NDCG@{k}':<20}"
        for model in models:
            ndcg = results[model]["aggregate"][f"mean_ndcg@{k}"]
            row += f"{ndcg:>15.3f}"
        print(row)

    print("=" * 70)

    # Determine winner
    best_model = max(models, key=lambda m: results[m]["aggregate"]["mrr"])
    print(f"\nBest model by MRR: {best_model}")

# ============================================
# DEMO
# ============================================

def main():
    print("=" * 60)
    print("Retrieval Evaluation Challenge Solution")
    print("=" * 60)

    # Create sample document collection
    documents = {
        "doc1": "Machine learning is a subset of artificial intelligence that enables systems to learn from data",
        "doc2": "Deep learning uses neural networks with multiple layers to learn complex patterns",
        "doc3": "Natural language processing helps computers understand human language",
        "doc4": "Computer vision enables machines to interpret visual information from images",
        "doc5": "Reinforcement learning trains agents through trial and error with rewards",
        "doc6": "Supervised learning requires labeled training data with input-output pairs",
        "doc7": "Unsupervised learning finds patterns in data without explicit labels",
        "doc8": "Transfer learning applies knowledge from one task to improve another",
        "doc9": "RAG combines retrieval with generation for better language model outputs",
        "doc10": "Vector databases store embeddings for efficient similarity search",
    }

    # Create test cases (query + relevant documents)
    test_cases = [
        RetrievalTestCase(
            query="What is machine learning?",
            relevant_doc_ids=["doc1", "doc6", "doc7"]
        ),
        RetrievalTestCase(
            query="How do neural networks work?",
            relevant_doc_ids=["doc2"]
        ),
        RetrievalTestCase(
            query="What is NLP?",
            relevant_doc_ids=["doc3"]
        ),
        RetrievalTestCase(
            query="How to train with rewards?",
            relevant_doc_ids=["doc5"]
        ),
        RetrievalTestCase(
            query="What is RAG retrieval augmented generation?",
            relevant_doc_ids=["doc9", "doc10"]
        ),
    ]

    print(f"\nTest set: {len(test_cases)} queries")
    print(f"Document collection: {len(documents)} documents")

    # Compare models
    print("\n--- Running Evaluation ---")

    comparison = compare_embedding_models(
        documents=documents,
        test_cases=test_cases,
        models=["simple", "tfidf"],
        k_values=[1, 3, 5]
    )

    # Print comparison
    print_comparison(comparison, k_values=[1, 3, 5])

    # Show per-query results for one model
    print("\n--- Per-Query Results (Simple Model) ---")
    for result in comparison["simple"]["per_query"]:
        print(f"\nQuery: {result['query'][:40]}...")
        print(f"  Relevant docs: {result['num_relevant']}")
        print(f"  Reciprocal Rank: {result['reciprocal_rank']:.3f}")
        print(f"  Recall@3: {result['recall@3']:.3f}")

    print("\n" + "=" * 60)
    print("Challenge Complete!")
    print("=" * 60)

    # Interview tips
    print("\n--- Interview Tips ---")
    tips = """
    Key metrics to know:

    1. Recall@K: Of all relevant docs, how many are in top K?
       - High recall = don't miss relevant docs
       - Important when completeness matters

    2. Precision@K: Of top K retrieved, how many are relevant?
       - High precision = no irrelevant docs
       - Important when quality matters

    3. MRR (Mean Reciprocal Rank): Average of 1/rank of first relevant doc
       - Measures how quickly you find a relevant doc
       - Important for single-answer queries

    4. NDCG: Considers position and graded relevance
       - More nuanced than binary metrics
       - Standard in search engine evaluation

    Trade-offs:
    - Retrieve more docs → higher recall, lower precision
    - Better embeddings → better both, but higher cost
    - Reranking → improves precision at top positions
    """
    print(tips)

if __name__ == "__main__":
    main()
