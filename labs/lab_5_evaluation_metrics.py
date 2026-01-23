"""
Lab 5: RAG Evaluation & Metrics
===============================

OBJECTIVE:
Learn how to evaluate RAG system quality using various metrics.

TIME: 60 minutes
DIFFICULTY: Intermediate-Advanced

WHAT YOU'LL LEARN:
- Measuring retrieval quality (precision, recall, MRR)
- Measuring generation quality (faithfulness, relevance)
- Using RAGAS framework
- Building evaluation datasets

INSTRUCTIONS:
1. Complete the metric implementations
2. Evaluate a sample RAG system
3. Analyze what the metrics tell you
4. Learn to interpret results for improvement
"""

import os
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from dotenv import load_dotenv
import json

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

# Optional: RAGAS for automated evaluation
# from ragas import evaluate
# from ragas.metrics import faithfulness, answer_relevancy, context_precision


@dataclass
class EvaluationSample:
    """A single evaluation sample"""
    question: str
    ground_truth_answer: str
    relevant_doc_ids: List[str]  # IDs of documents that contain the answer
    generated_answer: Optional[str] = None
    retrieved_doc_ids: Optional[List[str]] = None
    retrieved_docs: Optional[List[Document]] = None


@dataclass
class EvaluationResult:
    """Results from evaluating a RAG system"""
    num_samples: int
    retrieval_metrics: Dict[str, float]
    generation_metrics: Dict[str, float]
    per_sample_results: List[Dict] = field(default_factory=list)


# Sample knowledge base with IDs
KNOWLEDGE_BASE = {
    "rag_intro": Document(
        page_content="""
        RAG (Retrieval-Augmented Generation) is a technique that combines information
        retrieval with text generation. It works by first retrieving relevant documents
        from a knowledge base, then using those documents as context for an LLM to
        generate accurate, grounded responses. RAG helps reduce hallucinations by
        grounding answers in real data.
        """,
        metadata={"id": "rag_intro", "topic": "rag"}
    ),
    "embeddings": Document(
        page_content="""
        Embeddings are dense vector representations of text that capture semantic
        meaning. Similar texts have similar embedding vectors. Text embedding models
        like text-embedding-ada-002 convert text into vectors of 1536 dimensions.
        These vectors can be compared using cosine similarity to find related content.
        """,
        metadata={"id": "embeddings", "topic": "ml"}
    ),
    "chunking": Document(
        page_content="""
        Chunking splits documents into smaller pieces for processing. The chunk size
        affects retrieval quality - too small loses context, too large may include
        irrelevant information. Common sizes are 500-1000 characters with 10-20%
        overlap. Recursive character splitting preserves natural boundaries.
        """,
        metadata={"id": "chunking", "topic": "preprocessing"}
    ),
    "vector_db": Document(
        page_content="""
        Vector databases store embeddings and enable fast similarity search. Popular
        options include Pinecone (managed), Chroma (open-source), Qdrant, and Weaviate.
        They use algorithms like HNSW for approximate nearest neighbor search, which
        trades some accuracy for massive speed improvements.
        """,
        metadata={"id": "vector_db", "topic": "infrastructure"}
    ),
    "hallucinations": Document(
        page_content="""
        Hallucinations occur when LLMs generate false information that sounds plausible.
        RAG helps reduce hallucinations by grounding responses in retrieved documents.
        Other mitigation techniques include temperature reduction, confidence scoring,
        and asking the model to cite its sources.
        """,
        metadata={"id": "hallucinations", "topic": "safety"}
    ),
}

# Evaluation dataset with ground truth
EVAL_DATASET = [
    EvaluationSample(
        question="What is RAG and how does it work?",
        ground_truth_answer="RAG combines retrieval with generation by first finding relevant documents, then using them as context for the LLM to generate grounded responses.",
        relevant_doc_ids=["rag_intro"],
    ),
    EvaluationSample(
        question="What are embeddings in machine learning?",
        ground_truth_answer="Embeddings are dense vector representations of text that capture semantic meaning, where similar texts have similar vectors.",
        relevant_doc_ids=["embeddings"],
    ),
    EvaluationSample(
        question="How do I choose chunk size for RAG?",
        ground_truth_answer="Chunk size of 500-1000 characters is common, with 10-20% overlap. Too small loses context, too large includes irrelevant information.",
        relevant_doc_ids=["chunking"],
    ),
    EvaluationSample(
        question="Which vector databases should I consider?",
        ground_truth_answer="Popular vector databases include Pinecone (managed), Chroma (open-source), Qdrant, and Weaviate.",
        relevant_doc_ids=["vector_db"],
    ),
    EvaluationSample(
        question="How can I prevent LLM hallucinations?",
        ground_truth_answer="RAG reduces hallucinations by grounding responses in documents. Other techniques include lower temperature, confidence scoring, and requiring citations.",
        relevant_doc_ids=["hallucinations", "rag_intro"],
    ),
]


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = None) -> float:
    """
    Calculate precision@k: What fraction of retrieved docs are relevant?

    Precision = (Relevant ∩ Retrieved) / Retrieved

    Args:
        retrieved_ids: IDs of retrieved documents
        relevant_ids: IDs of actually relevant documents
        k: Consider only top k results (None = use all)

    Returns:
        Precision score (0 to 1)
    """
    # ========================================================================
    # TODO 2: Implement precision@k
    # ========================================================================

    # YOUR CODE HERE:
    if not retrieved_ids:
        return 0.0

    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    relevant_set = set(relevant_ids)
    retrieved_set = set(retrieved_ids)

    true_positives = len(relevant_set & retrieved_set)
    return true_positives / len(retrieved_set)


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = None) -> float:
    """
    Calculate recall@k: What fraction of relevant docs were retrieved?

    Recall = (Relevant ∩ Retrieved) / Relevant

    Args:
        retrieved_ids: IDs of retrieved documents
        relevant_ids: IDs of actually relevant documents
        k: Consider only top k results (None = use all)

    Returns:
        Recall score (0 to 1)
    """
    # ========================================================================
    # TODO 3: Implement recall@k
    # ========================================================================

    # YOUR CODE HERE:
    if not relevant_ids:
        return 0.0

    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    relevant_set = set(relevant_ids)
    retrieved_set = set(retrieved_ids)

    true_positives = len(relevant_set & retrieved_set)
    return true_positives / len(relevant_set)


def f1_score(precision: float, recall: float) -> float:
    """
    Calculate F1 score: Harmonic mean of precision and recall.

    F1 = 2 * (precision * recall) / (precision + recall)

    Args:
        precision: Precision score
        recall: Recall score

    Returns:
        F1 score (0 to 1)
    """
    # ========================================================================
    # TODO 4: Implement F1 score
    # ========================================================================

    # YOUR CODE HERE:
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)


def mean_reciprocal_rank(retrieved_ids_list: List[List[str]], relevant_ids_list: List[List[str]]) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).

    MRR measures how high the first relevant result appears.
    MRR = average of (1 / rank of first relevant document)

    Args:
        retrieved_ids_list: List of retrieved ID lists (one per query)
        relevant_ids_list: List of relevant ID lists (one per query)

    Returns:
        MRR score (0 to 1)
    """
    # ========================================================================
    # TODO 5: Implement MRR
    # ========================================================================

    # YOUR CODE HERE:
    if not retrieved_ids_list:
        return 0.0

    reciprocal_ranks = []

    for retrieved, relevant in zip(retrieved_ids_list, relevant_ids_list):
        relevant_set = set(relevant)
        rr = 0.0

        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant_set:
                rr = 1.0 / rank
                break

        reciprocal_ranks.append(rr)

    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int = None) -> float:
    """
    Calculate NDCG@k (Normalized Discounted Cumulative Gain).

    NDCG considers the position of relevant documents - finding relevant
    docs earlier is better than finding them later.

    Args:
        retrieved_ids: IDs of retrieved documents
        relevant_ids: IDs of relevant documents
        k: Consider only top k results

    Returns:
        NDCG score (0 to 1)
    """
    # ========================================================================
    # TODO 6: Implement NDCG@k
    # ========================================================================
    # Hint:
    # DCG = sum(relevance_i / log2(i + 1)) for i in 1..k
    # NDCG = DCG / Ideal_DCG

    # YOUR CODE HERE:
    import math

    if not relevant_ids:
        return 0.0

    if k is not None:
        retrieved_ids = retrieved_ids[:k]

    relevant_set = set(relevant_ids)

    # Calculate DCG
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids, start=1):
        relevance = 1.0 if doc_id in relevant_set else 0.0
        dcg += relevance / math.log2(i + 1)

    # Calculate ideal DCG (all relevant docs at top)
    ideal_length = min(len(relevant_ids), len(retrieved_ids))
    ideal_dcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_length + 1))

    if ideal_dcg == 0:
        return 0.0

    return dcg / ideal_dcg


def evaluate_faithfulness(answer: str, context: str, llm=None) -> float:
    """
    Evaluate if the answer is faithful to the context (no hallucinations).

    Faithfulness measures whether all claims in the answer can be
    verified from the provided context.

    Args:
        answer: Generated answer
        context: Retrieved context used to generate the answer
        llm: Language model for evaluation

    Returns:
        Faithfulness score (0 to 1)
    """
    # ========================================================================
    # TODO 7: Implement faithfulness evaluation
    # ========================================================================
    # Hint: Ask an LLM to verify if the answer is supported by the context

    # YOUR CODE HERE:
    if llm is None:
        llm = OllamaLLM(model="llama3.2")

    prompt = ChatPromptTemplate.from_template("""
    Evaluate if the Answer is fully supported by the Context.

    Context:
    {context}

    Answer:
    {answer}

    Score from 0.0 to 1.0:
    - 1.0 = All claims in the answer are supported by the context
    - 0.5 = Some claims are supported, some are not
    - 0.0 = The answer contradicts or is not supported by the context

    Return only a decimal number between 0.0 and 1.0:
    """)

    chain = prompt | llm | StrOutputParser()

    try:
        score_str = chain.invoke({"context": context, "answer": answer})
        score = float(''.join(c for c in score_str if c.isdigit() or c == '.') or '0.5')
        return min(1.0, max(0.0, score))
    except Exception:
        return 0.5


def evaluate_answer_relevance(question: str, answer: str, llm=None) -> float:
    """
    Evaluate if the answer is relevant to the question.

    Answer relevance measures whether the answer actually addresses
    what the user asked.

    Args:
        question: User's question
        answer: Generated answer
        llm: Language model for evaluation

    Returns:
        Relevance score (0 to 1)
    """
    # ========================================================================
    # TODO 8: Implement answer relevance evaluation
    # ========================================================================

    # YOUR CODE HERE:
    if llm is None:
        llm = OllamaLLM(model="llama3.2")

    prompt = ChatPromptTemplate.from_template("""
    Evaluate if the Answer directly addresses the Question.

    Question: {question}

    Answer: {answer}

    Score from 0.0 to 1.0:
    - 1.0 = The answer directly and completely addresses the question
    - 0.5 = The answer partially addresses the question
    - 0.0 = The answer does not address the question at all

    Return only a decimal number between 0.0 and 1.0:
    """)

    chain = prompt | llm | StrOutputParser()

    try:
        score_str = chain.invoke({"question": question, "answer": answer})
        score = float(''.join(c for c in score_str if c.isdigit() or c == '.') or '0.5')
        return min(1.0, max(0.0, score))
    except Exception:
        return 0.5


def evaluate_semantic_similarity(text1: str, text2: str, embeddings_model=None) -> float:
    """
    Evaluate semantic similarity between two texts using embeddings.

    Args:
        text1: First text
        text2: Second text
        embeddings_model: Embedding model

    Returns:
        Similarity score (0 to 1)
    """
    # ========================================================================
    # TODO 9: Implement semantic similarity evaluation
    # ========================================================================

    # YOUR CODE HERE:
    import numpy as np

    if embeddings_model is None:
        embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

    emb1 = embeddings_model.embed_query(text1)
    emb2 = embeddings_model.embed_query(text2)

    # Cosine similarity
    a = np.array(emb1)
    b = np.array(emb2)

    similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # Convert from [-1, 1] to [0, 1]
    return (similarity + 1) / 2


def evaluate_rag_system(
    eval_samples: List[EvaluationSample],
    retriever,
    rag_chain,
    k: int = 3
) -> EvaluationResult:
    """
    Comprehensive evaluation of a RAG system.

    Args:
        eval_samples: Evaluation dataset
        retriever: Document retriever
        rag_chain: RAG chain for answer generation
        k: Number of documents to retrieve

    Returns:
        EvaluationResult with all metrics
    """
    print("\n📊 Evaluating RAG System")
    print("=" * 50)

    # Initialize metrics accumulators
    all_precision = []
    all_recall = []
    all_faithfulness = []
    all_relevance = []
    all_retrieved_ids = []
    all_relevant_ids = []
    per_sample = []

    llm = OllamaLLM(model="llama3.2")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    for i, sample in enumerate(eval_samples, 1):
        print(f"\n📌 Sample {i}/{len(eval_samples)}: {sample.question[:40]}...")

        # Retrieve documents
        docs = retriever.invoke(sample.question)
        retrieved_ids = [d.metadata.get("id", f"doc_{j}") for j, d in enumerate(docs)]
        context = "\n".join([d.page_content for d in docs])

        # Generate answer
        answer = rag_chain.invoke(sample.question)

        # Store for metrics
        sample.retrieved_doc_ids = retrieved_ids
        sample.retrieved_docs = docs
        sample.generated_answer = answer

        # Retrieval metrics
        prec = precision_at_k(retrieved_ids, sample.relevant_doc_ids, k)
        rec = recall_at_k(retrieved_ids, sample.relevant_doc_ids, k)
        f1 = f1_score(prec, rec)

        all_precision.append(prec)
        all_recall.append(rec)
        all_retrieved_ids.append(retrieved_ids)
        all_relevant_ids.append(sample.relevant_doc_ids)

        # Generation metrics
        faith = evaluate_faithfulness(answer, context, llm)
        rel = evaluate_answer_relevance(sample.question, answer, llm)

        all_faithfulness.append(faith)
        all_relevance.append(rel)

        # Semantic similarity to ground truth
        sim = evaluate_semantic_similarity(answer, sample.ground_truth_answer, embeddings)

        print(f"   Precision: {prec:.2f}, Recall: {rec:.2f}, F1: {f1:.2f}")
        print(f"   Faithfulness: {faith:.2f}, Relevance: {rel:.2f}, GT Similarity: {sim:.2f}")

        per_sample.append({
            "question": sample.question,
            "retrieved_ids": retrieved_ids,
            "relevant_ids": sample.relevant_doc_ids,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "faithfulness": faith,
            "relevance": rel,
            "similarity_to_ground_truth": sim,
        })

    # Calculate aggregate metrics
    mrr = mean_reciprocal_rank(all_retrieved_ids, all_relevant_ids)

    result = EvaluationResult(
        num_samples=len(eval_samples),
        retrieval_metrics={
            "precision@k": sum(all_precision) / len(all_precision),
            "recall@k": sum(all_recall) / len(all_recall),
            "f1@k": f1_score(
                sum(all_precision) / len(all_precision),
                sum(all_recall) / len(all_recall)
            ),
            "mrr": mrr,
        },
        generation_metrics={
            "faithfulness": sum(all_faithfulness) / len(all_faithfulness),
            "answer_relevance": sum(all_relevance) / len(all_relevance),
        },
        per_sample_results=per_sample,
    )

    return result


def print_evaluation_report(result: EvaluationResult):
    """Print a formatted evaluation report"""
    print("\n" + "=" * 60)
    print("📊 RAG EVALUATION REPORT")
    print("=" * 60)

    print(f"\nSamples evaluated: {result.num_samples}")

    print("\n📥 RETRIEVAL METRICS")
    print("-" * 40)
    for metric, value in result.retrieval_metrics.items():
        print(f"  {metric:20}: {value:.3f}")

    print("\n📤 GENERATION METRICS")
    print("-" * 40)
    for metric, value in result.generation_metrics.items():
        print(f"  {metric:20}: {value:.3f}")

    print("\n📋 PER-SAMPLE RESULTS")
    print("-" * 40)
    for i, sample in enumerate(result.per_sample_results, 1):
        print(f"\n  Sample {i}: {sample['question'][:40]}...")
        print(f"    Retrieved: {sample['retrieved_ids']}")
        print(f"    Relevant:  {sample['relevant_ids']}")
        print(f"    P/R/F1: {sample['precision']:.2f}/{sample['recall']:.2f}/{sample['f1']:.2f}")
        print(f"    Faith/Rel: {sample['faithfulness']:.2f}/{sample['relevance']:.2f}")


def create_simple_rag_chain(retriever, llm=None):
    """Create a simple RAG chain for testing"""
    from langchain_core.runnables import RunnablePassthrough

    if llm is None:
        llm = OllamaLLM(model="llama3.2")

    prompt = ChatPromptTemplate.from_template("""
    Answer the question based on the context below.

    Context:
    {context}

    Question: {question}

    Answer:
    """)

    def format_docs(docs):
        return "\n".join(d.page_content for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


def main():
    """Run the evaluation lab"""
    print("📊 Lab 5: RAG Evaluation & Metrics")
    print("=" * 50)

    # Set up RAG system
    print("\n🔧 Setting up RAG system...")
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    docs = list(KNOWLEDGE_BASE.values())

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    rag_chain = create_simple_rag_chain(retriever)

    # Run evaluation
    result = evaluate_rag_system(
        eval_samples=EVAL_DATASET[:3],  # Use subset for speed
        retriever=retriever,
        rag_chain=rag_chain,
        k=3
    )

    # Print report
    print_evaluation_report(result)

    # Interpretation
    print("\n" + "=" * 60)
    print("📝 INTERPRETATION GUIDE")
    print("=" * 60)
    print("""
    RETRIEVAL METRICS:
    - Precision@k > 0.7: Good - most retrieved docs are relevant
    - Recall@k > 0.8: Good - finding most relevant docs
    - MRR > 0.5: Good - relevant docs appearing early

    GENERATION METRICS:
    - Faithfulness > 0.8: Good - answers grounded in context
    - Answer Relevance > 0.8: Good - answers address the question

    TO IMPROVE:
    - Low precision: Better chunking or embedding model
    - Low recall: Retrieve more documents or use hybrid search
    - Low faithfulness: Stronger prompts or lower temperature
    - Low relevance: Better retrieval or prompt engineering
    """)


# ============================================================================
# Tests
# ============================================================================

def test_lab():
    """Test the metric implementations"""
    print("\n🧪 Running tests...\n")

    # Test 1: Precision
    assert precision_at_k(["a", "b", "c"], ["a", "d"]) == 1/3
    assert precision_at_k(["a", "b"], ["a", "b"]) == 1.0
    print("✅ Test 1: Precision calculation correct")

    # Test 2: Recall
    assert recall_at_k(["a"], ["a", "b"]) == 0.5
    assert recall_at_k(["a", "b"], ["a", "b"]) == 1.0
    print("✅ Test 2: Recall calculation correct")

    # Test 3: F1
    assert abs(f1_score(1.0, 1.0) - 1.0) < 0.001
    assert abs(f1_score(0.5, 0.5) - 0.5) < 0.001
    print("✅ Test 3: F1 calculation correct")

    # Test 4: MRR
    mrr = mean_reciprocal_rank(
        [["a", "b"], ["c", "a"]],
        [["a"], ["a"]]
    )
    assert abs(mrr - 0.75) < 0.001  # (1/1 + 1/2) / 2
    print("✅ Test 4: MRR calculation correct")

    # Test 5: NDCG
    ndcg = ndcg_at_k(["a", "b", "c"], ["a"], k=3)
    assert ndcg > 0.9  # First result is relevant, should be high
    print("✅ Test 5: NDCG calculation correct")

    print("\n✅ All tests passed!")
    return True


if __name__ == "__main__":
    # Run tests
    test_lab()

    # Run main
    print("\n" + "=" * 60)
    main()
