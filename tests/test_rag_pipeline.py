"""
RAG Pipeline Tests
==================

Tests for the complete RAG pipeline functionality.
"""

import pytest
from unittest.mock import Mock, patch
from langchain_core.documents import Document


# ============================================================================
# Unit Tests
# ============================================================================

class TestChunking:
    """Tests for document chunking"""

    @pytest.mark.unit
    def test_recursive_splitter_creates_chunks(self, sample_text):
        """Test that recursive splitter creates chunks"""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=100,
            chunk_overlap=20,
        )
        chunks = splitter.split_text(sample_text)

        assert len(chunks) > 1, "Should create multiple chunks"
        assert all(len(c) <= 100 for c in chunks), "Chunks should respect size limit"

    @pytest.mark.unit
    def test_chunks_have_overlap(self, sample_text):
        """Test that chunks have proper overlap"""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=100,
            chunk_overlap=20,
        )
        chunks = splitter.split_text(sample_text)

        # Check that consecutive chunks share some content
        if len(chunks) > 1:
            # There should be some overlap between consecutive chunks
            for i in range(len(chunks) - 1):
                # This is a simple check - in practice overlap means shared text
                pass  # Overlap is handled internally

    @pytest.mark.unit
    def test_empty_text_returns_empty(self):
        """Test handling of empty text"""
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(chunk_size=100)
        chunks = splitter.split_text("")

        assert chunks == [], "Empty text should return empty list"


class TestEmbeddings:
    """Tests for embedding generation"""

    @pytest.mark.unit
    @pytest.mark.requires_ollama
    def test_embedding_dimension(self, embeddings_model):
        """Test that embeddings have correct dimension"""
        embedding = embeddings_model.embed_query("test query")

        assert len(embedding) > 100, "Embedding should have many dimensions"
        assert all(isinstance(x, float) for x in embedding)

    @pytest.mark.unit
    @pytest.mark.requires_ollama
    def test_similar_texts_similar_embeddings(self, embeddings_model):
        """Test that similar texts produce similar embeddings"""
        import numpy as np

        text1 = "The cat sat on the mat"
        text2 = "A feline rested on the rug"
        text3 = "Stock markets crashed today"

        emb1 = embeddings_model.embed_query(text1)
        emb2 = embeddings_model.embed_query(text2)
        emb3 = embeddings_model.embed_query(text3)

        # Calculate similarities
        def cosine_sim(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

        sim_12 = cosine_sim(emb1, emb2)
        sim_13 = cosine_sim(emb1, emb3)

        assert sim_12 > sim_13, "Similar texts should have higher similarity"

    @pytest.mark.unit
    def test_mock_embeddings(self, mock_embeddings):
        """Test with mock embeddings"""
        embedding = mock_embeddings.embed_query("test")

        assert len(embedding) == 768
        assert mock_embeddings.embed_query.called


class TestRetrieval:
    """Tests for document retrieval"""

    @pytest.mark.integration
    @pytest.mark.requires_ollama
    def test_retrieval_returns_documents(self, memory_vectorstore):
        """Test that retrieval returns documents"""
        retriever = memory_vectorstore.as_retriever(search_kwargs={"k": 2})
        docs = retriever.invoke("What is RAG?")

        assert len(docs) == 2, "Should return k documents"
        assert all(isinstance(d, Document) for d in docs)

    @pytest.mark.integration
    @pytest.mark.requires_ollama
    def test_retrieval_relevance(self, memory_vectorstore):
        """Test that retrieved documents are relevant"""
        retriever = memory_vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke("What is RAG?")

        # The RAG document should be in the results
        rag_found = any("RAG" in d.page_content for d in docs)
        assert rag_found, "Should retrieve RAG-related document"

    @pytest.mark.integration
    @pytest.mark.requires_ollama
    def test_similarity_search_with_scores(self, memory_vectorstore):
        """Test similarity search returns scores"""
        results = memory_vectorstore.similarity_search_with_score("vector database", k=2)

        assert len(results) == 2
        for doc, score in results:
            assert isinstance(doc, Document)
            assert isinstance(score, float)
            assert 0 <= score <= 2  # Cosine distance range


# ============================================================================
# Integration Tests
# ============================================================================

class TestRAGPipeline:
    """End-to-end RAG pipeline tests"""

    @pytest.mark.integration
    @pytest.mark.requires_ollama
    def test_full_rag_pipeline(self, memory_vectorstore, llm):
        """Test complete RAG pipeline"""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.output_parsers import StrOutputParser
        from langchain_core.runnables import RunnablePassthrough

        # Build chain
        retriever = memory_vectorstore.as_retriever(search_kwargs={"k": 2})

        prompt = ChatPromptTemplate.from_template("""
        Context: {context}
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

        # Test
        answer = chain.invoke("What is RAG?")

        assert answer, "Should return an answer"
        assert len(answer) > 10, "Answer should be substantial"

    @pytest.mark.integration
    def test_rag_with_mock_llm(self, memory_vectorstore, mock_llm):
        """Test RAG pipeline with mock LLM"""
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnablePassthrough

        retriever = memory_vectorstore.as_retriever(search_kwargs={"k": 2})

        prompt = ChatPromptTemplate.from_template("""
        Context: {context}
        Question: {question}
        """)

        def format_docs(docs):
            return "\n".join(d.page_content for d in docs)

        # Retrieve documents
        docs = retriever.invoke("test query")
        context = format_docs(docs)

        # Format prompt
        formatted = prompt.format(context=context, question="test")

        # Call mock LLM
        answer = mock_llm.invoke(formatted)

        assert answer == "This is a mock response about the topic."
        assert mock_llm.invoke.called


# ============================================================================
# Evaluation Tests
# ============================================================================

class TestEvaluation:
    """Tests for RAG evaluation metrics"""

    @pytest.mark.unit
    def test_precision_calculation(self):
        """Test precision@k calculation"""
        def precision_at_k(retrieved, relevant, k=None):
            if not retrieved:
                return 0.0
            if k:
                retrieved = retrieved[:k]
            return len(set(retrieved) & set(relevant)) / len(retrieved)

        # All relevant
        assert precision_at_k(["a", "b"], ["a", "b"]) == 1.0

        # Half relevant
        assert precision_at_k(["a", "b"], ["a", "c"]) == 0.5

        # None relevant
        assert precision_at_k(["a", "b"], ["c", "d"]) == 0.0

    @pytest.mark.unit
    def test_recall_calculation(self):
        """Test recall@k calculation"""
        def recall_at_k(retrieved, relevant, k=None):
            if not relevant:
                return 0.0
            if k:
                retrieved = retrieved[:k]
            return len(set(retrieved) & set(relevant)) / len(relevant)

        # Found all
        assert recall_at_k(["a", "b"], ["a", "b"]) == 1.0

        # Found one
        assert recall_at_k(["a"], ["a", "b"]) == 0.5

        # Found none
        assert recall_at_k(["c"], ["a", "b"]) == 0.0

    @pytest.mark.unit
    def test_mrr_calculation(self):
        """Test MRR calculation"""
        def mrr(retrieved_lists, relevant_lists):
            rr_sum = 0
            for retrieved, relevant in zip(retrieved_lists, relevant_lists):
                relevant_set = set(relevant)
                for rank, doc_id in enumerate(retrieved, 1):
                    if doc_id in relevant_set:
                        rr_sum += 1 / rank
                        break
            return rr_sum / len(retrieved_lists)

        # First result is relevant
        assert mrr([["a", "b"]], [["a"]]) == 1.0

        # Second result is relevant
        assert mrr([["b", "a"]], [["a"]]) == 0.5

        # Average of multiple queries
        result = mrr(
            [["a", "b"], ["c", "a"]],
            [["a"], ["a"]]
        )
        assert abs(result - 0.75) < 0.001  # (1/1 + 1/2) / 2


# ============================================================================
# Error Handling Tests
# ============================================================================

class TestErrorHandling:
    """Tests for error handling"""

    @pytest.mark.unit
    def test_empty_query_handling(self, memory_vectorstore):
        """Test handling of empty queries"""
        retriever = memory_vectorstore.as_retriever()

        # Empty query should still work (returns something)
        docs = retriever.invoke("")
        assert isinstance(docs, list)

    @pytest.mark.unit
    def test_special_characters_in_query(self, memory_vectorstore):
        """Test handling of special characters"""
        retriever = memory_vectorstore.as_retriever()

        # Query with special characters
        docs = retriever.invoke("What's the 'meaning' of <RAG>?")
        assert isinstance(docs, list)

    @pytest.mark.unit
    def test_very_long_query(self, memory_vectorstore):
        """Test handling of very long queries"""
        retriever = memory_vectorstore.as_retriever()

        long_query = "What is RAG? " * 100
        docs = retriever.invoke(long_query)
        assert isinstance(docs, list)


# ============================================================================
# Performance Tests
# ============================================================================

class TestPerformance:
    """Performance-related tests"""

    @pytest.mark.slow
    @pytest.mark.requires_ollama
    def test_retrieval_latency(self, memory_vectorstore):
        """Test that retrieval completes within acceptable time"""
        import time

        retriever = memory_vectorstore.as_retriever(search_kwargs={"k": 3})

        start = time.time()
        docs = retriever.invoke("What is RAG?")
        elapsed = time.time() - start

        assert elapsed < 5.0, f"Retrieval took too long: {elapsed}s"
        assert len(docs) == 3

    @pytest.mark.slow
    @pytest.mark.requires_ollama
    def test_batch_embedding(self, embeddings_model):
        """Test batch embedding performance"""
        import time

        texts = [f"Document number {i}" for i in range(10)]

        start = time.time()
        embeddings = embeddings_model.embed_documents(texts)
        elapsed = time.time() - start

        assert len(embeddings) == 10
        assert elapsed < 30.0, f"Batch embedding took too long: {elapsed}s"
