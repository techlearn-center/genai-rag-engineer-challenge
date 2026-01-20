"""
Module 6.5: LlamaIndex Deep Dive
================================

This module covers LlamaIndex, the data framework for LLM applications.
While LangChain is chain-focused, LlamaIndex excels at data ingestion,
indexing, and retrieval.

Learning Objectives:
- Understand LlamaIndex architecture
- Build advanced indexes (tree, keyword, knowledge graph)
- Implement custom retrievers and query engines
- Compare LlamaIndex vs LangChain approaches

Prerequisites:
- Basic RAG concepts (Module 1)
- pip install llama-index llama-index-llms-openai llama-index-embeddings-openai
"""

from typing import List, Dict, Optional

# =============================================================================
# PART 1: LLAMAINDEX VS LANGCHAIN
# =============================================================================

"""
LLAMAINDEX VS LANGCHAIN
=======================

Both frameworks help build LLM applications, but with different focuses:

┌─────────────────────────────────────────────────────────────────────────────┐
│                    FRAMEWORK COMPARISON                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Aspect           │ LangChain                │ LlamaIndex                   │
│  ────────────────────────────────────────────────────────────────────────   │
│  Primary Focus    │ Chains & Agents          │ Data Indexing & Retrieval   │
│  Strength         │ Orchestration            │ Document Processing          │
│  Best For         │ Complex workflows        │ Knowledge bases, Q&A        │
│  Retrieval        │ Simple retrievers        │ Advanced index types        │
│  Flexibility      │ Very flexible            │ More opinionated            │
│  Learning Curve   │ Moderate                 │ Easier for RAG              │
│                                                                              │
│  Use LangChain when:                                                        │
│  - Building complex multi-step agents                                       │
│  - Need maximum flexibility                                                 │
│  - Combining many different tools                                           │
│                                                                              │
│  Use LlamaIndex when:                                                       │
│  - Document Q&A is primary use case                                         │
│  - Need specialized indexing (tree, graph)                                  │
│  - Want simpler RAG setup                                                   │
│                                                                              │
│  Use Both:                                                                   │
│  - LlamaIndex for data ingestion/retrieval                                  │
│  - LangChain for orchestration and agents                                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""


# =============================================================================
# PART 2: LLAMAINDEX BASICS
# =============================================================================

def llamaindex_basics():
    """
    Basic LlamaIndex setup and concepts.
    """

    print("LLAMAINDEX BASICS")
    print("=" * 60)

    basics_code = """
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Configure global settings
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")

# =============
# BASIC USAGE
# =============

# 1. Load documents
documents = SimpleDirectoryReader("./data").load_data()
print(f"Loaded {len(documents)} documents")

# 2. Create index
index = VectorStoreIndex.from_documents(documents)

# 3. Query
query_engine = index.as_query_engine()
response = query_engine.query("What is this document about?")
print(response)

# ===================
# PERSISTENCE
# ===================

# Save index to disk
index.storage_context.persist(persist_dir="./storage")

# Load from disk
storage_context = StorageContext.from_defaults(persist_dir="./storage")
loaded_index = load_index_from_storage(storage_context)

# ===================
# KEY CONCEPTS
# ===================

# Document: A container for text + metadata
from llama_index.core import Document

doc = Document(
    text="LlamaIndex is a data framework for LLM apps",
    metadata={"source": "manual", "category": "framework"}
)

# Node: A chunk of a document (created during indexing)
# Nodes are what get embedded and retrieved

# Index: Data structure for retrieval
# - VectorStoreIndex: Default, similarity search
# - TreeIndex: Hierarchical summarization
# - KeywordTableIndex: Keyword extraction
# - KnowledgeGraphIndex: Entity relationships

# QueryEngine: Handles query processing
# - Retrieves relevant nodes
# - Synthesizes response using LLM
"""

    print(basics_code)


# =============================================================================
# PART 3: ADVANCED INDEX TYPES
# =============================================================================

def advanced_indexes():
    """
    Different index types for different use cases.
    """

    print("\nADVANCED INDEX TYPES")
    print("=" * 60)

    index_code = """
from llama_index.core import (
    VectorStoreIndex,
    TreeIndex,
    KeywordTableIndex,
    SummaryIndex,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter

# ===================
# VECTOR STORE INDEX (Default)
# ===================
# Best for: Semantic similarity search
# How: Embeds chunks, similarity search

vector_index = VectorStoreIndex.from_documents(
    documents,
    show_progress=True
)

# Query with similarity search
query_engine = vector_index.as_query_engine(
    similarity_top_k=5,  # Retrieve top 5 chunks
    response_mode="compact"  # Compact response
)


# ===================
# TREE INDEX
# ===================
# Best for: Summarization, hierarchical data
# How: Builds tree of summaries, traverses from root

tree_index = TreeIndex.from_documents(
    documents,
    num_children=10,  # Children per node
    show_progress=True
)

# Query traverses tree to find relevant leaves
tree_engine = tree_index.as_query_engine(
    child_branch_factor=2  # Branches to explore at each level
)


# ===================
# KEYWORD TABLE INDEX
# ===================
# Best for: Keyword-based retrieval
# How: Extracts keywords, maps to chunks

keyword_index = KeywordTableIndex.from_documents(
    documents,
    show_progress=True
)

keyword_engine = keyword_index.as_query_engine()


# ===================
# SUMMARY INDEX (List Index)
# ===================
# Best for: When you need ALL context
# How: Iterates through all nodes

summary_index = SummaryIndex.from_documents(documents)

# Good for: Summarizing entire document set
summary_engine = summary_index.as_query_engine(
    response_mode="tree_summarize"  # Hierarchical summarization
)


# ===================
# COMPOSABLE INDICES
# ===================
# Combine multiple indexes

from llama_index.core.indices.composability import ComposableGraph

# Create sub-indices
index1 = VectorStoreIndex.from_documents(finance_docs)
index2 = VectorStoreIndex.from_documents(tech_docs)

# Create graph that routes to appropriate index
graph = ComposableGraph.from_indices(
    TreeIndex,  # Root index type
    [index1, index2],
    index_summaries=["Financial documents", "Technical documents"]
)

# Query routes to relevant sub-index
graph_engine = graph.as_query_engine()
"""

    print(index_code)


# =============================================================================
# PART 4: CUSTOM RETRIEVERS
# =============================================================================

def custom_retrievers():
    """
    Build custom retrievers in LlamaIndex.
    """

    print("\nCUSTOM RETRIEVERS")
    print("=" * 60)

    retriever_code = """
from llama_index.core.retrievers import (
    VectorIndexRetriever,
    KeywordTableSimpleRetriever,
    RouterRetriever
)
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.postprocessor import (
    SimilarityPostprocessor,
    KeywordNodePostprocessor
)
from llama_index.core import QueryBundle
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore

# ===================
# BUILT-IN RETRIEVERS
# ===================

# Vector retriever with settings
vector_retriever = VectorIndexRetriever(
    index=vector_index,
    similarity_top_k=10,
)

# Keyword retriever
keyword_retriever = KeywordTableSimpleRetriever(
    index=keyword_index
)


# ===================
# HYBRID RETRIEVER
# ===================

from llama_index.core.retrievers import QueryFusionRetriever

# Combines multiple retrievers with fusion
hybrid_retriever = QueryFusionRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    similarity_top_k=5,
    num_queries=4,  # Generate query variations
    mode="reciprocal_rerank",  # RRF fusion
)


# ===================
# CUSTOM RETRIEVER
# ===================

class HybridRAGRetriever(BaseRetriever):
    \"\"\"Custom retriever combining vector and keyword search.\"\"\"

    def __init__(
        self,
        vector_index: VectorStoreIndex,
        keyword_index: KeywordTableIndex,
        vector_weight: float = 0.7,
        top_k: int = 5
    ):
        self.vector_retriever = VectorIndexRetriever(
            index=vector_index,
            similarity_top_k=top_k * 2
        )
        self.keyword_retriever = KeywordTableSimpleRetriever(
            index=keyword_index
        )
        self.vector_weight = vector_weight
        self.top_k = top_k
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        \"\"\"Custom retrieval logic.\"\"\"
        # Get results from both
        vector_nodes = self.vector_retriever.retrieve(query_bundle)
        keyword_nodes = self.keyword_retriever.retrieve(query_bundle)

        # Combine with weights
        node_scores = {}

        for node in vector_nodes:
            node_id = node.node.node_id
            node_scores[node_id] = {
                "node": node,
                "score": node.score * self.vector_weight
            }

        keyword_weight = 1 - self.vector_weight
        for node in keyword_nodes:
            node_id = node.node.node_id
            if node_id in node_scores:
                node_scores[node_id]["score"] += node.score * keyword_weight
            else:
                node_scores[node_id] = {
                    "node": node,
                    "score": node.score * keyword_weight
                }

        # Sort and return top-k
        sorted_nodes = sorted(
            node_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )

        return [
            NodeWithScore(node=n["node"].node, score=n["score"])
            for n in sorted_nodes[:self.top_k]
        ]


# Use custom retriever
custom_retriever = HybridRAGRetriever(
    vector_index=vector_index,
    keyword_index=keyword_index,
    vector_weight=0.7
)

query_engine = RetrieverQueryEngine.from_args(
    retriever=custom_retriever,
)


# ===================
# POST-PROCESSORS
# ===================

# Filter by similarity threshold
similarity_filter = SimilarityPostprocessor(similarity_cutoff=0.7)

# Filter by keywords
keyword_filter = KeywordNodePostprocessor(
    required_keywords=["python", "ml"],
    exclude_keywords=["deprecated"]
)

# Apply to query engine
query_engine = RetrieverQueryEngine.from_args(
    retriever=vector_retriever,
    node_postprocessors=[similarity_filter, keyword_filter]
)
"""

    print(retriever_code)


# =============================================================================
# PART 5: QUERY ENGINES
# =============================================================================

def query_engines():
    """
    Different query engine configurations.
    """

    print("\nQUERY ENGINES")
    print("=" * 60)

    engine_code = """
from llama_index.core.query_engine import (
    RetrieverQueryEngine,
    RouterQueryEngine,
    SubQuestionQueryEngine
)
from llama_index.core.tools import QueryEngineTool
from llama_index.core.selectors import LLMSingleSelector

# ===================
# RESPONSE MODES
# ===================

# Different ways to synthesize responses

# "refine": Iteratively refine answer with each chunk
query_engine = index.as_query_engine(response_mode="refine")

# "compact": Stuff as much as possible, then refine
query_engine = index.as_query_engine(response_mode="compact")

# "tree_summarize": Hierarchical summarization
query_engine = index.as_query_engine(response_mode="tree_summarize")

# "simple_summarize": Single LLM call with all context
query_engine = index.as_query_engine(response_mode="simple_summarize")

# "no_text": Just return retrieved nodes, no synthesis
query_engine = index.as_query_engine(response_mode="no_text")


# ===================
# ROUTER QUERY ENGINE
# ===================
# Routes queries to appropriate sub-engine

# Create tools from different indexes
finance_tool = QueryEngineTool.from_defaults(
    query_engine=finance_index.as_query_engine(),
    description="Useful for financial questions, earnings, revenue"
)

tech_tool = QueryEngineTool.from_defaults(
    query_engine=tech_index.as_query_engine(),
    description="Useful for technical documentation, APIs, code"
)

# Router decides which tool to use
router_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[finance_tool, tech_tool]
)

# Query gets routed automatically
response = router_engine.query("What was Q3 revenue?")  # Routes to finance
response = router_engine.query("How do I use the API?")  # Routes to tech


# ===================
# SUB-QUESTION ENGINE
# ===================
# Breaks complex questions into sub-questions

from llama_index.core.question_gen import LLMQuestionGenerator

sub_question_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=[finance_tool, tech_tool],
    question_gen=LLMQuestionGenerator.from_defaults()
)

# Complex question gets decomposed
response = sub_question_engine.query(
    "Compare the technical capabilities and financial performance"
)
# Internally asks:
# 1. "What are the technical capabilities?" -> tech engine
# 2. "What is the financial performance?" -> finance engine
# 3. Combines answers


# ===================
# CHAT ENGINE
# ===================
# Maintains conversation context

from llama_index.core.memory import ChatMemoryBuffer

memory = ChatMemoryBuffer.from_defaults(token_limit=3000)

chat_engine = index.as_chat_engine(
    chat_mode="condense_plus_context",  # Reformulates with history
    memory=memory,
    verbose=True
)

# Conversation with context
response = chat_engine.chat("What is LlamaIndex?")
response = chat_engine.chat("How does it compare to LangChain?")  # Knows context
response = chat_engine.chat("Which should I use?")  # Remembers both
"""

    print(engine_code)


# =============================================================================
# PART 6: ADVANCED FEATURES
# =============================================================================

def advanced_features():
    """
    Advanced LlamaIndex features.
    """

    print("\nADVANCED FEATURES")
    print("=" * 60)

    advanced_code = """
# ===================
# CUSTOM NODE PARSER
# ===================

from llama_index.core.node_parser import (
    SentenceSplitter,
    SemanticSplitterNodeParser,
    HierarchicalNodeParser
)

# Sentence-based splitting
sentence_parser = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50,
    paragraph_separator="\\n\\n"
)

# Semantic splitting (uses embeddings to find breakpoints)
semantic_parser = SemanticSplitterNodeParser(
    buffer_size=1,
    breakpoint_percentile_threshold=95,
    embed_model=Settings.embed_model
)

# Hierarchical parsing (multiple granularities)
hierarchical_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[2048, 512, 128]  # Large, medium, small
)

# Use custom parser
nodes = sentence_parser.get_nodes_from_documents(documents)
index = VectorStoreIndex(nodes=nodes)


# ===================
# METADATA EXTRACTION
# ===================

from llama_index.core.extractors import (
    TitleExtractor,
    QuestionsAnsweredExtractor,
    SummaryExtractor,
    KeywordExtractor
)
from llama_index.core.ingestion import IngestionPipeline

# Extract metadata automatically
pipeline = IngestionPipeline(
    transformations=[
        SentenceSplitter(chunk_size=512),
        TitleExtractor(nodes=5),  # Extract title from first 5 nodes
        QuestionsAnsweredExtractor(questions=3),  # What questions does this answer?
        SummaryExtractor(summaries=["self"]),  # Generate summary
        KeywordExtractor(keywords=5),  # Extract keywords
        Settings.embed_model,  # Generate embeddings
    ]
)

nodes = pipeline.run(documents=documents)
# Each node now has rich metadata!


# ===================
# EVALUATION
# ===================

from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    CorrectnessEvaluator
)

# Create evaluators
faithfulness_evaluator = FaithfulnessEvaluator()
relevancy_evaluator = RelevancyEvaluator()

# Evaluate a response
query = "What is LlamaIndex?"
response = query_engine.query(query)

# Check if response is faithful to retrieved context
faithfulness_result = faithfulness_evaluator.evaluate_response(
    query=query,
    response=response
)
print(f"Faithful: {faithfulness_result.passing}")

# Check if response is relevant to query
relevancy_result = relevancy_evaluator.evaluate_response(
    query=query,
    response=response
)
print(f"Relevant: {relevancy_result.passing}")


# ===================
# OBSERVABILITY
# ===================

import llama_index.core

# Enable debug logging
llama_index.core.set_global_handler("simple")

# Or use callback manager for custom handling
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler

llama_debug = LlamaDebugHandler(print_trace_on_end=True)
callback_manager = CallbackManager([llama_debug])

Settings.callback_manager = callback_manager

# Now all operations are logged
response = query_engine.query("test query")

# View trace
print(llama_debug.get_event_pairs())
"""

    print(advanced_code)


# =============================================================================
# PART 7: LLAMAINDEX + LANGCHAIN
# =============================================================================

def llamaindex_langchain():
    """
    Using LlamaIndex with LangChain.
    """

    print("\nLLAMAINDEX + LANGCHAIN INTEGRATION")
    print("=" * 60)

    integration_code = """
# ===================
# USE LLAMAINDEX INDEX AS LANGCHAIN RETRIEVER
# ===================

from llama_index.core import VectorStoreIndex
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Create LlamaIndex index
index = VectorStoreIndex.from_documents(documents)

# Convert to LangChain retriever
retriever = index.as_retriever(similarity_top_k=5)

# Use in LangChain chain
llm = ChatOpenAI(model="gpt-4o-mini")

prompt = ChatPromptTemplate.from_template(\"\"\"
Answer based on the context:

Context: {context}

Question: {question}

Answer:
\"\"\")

def format_docs(docs):
    return "\\n\\n".join(doc.text for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

response = chain.invoke("What is this about?")


# ===================
# USE LANGCHAIN TOOLS IN LLAMAINDEX
# ===================

from llama_index.core.tools import FunctionTool
from langchain_community.tools import DuckDuckGoSearchRun

# Create LangChain tool
search = DuckDuckGoSearchRun()

# Wrap as LlamaIndex tool
search_tool = FunctionTool.from_defaults(
    fn=search.run,
    name="web_search",
    description="Search the web for current information"
)

# Use in LlamaIndex agent
from llama_index.core.agent import ReActAgent

agent = ReActAgent.from_tools(
    tools=[search_tool],
    verbose=True
)


# ===================
# BEST OF BOTH WORLDS
# ===================

# Pattern: LlamaIndex for indexing, LangChain for orchestration

# 1. Use LlamaIndex for document processing and indexing
from llama_index.core import VectorStoreIndex
from llama_index.core.node_parser import SemanticSplitterNodeParser

# Advanced parsing with LlamaIndex
parser = SemanticSplitterNodeParser(embed_model=embed_model)
nodes = parser.get_nodes_from_documents(documents)
index = VectorStoreIndex(nodes)

# 2. Use LlamaIndex retriever in LangChain agent
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool

# Wrap LlamaIndex query engine as LangChain tool
def query_knowledge_base(query: str) -> str:
    response = index.as_query_engine().query(query)
    return str(response)

kb_tool = Tool(
    name="knowledge_base",
    func=query_knowledge_base,
    description="Query the internal knowledge base for company information"
)

# 3. Create LangChain agent with multiple tools
tools = [kb_tool, search_tool, calculator_tool]
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)
"""

    print(integration_code)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 6.5: LLAMAINDEX DEEP DIVE")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: Basics")
    print("=" * 70)
    llamaindex_basics()

    print("\n" + "=" * 70)
    print("PART 2: Advanced Indexes")
    print("=" * 70)
    advanced_indexes()

    print("\n" + "=" * 70)
    print("PART 3: Custom Retrievers")
    print("=" * 70)
    custom_retrievers()

    print("\n" + "=" * 70)
    print("PART 4: Query Engines")
    print("=" * 70)
    query_engines()

    print("\n" + "=" * 70)
    print("PART 5: Advanced Features")
    print("=" * 70)
    advanced_features()

    print("\n" + "=" * 70)
    print("PART 6: LlamaIndex + LangChain")
    print("=" * 70)
    llamaindex_langchain()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. LLAMAINDEX STRENGTHS:
       - Excellent for document Q&A
       - Advanced indexing (tree, graph, keyword)
       - Built-in evaluation
       - Simpler RAG setup

    2. INDEX TYPES:
       - VectorStoreIndex: Default, similarity search
       - TreeIndex: Hierarchical summarization
       - KeywordTableIndex: Keyword extraction
       - ComposableGraph: Combine multiple indexes

    3. QUERY ENGINES:
       - Router: Routes to appropriate sub-engine
       - SubQuestion: Decomposes complex queries
       - Chat: Maintains conversation context

    4. ADVANCED FEATURES:
       - Semantic chunking
       - Automatic metadata extraction
       - Built-in evaluation (faithfulness, relevancy)

    5. USE WITH LANGCHAIN:
       - LlamaIndex for indexing/retrieval
       - LangChain for agents/orchestration
       - Best of both worlds!

    NEXT: Module 6.6 - Agentic RAG
    """)
