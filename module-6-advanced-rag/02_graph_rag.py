"""
Module 6.2: Graph RAG - Knowledge Graphs + RAG
==============================================

This module covers integrating knowledge graphs with RAG systems
for better relationship understanding and multi-hop reasoning.

Learning Objectives:
- Understand when to use Graph RAG vs traditional RAG
- Build knowledge graphs from documents
- Query graphs for context retrieval
- Combine graph traversal with vector search

Prerequisites:
- Basic RAG pipeline (Module 1)
- pip install neo4j langchain networkx pyvis
"""

from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass

# =============================================================================
# PART 1: WHY GRAPH RAG?
# =============================================================================

"""
GRAPH RAG: WHEN RELATIONSHIPS MATTER
====================================

Traditional RAG: Good at finding similar content
Graph RAG: Good at understanding relationships

Example question: "Who are the competitors of companies that Apple has acquired?"

Traditional RAG would:
1. Search for documents about Apple acquisitions
2. Maybe find some competitor info if lucky
3. Struggle to connect the dots

Graph RAG would:
1. Find "Apple" node
2. Follow "acquired" edges to acquired companies
3. Follow "competitor" edges from each to find competitors
4. Return structured, complete answer

┌─────────────────────────────────────────────────────────────────────────────┐
│                    GRAPH RAG ARCHITECTURE                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Documents                                                                  │
│       │                                                                      │
│       ▼                                                                      │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │           ENTITY & RELATIONSHIP EXTRACTION                       │       │
│   │   "Apple acquired Beats" → (Apple)-[ACQUIRED]->(Beats)          │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│       │                                                                      │
│       ├──────────────────┬──────────────────┐                               │
│       ▼                  ▼                  ▼                               │
│   ┌─────────┐       ┌─────────┐       ┌─────────┐                          │
│   │ Vector  │       │  Graph  │       │  Text   │                          │
│   │  Store  │       │   DB    │       │ Chunks  │                          │
│   │(semantic│       │(Neo4j)  │       │         │                          │
│   │ search) │       │         │       │         │                          │
│   └─────────┘       └─────────┘       └─────────┘                          │
│       │                  │                  │                               │
│       └──────────────────┼──────────────────┘                               │
│                          ▼                                                   │
│   ┌─────────────────────────────────────────────────────────────────┐       │
│   │                    HYBRID RETRIEVAL                              │       │
│   │   1. Vector search for semantic similarity                       │       │
│   │   2. Graph traversal for relationships                          │       │
│   │   3. Combine for comprehensive context                          │       │
│   └─────────────────────────────────────────────────────────────────┘       │
│                          │                                                   │
│                          ▼                                                   │
│                        LLM                                                   │
│                          │                                                   │
│                          ▼                                                   │
│                    Response with reasoning                                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

WHEN TO USE GRAPH RAG:
- Multi-hop reasoning ("Who reports to the CEO's direct reports?")
- Relationship queries ("What companies compete with our partners?")
- Entity-centric data (people, companies, products)
- When you need explainable paths

WHEN NOT TO USE:
- Simple semantic search suffices
- No clear entity/relationship structure
- Real-time requirements (graph queries can be slow)
"""


# =============================================================================
# PART 2: BUILDING A KNOWLEDGE GRAPH
# =============================================================================

def entity_extraction():
    """
    Extract entities and relationships from text.
    """

    print("ENTITY & RELATIONSHIP EXTRACTION")
    print("=" * 60)

    extraction_code = """
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List
import json

# Define entity and relationship schemas
class Entity(BaseModel):
    name: str = Field(description="The name of the entity")
    type: str = Field(description="The type (Person, Company, Product, etc.)")
    properties: dict = Field(default_factory=dict, description="Additional properties")

class Relationship(BaseModel):
    source: str = Field(description="Source entity name")
    target: str = Field(description="Target entity name")
    type: str = Field(description="Relationship type (WORKS_FOR, ACQUIRED, etc.)")
    properties: dict = Field(default_factory=dict)

class KnowledgeGraph(BaseModel):
    entities: List[Entity]
    relationships: List[Relationship]


class EntityExtractor:
    \"\"\"
    Extract entities and relationships from text using LLM.
    \"\"\"

    def __init__(self, llm=None):
        self.llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)

        self.prompt = ChatPromptTemplate.from_template(\"\"\"
Extract all entities and relationships from the following text.

Entity types: Person, Company, Product, Technology, Location, Event
Relationship types: WORKS_FOR, ACQUIRED, FOUNDED, LOCATED_IN, COMPETES_WITH,
                    PARTNERS_WITH, DEVELOPED, USES, REPORTS_TO

Text:
{text}

Return a JSON object with:
{{
  "entities": [
    {{"name": "...", "type": "...", "properties": {{}}}}
  ],
  "relationships": [
    {{"source": "...", "target": "...", "type": "...", "properties": {{}}}}
  ]
}}

JSON:
\"\"\")

    def extract(self, text: str) -> KnowledgeGraph:
        \"\"\"Extract entities and relationships from text.\"\"\"
        chain = self.prompt | self.llm

        result = chain.invoke({"text": text})

        try:
            data = json.loads(result.content)
            return KnowledgeGraph(**data)
        except:
            return KnowledgeGraph(entities=[], relationships=[])

    def extract_batch(self, texts: List[str]) -> KnowledgeGraph:
        \"\"\"Extract from multiple texts and merge.\"\"\"
        all_entities = {}
        all_relationships = []

        for text in texts:
            kg = self.extract(text)

            # Merge entities (deduplicate by name)
            for entity in kg.entities:
                if entity.name not in all_entities:
                    all_entities[entity.name] = entity

            # Add relationships
            all_relationships.extend(kg.relationships)

        return KnowledgeGraph(
            entities=list(all_entities.values()),
            relationships=all_relationships
        )


# Usage
extractor = EntityExtractor()

text = \"\"\"
Apple Inc., founded by Steve Jobs and Steve Wozniak, acquired Beats Electronics
in 2014 for $3 billion. Beats was founded by Dr. Dre and Jimmy Iovine.
Apple's main competitors include Samsung and Google. The company is
headquartered in Cupertino, California.
\"\"\"

kg = extractor.extract(text)

print("Entities:")
for e in kg.entities:
    print(f"  ({e.name}:{e.type})")

print("\\nRelationships:")
for r in kg.relationships:
    print(f"  ({r.source})-[{r.type}]->({r.target})")

# Output:
# Entities:
#   (Apple Inc.:Company)
#   (Steve Jobs:Person)
#   (Steve Wozniak:Person)
#   (Beats Electronics:Company)
#   (Dr. Dre:Person)
#   (Samsung:Company)
#   (Google:Company)
#   (Cupertino:Location)
#
# Relationships:
#   (Steve Jobs)-[FOUNDED]->(Apple Inc.)
#   (Steve Wozniak)-[FOUNDED]->(Apple Inc.)
#   (Apple Inc.)-[ACQUIRED]->(Beats Electronics)
#   (Dr. Dre)-[FOUNDED]->(Beats Electronics)
#   (Apple Inc.)-[COMPETES_WITH]->(Samsung)
#   (Apple Inc.)-[COMPETES_WITH]->(Google)
#   (Apple Inc.)-[LOCATED_IN]->(Cupertino)
"""

    print(extraction_code)


# =============================================================================
# PART 3: NEO4J GRAPH DATABASE
# =============================================================================

def neo4j_setup():
    """
    Store knowledge graph in Neo4j.
    """

    print("\nNEO4J GRAPH DATABASE")
    print("=" * 60)

    neo4j_code = """
from neo4j import GraphDatabase
from typing import List, Dict

class Neo4jGraphStore:
    \"\"\"
    Store and query knowledge graphs in Neo4j.

    Setup Neo4j:
    1. Docker: docker run -p 7474:7474 -p 7687:7687 neo4j
    2. Or use Neo4j Aura (cloud): https://neo4j.com/cloud/aura/
    \"\"\"

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def create_entity(self, name: str, entity_type: str, properties: dict = None):
        \"\"\"Create or merge an entity node.\"\"\"
        props = properties or {}
        props['name'] = name

        query = f\"\"\"
        MERGE (n:{entity_type} {{name: $name}})
        SET n += $properties
        RETURN n
        \"\"\"

        with self.driver.session() as session:
            session.run(query, name=name, properties=props)

    def create_relationship(
        self,
        source: str,
        target: str,
        rel_type: str,
        properties: dict = None
    ):
        \"\"\"Create a relationship between entities.\"\"\"
        props = properties or {}

        query = f\"\"\"
        MATCH (a {{name: $source}})
        MATCH (b {{name: $target}})
        MERGE (a)-[r:{rel_type}]->(b)
        SET r += $properties
        RETURN r
        \"\"\"

        with self.driver.session() as session:
            session.run(query, source=source, target=target, properties=props)

    def load_knowledge_graph(self, kg: KnowledgeGraph):
        \"\"\"Load a complete knowledge graph.\"\"\"
        # Create entities
        for entity in kg.entities:
            self.create_entity(entity.name, entity.type, entity.properties)

        # Create relationships
        for rel in kg.relationships:
            self.create_relationship(rel.source, rel.target, rel.type, rel.properties)

    def query_neighbors(self, entity_name: str, depth: int = 1) -> List[Dict]:
        \"\"\"Get all connected entities within N hops.\"\"\"
        query = f\"\"\"
        MATCH path = (n {{name: $name}})-[*1..{depth}]-(connected)
        RETURN connected.name as name, labels(connected)[0] as type,
               [r in relationships(path) | type(r)] as relationships
        \"\"\"

        with self.driver.session() as session:
            result = session.run(query, name=entity_name)
            return [dict(record) for record in result]

    def query_path(self, source: str, target: str, max_depth: int = 4) -> List[Dict]:
        \"\"\"Find shortest path between two entities.\"\"\"
        query = f\"\"\"
        MATCH path = shortestPath((a {{name: $source}})-[*..{max_depth}]-(b {{name: $target}}))
        RETURN [n in nodes(path) | n.name] as nodes,
               [r in relationships(path) | type(r)] as relationships
        \"\"\"

        with self.driver.session() as session:
            result = session.run(query, source=source, target=target)
            return [dict(record) for record in result]

    def query_cypher(self, cypher_query: str, params: dict = None) -> List[Dict]:
        \"\"\"Run arbitrary Cypher query.\"\"\"
        with self.driver.session() as session:
            result = session.run(cypher_query, params or {})
            return [dict(record) for record in result]


# Usage
graph_store = Neo4jGraphStore(
    uri="bolt://localhost:7687",
    user="neo4j",
    password="password"
)

# Load knowledge graph
graph_store.load_knowledge_graph(kg)

# Query: Who did Apple acquire?
results = graph_store.query_cypher(\"\"\"
    MATCH (a:Company {name: 'Apple Inc.'})-[:ACQUIRED]->(b)
    RETURN b.name as acquired_company
\"\"\")
# [{'acquired_company': 'Beats Electronics'}]

# Query: Path from Steve Jobs to Dr. Dre
path = graph_store.query_path("Steve Jobs", "Dr. Dre")
# [{'nodes': ['Steve Jobs', 'Apple Inc.', 'Beats Electronics', 'Dr. Dre'],
#   'relationships': ['FOUNDED', 'ACQUIRED', 'FOUNDED']}]

graph_store.close()
"""

    print(neo4j_code)


# =============================================================================
# PART 4: GRAPH RAG RETRIEVAL
# =============================================================================

def graph_rag_retrieval():
    """
    Combine graph queries with RAG.
    """

    print("\nGRAPH RAG RETRIEVAL")
    print("=" * 60)

    graph_rag_code = """
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma

class GraphRAGRetriever:
    \"\"\"
    Combine graph traversal with vector search for comprehensive retrieval.

    Strategy:
    1. Identify entities in query
    2. Retrieve graph context (neighbors, paths)
    3. Retrieve semantically similar text chunks
    4. Combine both for LLM context
    \"\"\"

    def __init__(self, graph_store, vectorstore, llm=None):
        self.graph = graph_store
        self.vectorstore = vectorstore
        self.llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)

        # Entity extraction prompt
        self.entity_prompt = ChatPromptTemplate.from_template(\"\"\"
Extract the main entities (people, companies, products) from this query.
Return as comma-separated list.

Query: {query}

Entities:
\"\"\")

    def extract_query_entities(self, query: str) -> List[str]:
        \"\"\"Extract entities mentioned in the query.\"\"\"
        chain = self.entity_prompt | self.llm
        result = chain.invoke({"query": query})
        entities = [e.strip() for e in result.content.split(",")]
        return entities

    def get_graph_context(self, entities: List[str], depth: int = 2) -> str:
        \"\"\"Get context from graph for mentioned entities.\"\"\"
        context_parts = []

        for entity in entities:
            # Get neighbors
            neighbors = self.graph.query_neighbors(entity, depth=depth)

            if neighbors:
                context_parts.append(f"\\nInformation about {entity}:")
                for n in neighbors:
                    rels = " -> ".join(n.get('relationships', []))
                    context_parts.append(f"  - Connected to {n['name']} ({n['type']}) via {rels}")

        return "\\n".join(context_parts)

    def get_vector_context(self, query: str, k: int = 5) -> str:
        \"\"\"Get context from vector search.\"\"\"
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\\n\\n".join([doc.page_content for doc in docs])

    def retrieve(self, query: str, graph_depth: int = 2, vector_k: int = 5) -> dict:
        \"\"\"
        Retrieve context from both graph and vector store.
        \"\"\"
        # Extract entities from query
        entities = self.extract_query_entities(query)
        print(f"[GraphRAG] Identified entities: {entities}")

        # Get graph context
        graph_context = self.get_graph_context(entities, depth=graph_depth)
        print(f"[GraphRAG] Graph context length: {len(graph_context)} chars")

        # Get vector context
        vector_context = self.get_vector_context(query, k=vector_k)
        print(f"[GraphRAG] Vector context length: {len(vector_context)} chars")

        return {
            "entities": entities,
            "graph_context": graph_context,
            "vector_context": vector_context,
            "combined_context": f\"\"\"
Graph-based knowledge:
{graph_context}

Document excerpts:
{vector_context}
\"\"\"
        }


class GraphRAGChain:
    \"\"\"
    Complete Graph RAG chain with answer generation.
    \"\"\"

    def __init__(self, graph_store, vectorstore, llm=None):
        self.retriever = GraphRAGRetriever(graph_store, vectorstore, llm)
        self.llm = llm or ChatOpenAI(model="gpt-4o-mini")

        self.qa_prompt = ChatPromptTemplate.from_template(\"\"\"
Answer the question using the provided context. The context includes:
1. Graph-based knowledge showing entity relationships
2. Relevant document excerpts

When using graph relationships, explain the connection path.

Context:
{context}

Question: {question}

Answer:
\"\"\")

    def invoke(self, query: str) -> dict:
        \"\"\"Run the complete Graph RAG pipeline.\"\"\"
        # Retrieve context
        retrieval = self.retriever.retrieve(query)

        # Generate answer
        chain = self.qa_prompt | self.llm
        response = chain.invoke({
            "context": retrieval["combined_context"],
            "question": query
        })

        return {
            "answer": response.content,
            "entities": retrieval["entities"],
            "graph_context": retrieval["graph_context"],
            "vector_context": retrieval["vector_context"]
        }


# Usage
graph_rag = GraphRAGChain(graph_store, vectorstore)

# Multi-hop question that benefits from graph
query = "Who are the competitors of companies that Apple has acquired?"

result = graph_rag.invoke(query)
print(result["answer"])

# The graph helps connect:
# Apple -> acquired -> Beats -> competitors -> ???
# Without the graph, this would require multiple lucky document matches
"""

    print(graph_rag_code)


# =============================================================================
# PART 5: USING LANGCHAIN GRAPH INTEGRATIONS
# =============================================================================

def langchain_graph_integration():
    """
    Use LangChain's built-in graph integrations.
    """

    print("\nLANGCHAIN GRAPH INTEGRATIONS")
    print("=" * 60)

    langchain_code = """
from langchain_community.graphs import Neo4jGraph
from langchain_community.chains import GraphCypherQAChain
from langchain_openai import ChatOpenAI

# Initialize Neo4j connection using LangChain
graph = Neo4jGraph(
    url="bolt://localhost:7687",
    username="neo4j",
    password="password"
)

# Print graph schema
print(graph.schema)
# Node properties:
#   Company {name: STRING}
#   Person {name: STRING}
# Relationships:
#   (:Person)-[:FOUNDED]->(:Company)
#   (:Company)-[:ACQUIRED]->(:Company)
#   (:Company)-[:COMPETES_WITH]->(:Company)

# Create QA chain that translates questions to Cypher
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

cypher_chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True  # Required for arbitrary Cypher
)

# Ask questions in natural language
result = cypher_chain.invoke({"query": "Who founded Apple?"})
print(result["result"])
# "Steve Jobs and Steve Wozniak founded Apple"

# The chain automatically:
# 1. Converts question to Cypher: MATCH (p:Person)-[:FOUNDED]->(c:Company {name: 'Apple'}) RETURN p.name
# 2. Runs the query
# 3. Formats the result as natural language


# Custom Cypher QA with more control
from langchain_core.prompts import PromptTemplate

CYPHER_TEMPLATE = \"\"\"
You are a Neo4j Cypher expert. Convert the question to a Cypher query.

Schema:
{schema}

Question: {question}

Cypher query (only return the query, no explanation):
\"\"\"

cypher_prompt = PromptTemplate(
    template=CYPHER_TEMPLATE,
    input_variables=["schema", "question"]
)

custom_chain = GraphCypherQAChain.from_llm(
    llm=llm,
    graph=graph,
    cypher_prompt=cypher_prompt,
    verbose=True,
    allow_dangerous_requests=True
)
"""

    print(langchain_code)


# =============================================================================
# PART 6: IN-MEMORY GRAPH WITH NETWORKX
# =============================================================================

def networkx_graph():
    """
    Use NetworkX for simple in-memory graph operations.
    """

    print("\nNETWORKX FOR SIMPLE GRAPHS")
    print("=" * 60)

    networkx_code = """
import networkx as nx
from typing import List, Dict, Tuple

class SimpleGraphRAG:
    \"\"\"
    Lightweight Graph RAG using NetworkX.
    Good for prototyping or small graphs.
    \"\"\"

    def __init__(self):
        self.graph = nx.DiGraph()  # Directed graph
        self.entity_texts = {}  # entity -> source text chunks

    def add_entity(self, name: str, entity_type: str, text_chunk: str = None):
        \"\"\"Add an entity node.\"\"\"
        self.graph.add_node(name, type=entity_type)
        if text_chunk:
            if name not in self.entity_texts:
                self.entity_texts[name] = []
            self.entity_texts[name].append(text_chunk)

    def add_relationship(self, source: str, target: str, rel_type: str):
        \"\"\"Add a relationship edge.\"\"\"
        self.graph.add_edge(source, target, type=rel_type)

    def get_neighbors(self, entity: str, depth: int = 1) -> List[str]:
        \"\"\"Get neighbors within N hops.\"\"\"
        if entity not in self.graph:
            return []

        neighbors = set()
        current_level = {entity}

        for _ in range(depth):
            next_level = set()
            for node in current_level:
                # Outgoing edges
                next_level.update(self.graph.successors(node))
                # Incoming edges
                next_level.update(self.graph.predecessors(node))
            neighbors.update(next_level)
            current_level = next_level

        neighbors.discard(entity)
        return list(neighbors)

    def get_path(self, source: str, target: str) -> List[str]:
        \"\"\"Find shortest path between entities.\"\"\"
        try:
            # Try directed path first
            path = nx.shortest_path(self.graph, source, target)
            return path
        except nx.NetworkXNoPath:
            try:
                # Try undirected
                undirected = self.graph.to_undirected()
                path = nx.shortest_path(undirected, source, target)
                return path
            except:
                return []

    def get_subgraph(self, entities: List[str], depth: int = 1) -> nx.DiGraph:
        \"\"\"Get subgraph around specified entities.\"\"\"
        all_nodes = set(entities)

        for entity in entities:
            neighbors = self.get_neighbors(entity, depth)
            all_nodes.update(neighbors)

        return self.graph.subgraph(all_nodes)

    def get_context(self, entities: List[str]) -> str:
        \"\"\"Get text context for entities.\"\"\"
        context_parts = []

        for entity in entities:
            # Get entity info
            if entity in self.graph:
                node_data = self.graph.nodes[entity]
                context_parts.append(f"{entity} ({node_data.get('type', 'Entity')})")

                # Get relationships
                for _, target, data in self.graph.out_edges(entity, data=True):
                    context_parts.append(f"  - {data.get('type', 'RELATED_TO')} -> {target}")

                for source, _, data in self.graph.in_edges(entity, data=True):
                    context_parts.append(f"  - {source} {data.get('type', 'RELATED_TO')} -> {entity}")

            # Get associated text chunks
            if entity in self.entity_texts:
                context_parts.append(f"  Source texts:")
                for text in self.entity_texts[entity][:2]:  # Limit to 2
                    context_parts.append(f"    \"{text[:100]}...\"")

        return "\\n".join(context_parts)

    def visualize(self, filename: str = "graph.html"):
        \"\"\"Create interactive visualization.\"\"\"
        from pyvis.network import Network

        net = Network(height="600px", width="100%", directed=True)

        # Add nodes with colors by type
        type_colors = {
            "Person": "#ff6b6b",
            "Company": "#4ecdc4",
            "Product": "#45b7d1",
            "Location": "#96ceb4"
        }

        for node, data in self.graph.nodes(data=True):
            color = type_colors.get(data.get("type"), "#gray")
            net.add_node(node, label=node, color=color, title=data.get("type", ""))

        # Add edges
        for source, target, data in self.graph.edges(data=True):
            net.add_edge(source, target, label=data.get("type", ""))

        net.save_graph(filename)
        print(f"Graph visualization saved to {filename}")


# Usage
graph = SimpleGraphRAG()

# Build graph from extracted knowledge
graph.add_entity("Apple", "Company", "Apple Inc. is a technology company...")
graph.add_entity("Steve Jobs", "Person", "Steve Jobs was a co-founder...")
graph.add_entity("Beats", "Company", "Beats Electronics is an audio company...")

graph.add_relationship("Steve Jobs", "Apple", "FOUNDED")
graph.add_relationship("Apple", "Beats", "ACQUIRED")

# Query
neighbors = graph.get_neighbors("Apple", depth=1)
print(f"Apple's neighbors: {neighbors}")  # ['Steve Jobs', 'Beats']

path = graph.get_path("Steve Jobs", "Beats")
print(f"Path: {' -> '.join(path)}")  # Steve Jobs -> Apple -> Beats

context = graph.get_context(["Apple", "Beats"])
print(context)

# Visualize
graph.visualize("company_graph.html")
"""

    print(networkx_code)


# =============================================================================
# PART 7: COMPLETE GRAPH RAG EXAMPLE
# =============================================================================

def complete_example():
    """
    Complete Graph RAG implementation.
    """

    print("\nCOMPLETE GRAPH RAG EXAMPLE")
    print("=" * 60)

    complete_code = """
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
import networkx as nx

class ProductionGraphRAG:
    \"\"\"
    Production-ready Graph RAG system.

    Combines:
    1. Entity extraction from documents
    2. Graph storage and querying
    3. Vector similarity search
    4. LLM for answer generation
    \"\"\"

    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.embeddings = OpenAIEmbeddings()
        self.vectorstore = Chroma(embedding_function=self.embeddings)
        self.graph = nx.DiGraph()
        self.entity_extractor = EntityExtractor(self.llm)

    def ingest_documents(self, documents: List[str]):
        \"\"\"Process documents and build both graph and vector store.\"\"\"
        for doc in documents:
            # Add to vector store
            self.vectorstore.add_texts([doc])

            # Extract and add to graph
            kg = self.entity_extractor.extract(doc)
            for entity in kg.entities:
                self.graph.add_node(
                    entity.name,
                    type=entity.type,
                    source_doc=doc[:200]
                )
            for rel in kg.relationships:
                self.graph.add_edge(
                    rel.source,
                    rel.target,
                    type=rel.type
                )

        print(f"Ingested {len(documents)} documents")
        print(f"Graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")

    def query(self, question: str) -> dict:
        \"\"\"Answer question using both graph and vector context.\"\"\"

        # 1. Extract entities from question
        entities = self._extract_entities(question)

        # 2. Get graph context
        graph_context = self._get_graph_context(entities)

        # 3. Get vector context
        vector_docs = self.vectorstore.similarity_search(question, k=3)
        vector_context = "\\n".join([d.page_content for d in vector_docs])

        # 4. Generate answer
        prompt = ChatPromptTemplate.from_template(\"\"\"
Use the following context to answer the question.

Knowledge Graph Context:
{graph_context}

Document Context:
{vector_context}

Question: {question}

Provide a comprehensive answer. If the graph shows relationships,
explain the connection path.

Answer:
\"\"\")

        chain = prompt | self.llm
        response = chain.invoke({
            "graph_context": graph_context,
            "vector_context": vector_context,
            "question": question
        })

        return {
            "answer": response.content,
            "entities_found": entities,
            "graph_nodes_used": len(entities),
            "vector_docs_used": len(vector_docs)
        }

    def _extract_entities(self, text: str) -> List[str]:
        \"\"\"Extract entity names from text.\"\"\"
        # Match against known graph entities
        known_entities = set(self.graph.nodes())
        found = []
        text_lower = text.lower()

        for entity in known_entities:
            if entity.lower() in text_lower:
                found.append(entity)

        return found

    def _get_graph_context(self, entities: List[str], depth: int = 2) -> str:
        \"\"\"Build context from graph for given entities.\"\"\"
        context_parts = []

        for entity in entities:
            if entity not in self.graph:
                continue

            # Entity info
            node_data = self.graph.nodes[entity]
            context_parts.append(f"\\n{entity} ({node_data.get('type', 'Entity')})")

            # Get neighbors within depth
            try:
                neighbors = nx.single_source_shortest_path_length(
                    self.graph, entity, cutoff=depth
                )
                for neighbor, dist in neighbors.items():
                    if neighbor != entity:
                        # Find relationship
                        if self.graph.has_edge(entity, neighbor):
                            rel = self.graph.edges[entity, neighbor].get('type', 'RELATED')
                            context_parts.append(f"  -{rel}-> {neighbor}")
                        elif self.graph.has_edge(neighbor, entity):
                            rel = self.graph.edges[neighbor, entity].get('type', 'RELATED')
                            context_parts.append(f"  <-{rel}- {neighbor}")
            except nx.NetworkXError:
                pass

        return "\\n".join(context_parts) if context_parts else "No graph context found."


# Example usage
rag = ProductionGraphRAG()

# Ingest company data
documents = [
    \"\"\"Apple Inc., headquartered in Cupertino, was founded by Steve Jobs,
    Steve Wozniak, and Ronald Wayne in 1976. The company designs and sells
    consumer electronics including the iPhone and Mac computers.\"\"\",

    \"\"\"In 2014, Apple acquired Beats Electronics for approximately $3 billion.
    Beats was founded by Dr. Dre and Jimmy Iovine and is known for its
    headphones and streaming service.\"\"\",

    \"\"\"Apple's main competitors in the smartphone market include Samsung,
    Google (with its Pixel phones), and Huawei. In the computer market,
    they compete with Microsoft, Dell, and HP.\"\"\",
]

rag.ingest_documents(documents)

# Query that benefits from graph
result = rag.query("Who founded the company that Apple acquired?")
print(result["answer"])
# "Apple acquired Beats Electronics, which was founded by Dr. Dre and Jimmy Iovine."
"""

    print(complete_code)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 6.2: GRAPH RAG - KNOWLEDGE GRAPHS + RAG")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: Entity Extraction")
    print("=" * 70)
    entity_extraction()

    print("\n" + "=" * 70)
    print("PART 2: Neo4j Graph Database")
    print("=" * 70)
    neo4j_setup()

    print("\n" + "=" * 70)
    print("PART 3: Graph RAG Retrieval")
    print("=" * 70)
    graph_rag_retrieval()

    print("\n" + "=" * 70)
    print("PART 4: LangChain Graph Integration")
    print("=" * 70)
    langchain_graph_integration()

    print("\n" + "=" * 70)
    print("PART 5: NetworkX for Simple Graphs")
    print("=" * 70)
    networkx_graph()

    print("\n" + "=" * 70)
    print("PART 6: Complete Example")
    print("=" * 70)
    complete_example()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. USE GRAPH RAG WHEN:
       - Questions involve relationships ("who works for", "what competes with")
       - Multi-hop reasoning required
       - Data has clear entity structure

    2. ENTITY EXTRACTION:
       - Use LLM to extract entities and relationships
       - Define clear entity/relationship types for your domain
       - Store source text chunks with entities

    3. GRAPH DATABASES:
       - Neo4j: Production-ready, powerful Cypher queries
       - NetworkX: Lightweight, good for prototyping
       - LangChain integrations make it easy

    4. HYBRID RETRIEVAL:
       - Combine graph traversal with vector search
       - Graph for relationships, vectors for semantics
       - Let LLM synthesize both contexts

    5. VISUALIZATION:
       - PyVis for interactive HTML graphs
       - Helps debug and understand your knowledge graph

    NEXT: Module 6.3 - Multimodal RAG
    """)
