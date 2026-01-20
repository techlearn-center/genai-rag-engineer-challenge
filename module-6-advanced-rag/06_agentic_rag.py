"""
Module 6.6: Agentic RAG - Multi-Agent Systems
==============================================

This module covers building RAG systems with agentic capabilities:
planning, reflection, multi-agent collaboration, and autonomous retrieval.

Learning Objectives:
- Understand agentic RAG patterns
- Implement self-correcting RAG with reflection
- Build multi-agent RAG systems
- Create autonomous research agents

Prerequisites:
- Basic RAG (Module 1)
- LangChain agents (Module 2)
- pip install langchain langgraph langchain-openai
"""

from typing import List, Dict, Optional, Annotated, TypedDict
from dataclasses import dataclass

# =============================================================================
# PART 1: WHAT IS AGENTIC RAG?
# =============================================================================

"""
AGENTIC RAG: BEYOND SIMPLE RETRIEVE-AND-GENERATE
=================================================

Traditional RAG: Query → Retrieve → Generate (single pass)

Agentic RAG: Query → Plan → Retrieve → Reflect → Iterate → Generate

┌─────────────────────────────────────────────────────────────────────────────┐
│                    AGENTIC RAG PATTERNS                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  1. SELF-CORRECTING RAG                                                     │
│     Query → Retrieve → Generate → Check → Retry if needed                   │
│     • Detects hallucinations                                                │
│     • Improves retrieval if answer is poor                                  │
│                                                                              │
│  2. ADAPTIVE RAG                                                            │
│     Query → Classify → Route to appropriate strategy                        │
│     • Simple queries: direct retrieval                                      │
│     • Complex queries: decomposition + multi-step                           │
│                                                                              │
│  3. CORRECTIVE RAG (CRAG)                                                   │
│     Query → Retrieve → Grade docs → Web search if needed                    │
│     • Falls back to web search for poor retrieval                           │
│     • Transforms queries for better results                                 │
│                                                                              │
│  4. SELF-RAG                                                                │
│     Model decides when to retrieve and evaluates own output                 │
│     • Retrieval on demand                                                   │
│     • Self-assessment of response quality                                   │
│                                                                              │
│  5. MULTI-AGENT RAG                                                         │
│     Specialized agents collaborate on complex queries                       │
│     • Researcher agent: gathers information                                 │
│     • Critic agent: evaluates quality                                       │
│     • Writer agent: synthesizes response                                    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""


# =============================================================================
# PART 2: SELF-CORRECTING RAG
# =============================================================================

def self_correcting_rag():
    """
    RAG that checks and corrects its own output.
    """

    print("SELF-CORRECTING RAG")
    print("=" * 60)

    corrective_code = """
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from pydantic import BaseModel, Field

class SelfCorrectingRAG:
    \"\"\"
    RAG that:
    1. Generates initial answer
    2. Checks if answer is grounded in retrieved docs
    3. Retries with better retrieval if needed
    \"\"\"

    def __init__(self, vectorstore: Chroma, max_retries: int = 2):
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.max_retries = max_retries

        # Answer generation prompt
        self.answer_prompt = ChatPromptTemplate.from_template(\"\"\"
Answer the question based ONLY on the following context.
If you cannot answer from the context, say "I cannot answer this from the provided context."

Context:
{context}

Question: {question}

Answer:
\"\"\")

        # Grounding check prompt
        self.grounding_prompt = ChatPromptTemplate.from_template(\"\"\"
Evaluate if the answer is fully supported by the context.

Context:
{context}

Question: {question}

Answer: {answer}

Evaluate:
1. Is every claim in the answer supported by the context? (yes/no)
2. Does the answer contain any information not in the context? (yes/no)
3. Confidence score (0-10)
4. If not grounded, what information is missing?

Return JSON:
{{"grounded": true/false, "confidence": 0-10, "missing_info": "..." or null}}
\"\"\")

        # Query rewrite prompt
        self.rewrite_prompt = ChatPromptTemplate.from_template(\"\"\"
The initial search didn't find good results for this question.
Rewrite the query to find more relevant documents.

Original question: {question}

Issues with current results: {issues}

Rewritten query (be more specific or use different terms):
\"\"\")

    def query(self, question: str) -> dict:
        \"\"\"Query with self-correction loop.\"\"\"
        current_query = question
        attempt = 0

        while attempt < self.max_retries:
            attempt += 1
            print(f"\\n[Attempt {attempt}] Query: {current_query}")

            # Retrieve
            docs = self.vectorstore.similarity_search(current_query, k=5)
            context = "\\n\\n".join([doc.page_content for doc in docs])

            # Generate answer
            answer_chain = self.answer_prompt | self.llm | StrOutputParser()
            answer = answer_chain.invoke({"context": context, "question": question})
            print(f"[Attempt {attempt}] Answer: {answer[:100]}...")

            # Check grounding
            grounding_check = self._check_grounding(context, question, answer)
            print(f"[Attempt {attempt}] Grounded: {grounding_check['grounded']}, "
                  f"Confidence: {grounding_check['confidence']}")

            # If grounded and confident, return
            if grounding_check["grounded"] and grounding_check["confidence"] >= 7:
                return {
                    "answer": answer,
                    "attempts": attempt,
                    "grounded": True,
                    "confidence": grounding_check["confidence"],
                    "sources": [doc.metadata for doc in docs]
                }

            # If not grounded, try to improve query
            if attempt < self.max_retries:
                issues = grounding_check.get("missing_info", "Answer not well supported")
                rewrite_chain = self.rewrite_prompt | self.llm | StrOutputParser()
                current_query = rewrite_chain.invoke({
                    "question": question,
                    "issues": issues
                })

        # Return best effort after max retries
        return {
            "answer": answer,
            "attempts": attempt,
            "grounded": grounding_check["grounded"],
            "confidence": grounding_check["confidence"],
            "warning": "Max retries reached, answer may not be fully grounded"
        }

    def _check_grounding(self, context: str, question: str, answer: str) -> dict:
        \"\"\"Check if answer is grounded in context.\"\"\"
        import json

        chain = self.grounding_prompt | self.llm | StrOutputParser()
        result = chain.invoke({
            "context": context,
            "question": question,
            "answer": answer
        })

        try:
            return json.loads(result)
        except:
            return {"grounded": False, "confidence": 0, "missing_info": "Parse error"}


# Usage
rag = SelfCorrectingRAG(vectorstore)
result = rag.query("What are the key features of the new API?")
print(f"Final answer: {result['answer']}")
print(f"Attempts: {result['attempts']}, Confidence: {result['confidence']}")
"""

    print(corrective_code)


# =============================================================================
# PART 3: ADAPTIVE RAG WITH LANGGRAPH
# =============================================================================

def adaptive_rag():
    """
    RAG that adapts strategy based on query complexity.
    """

    print("\nADAPTIVE RAG WITH LANGGRAPH")
    print("=" * 60)

    adaptive_code = """
from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

class AdaptiveRAGState(TypedDict):
    \"\"\"State for adaptive RAG workflow.\"\"\"
    question: str
    query_type: str  # "simple", "complex", "multi_hop"
    documents: list
    answer: str
    is_grounded: bool

class AdaptiveRAG:
    \"\"\"
    RAG that:
    1. Classifies query complexity
    2. Routes to appropriate strategy
    3. Uses different retrieval/generation for each
    \"\"\"

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.workflow = self._build_graph()

    def _build_graph(self):
        \"\"\"Build LangGraph workflow.\"\"\"
        workflow = StateGraph(AdaptiveRAGState)

        # Add nodes
        workflow.add_node("classify_query", self._classify_query)
        workflow.add_node("simple_rag", self._simple_rag)
        workflow.add_node("complex_rag", self._complex_rag)
        workflow.add_node("multi_hop_rag", self._multi_hop_rag)
        workflow.add_node("grade_answer", self._grade_answer)

        # Set entry point
        workflow.set_entry_point("classify_query")

        # Add conditional routing
        workflow.add_conditional_edges(
            "classify_query",
            self._route_query,
            {
                "simple": "simple_rag",
                "complex": "complex_rag",
                "multi_hop": "multi_hop_rag"
            }
        )

        # All strategies go to grading
        workflow.add_edge("simple_rag", "grade_answer")
        workflow.add_edge("complex_rag", "grade_answer")
        workflow.add_edge("multi_hop_rag", "grade_answer")

        # Grading ends the workflow
        workflow.add_edge("grade_answer", END)

        return workflow.compile()

    def _classify_query(self, state: AdaptiveRAGState) -> dict:
        \"\"\"Classify query complexity.\"\"\"
        prompt = ChatPromptTemplate.from_template(\"\"\"
Classify this question:

Question: {question}

Types:
- simple: Can be answered with a single document/fact
- complex: Requires synthesis from multiple sources
- multi_hop: Requires reasoning across multiple pieces of info

Return ONLY one word: simple, complex, or multi_hop
\"\"\")
        chain = prompt | self.llm | StrOutputParser()
        query_type = chain.invoke({"question": state["question"]}).strip().lower()

        print(f"[Classify] Query type: {query_type}")
        return {"query_type": query_type}

    def _route_query(self, state: AdaptiveRAGState) -> str:
        \"\"\"Route based on classification.\"\"\"
        return state["query_type"]

    def _simple_rag(self, state: AdaptiveRAGState) -> dict:
        \"\"\"Simple single-retrieval RAG.\"\"\"
        print("[Simple RAG] Using direct retrieval")
        docs = self.vectorstore.similarity_search(state["question"], k=3)
        context = "\\n".join([d.page_content for d in docs])

        prompt = ChatPromptTemplate.from_template(\"\"\"
Answer concisely based on the context.

Context: {context}
Question: {question}

Answer:
\"\"\")
        chain = prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": state["question"]})

        return {"documents": docs, "answer": answer}

    def _complex_rag(self, state: AdaptiveRAGState) -> dict:
        \"\"\"Complex RAG with query decomposition.\"\"\"
        print("[Complex RAG] Decomposing query")

        # Decompose into sub-questions
        decompose_prompt = ChatPromptTemplate.from_template(\"\"\"
Break this complex question into 2-3 simpler sub-questions.

Question: {question}

Sub-questions (one per line):
\"\"\")
        chain = decompose_prompt | self.llm | StrOutputParser()
        sub_questions = chain.invoke({"question": state["question"]}).strip().split("\\n")

        # Retrieve for each sub-question
        all_docs = []
        for sq in sub_questions:
            docs = self.vectorstore.similarity_search(sq.strip(), k=2)
            all_docs.extend(docs)

        # Deduplicate
        seen = set()
        unique_docs = []
        for doc in all_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique_docs.append(doc)

        context = "\\n\\n".join([d.page_content for d in unique_docs])

        # Generate comprehensive answer
        answer_prompt = ChatPromptTemplate.from_template(\"\"\"
Answer this complex question by synthesizing information from the context.

Context: {context}
Question: {question}

Provide a comprehensive answer:
\"\"\")
        chain = answer_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": state["question"]})

        return {"documents": unique_docs, "answer": answer}

    def _multi_hop_rag(self, state: AdaptiveRAGState) -> dict:
        \"\"\"Multi-hop RAG with iterative retrieval.\"\"\"
        print("[Multi-hop RAG] Iterative retrieval")

        # First hop
        docs1 = self.vectorstore.similarity_search(state["question"], k=3)

        # Generate follow-up query based on initial results
        followup_prompt = ChatPromptTemplate.from_template(\"\"\"
Based on this initial information, what follow-up information is needed?

Initial context: {context}
Original question: {question}

Follow-up query to find missing information:
\"\"\")
        context1 = "\\n".join([d.page_content for d in docs1])
        chain = followup_prompt | self.llm | StrOutputParser()
        followup = chain.invoke({"context": context1, "question": state["question"]})

        # Second hop
        docs2 = self.vectorstore.similarity_search(followup, k=3)

        # Combine all docs
        all_docs = docs1 + docs2
        full_context = "\\n\\n".join([d.page_content for d in all_docs])

        # Generate final answer
        answer_prompt = ChatPromptTemplate.from_template(\"\"\"
Answer this question requiring multi-step reasoning.

Context: {context}
Question: {question}

Explain your reasoning step by step, then give the final answer:
\"\"\")
        chain = answer_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": full_context, "question": state["question"]})

        return {"documents": all_docs, "answer": answer}

    def _grade_answer(self, state: AdaptiveRAGState) -> dict:
        \"\"\"Grade answer quality.\"\"\"
        # Simplified grading
        is_grounded = "cannot answer" not in state["answer"].lower()
        return {"is_grounded": is_grounded}

    def query(self, question: str) -> dict:
        \"\"\"Run adaptive RAG.\"\"\"
        initial_state = {
            "question": question,
            "query_type": "",
            "documents": [],
            "answer": "",
            "is_grounded": False
        }

        final_state = self.workflow.invoke(initial_state)
        return final_state


# Usage
adaptive_rag = AdaptiveRAG(vectorstore)

# Simple query
result = adaptive_rag.query("What is the API rate limit?")

# Complex query
result = adaptive_rag.query("Compare the authentication methods and their trade-offs")

# Multi-hop query
result = adaptive_rag.query("Who manages the team that built the feature mentioned in the Q3 report?")
"""

    print(adaptive_code)


# =============================================================================
# PART 4: MULTI-AGENT RAG
# =============================================================================

def multi_agent_rag():
    """
    Multiple specialized agents collaborating.
    """

    print("\nMULTI-AGENT RAG")
    print("=" * 60)

    multi_agent_code = """
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
import operator

class ResearchState(TypedDict):
    \"\"\"Shared state for multi-agent research.\"\"\"
    question: str
    research_notes: Annotated[list, operator.add]  # Accumulates notes
    critique: str
    final_answer: str
    iteration: int

class MultiAgentRAG:
    \"\"\"
    Multi-agent system with:
    - Researcher: Gathers information from documents
    - Critic: Evaluates completeness and accuracy
    - Writer: Synthesizes final answer
    \"\"\"

    def __init__(self, vectorstore, max_iterations: int = 2):
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.max_iterations = max_iterations
        self.workflow = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(ResearchState)

        # Add agent nodes
        workflow.add_node("researcher", self._researcher_agent)
        workflow.add_node("critic", self._critic_agent)
        workflow.add_node("writer", self._writer_agent)

        # Set entry
        workflow.set_entry_point("researcher")

        # Researcher -> Critic
        workflow.add_edge("researcher", "critic")

        # Critic decides: continue research or write
        workflow.add_conditional_edges(
            "critic",
            self._should_continue,
            {
                "continue": "researcher",
                "write": "writer"
            }
        )

        # Writer -> END
        workflow.add_edge("writer", END)

        return workflow.compile()

    def _researcher_agent(self, state: ResearchState) -> dict:
        \"\"\"
        Researcher agent: Searches documents and takes notes.
        \"\"\"
        print(f"\\n[Researcher] Iteration {state.get('iteration', 0) + 1}")

        # Determine what to search for
        if state.get("critique"):
            # Use critique to guide search
            search_prompt = ChatPromptTemplate.from_template(\"\"\"
Based on this critique, what additional information should we search for?

Original question: {question}
Current notes: {notes}
Critique: {critique}

Search query:
\"\"\")
            chain = search_prompt | self.llm | StrOutputParser()
            search_query = chain.invoke({
                "question": state["question"],
                "notes": state.get("research_notes", []),
                "critique": state["critique"]
            })
        else:
            search_query = state["question"]

        # Search
        docs = self.vectorstore.similarity_search(search_query, k=5)

        # Take notes
        notes_prompt = ChatPromptTemplate.from_template(\"\"\"
Extract key facts relevant to the question from these documents.
Be thorough and note important details.

Question: {question}

Documents:
{documents}

Research notes (bullet points):
\"\"\")
        chain = notes_prompt | self.llm | StrOutputParser()
        new_notes = chain.invoke({
            "question": state["question"],
            "documents": "\\n\\n".join([d.page_content for d in docs])
        })

        print(f"[Researcher] Found notes: {new_notes[:100]}...")

        return {
            "research_notes": [new_notes],
            "iteration": state.get("iteration", 0) + 1
        }

    def _critic_agent(self, state: ResearchState) -> dict:
        \"\"\"
        Critic agent: Evaluates if research is complete.
        \"\"\"
        print(f"[Critic] Evaluating research...")

        critique_prompt = ChatPromptTemplate.from_template(\"\"\"
Evaluate if we have enough information to answer this question.

Question: {question}

Research notes gathered:
{notes}

Critique:
1. What information do we have?
2. What is still missing or unclear?
3. Can we provide a complete answer? (yes/no)

If not complete, specify what additional research is needed.

Critique:
\"\"\")
        chain = critique_prompt | self.llm | StrOutputParser()
        critique = chain.invoke({
            "question": state["question"],
            "notes": "\\n".join(state["research_notes"])
        })

        print(f"[Critic] Critique: {critique[:100]}...")

        return {"critique": critique}

    def _should_continue(self, state: ResearchState) -> str:
        \"\"\"Decide whether to continue research or write.\"\"\"
        # Check if we should write
        if state["iteration"] >= self.max_iterations:
            return "write"

        critique_lower = state["critique"].lower()
        if "yes" in critique_lower and "complete" in critique_lower:
            return "write"

        return "continue"

    def _writer_agent(self, state: ResearchState) -> dict:
        \"\"\"
        Writer agent: Synthesizes final answer from research.
        \"\"\"
        print(f"[Writer] Synthesizing final answer...")

        write_prompt = ChatPromptTemplate.from_template(\"\"\"
Write a comprehensive answer to this question based on the research.

Question: {question}

Research notes:
{notes}

Final critique: {critique}

Write a well-structured, thorough answer:
\"\"\")
        chain = write_prompt | self.llm | StrOutputParser()
        answer = chain.invoke({
            "question": state["question"],
            "notes": "\\n".join(state["research_notes"]),
            "critique": state["critique"]
        })

        return {"final_answer": answer}

    def query(self, question: str) -> dict:
        \"\"\"Run multi-agent research.\"\"\"
        initial_state = {
            "question": question,
            "research_notes": [],
            "critique": "",
            "final_answer": "",
            "iteration": 0
        }

        final_state = self.workflow.invoke(initial_state)
        return {
            "answer": final_state["final_answer"],
            "iterations": final_state["iteration"],
            "notes": final_state["research_notes"]
        }


# Usage
multi_agent = MultiAgentRAG(vectorstore, max_iterations=3)

result = multi_agent.query(
    "What are the security implications of the new authentication system "
    "and how do they compare to industry best practices?"
)
print(f"Answer: {result['answer']}")
print(f"Research iterations: {result['iterations']}")
"""

    print(multi_agent_code)


# =============================================================================
# PART 5: AUTONOMOUS RESEARCH AGENT
# =============================================================================

def research_agent():
    """
    Agent that autonomously researches a topic.
    """

    print("\nAUTONOMOUS RESEARCH AGENT")
    print("=" * 60)

    research_code = """
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool
from langchain_core.prompts import PromptTemplate

class AutonomousResearchAgent:
    \"\"\"
    An agent that can:
    - Search internal documents
    - Search the web for additional info
    - Take notes and synthesize findings
    - Decide when it has enough information
    \"\"\"

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(model="gpt-4o", temperature=0)  # Use capable model
        self.notes = []
        self.agent = self._create_agent()

    def _create_agent(self):
        tools = [
            Tool(
                name="search_documents",
                func=self._search_documents,
                description=\"\"\"
                Search internal documents for information.
                Input: search query
                Use this first for company-specific information.
                \"\"\"
            ),
            Tool(
                name="search_web",
                func=self._search_web,
                description=\"\"\"
                Search the web for external information.
                Input: search query
                Use this for general knowledge or recent events.
                \"\"\"
            ),
            Tool(
                name="take_note",
                func=self._take_note,
                description=\"\"\"
                Save an important finding to your notes.
                Input: the note to save
                Use this to remember key information for the final answer.
                \"\"\"
            ),
            Tool(
                name="review_notes",
                func=self._review_notes,
                description=\"\"\"
                Review all notes taken so far.
                Input: not needed, just call it
                Use this to check what you've learned before answering.
                \"\"\"
            ),
        ]

        prompt = PromptTemplate.from_template(\"\"\"
You are a research assistant. Your job is to thoroughly research a question
and provide a comprehensive answer.

Process:
1. Search internal documents first
2. Search web if needed for additional context
3. Take notes on important findings
4. Review notes before answering
5. Provide a comprehensive answer

Always cite your sources (internal docs vs web).

Tools:
{tools}

Tool names: {tool_names}

Question: {input}

{agent_scratchpad}
\"\"\")

        agent = create_react_agent(self.llm, tools, prompt)
        return AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            max_iterations=10,
            handle_parsing_errors=True
        )

    def _search_documents(self, query: str) -> str:
        \"\"\"Search internal vector store.\"\"\"
        docs = self.vectorstore.similarity_search(query, k=3)
        if not docs:
            return "No relevant documents found."

        results = []
        for i, doc in enumerate(docs):
            results.append(f"[Doc {i+1}]: {doc.page_content[:500]}...")

        return "\\n\\n".join(results)

    def _search_web(self, query: str) -> str:
        \"\"\"Search the web (mock implementation).\"\"\"
        # In production, use DuckDuckGo, Serper, or similar
        from langchain_community.tools import DuckDuckGoSearchRun
        search = DuckDuckGoSearchRun()
        return search.run(query)

    def _take_note(self, note: str) -> str:
        \"\"\"Save a note.\"\"\"
        self.notes.append(note)
        return f"Note saved. Total notes: {len(self.notes)}"

    def _review_notes(self, _: str = "") -> str:
        \"\"\"Review all notes.\"\"\"
        if not self.notes:
            return "No notes taken yet."
        return "\\n\\n".join([f"Note {i+1}: {n}" for i, n in enumerate(self.notes)])

    def research(self, question: str) -> dict:
        \"\"\"Conduct research on a question.\"\"\"
        self.notes = []  # Reset notes

        result = self.agent.invoke({"input": question})

        return {
            "answer": result["output"],
            "notes": self.notes
        }


# Usage
agent = AutonomousResearchAgent(vectorstore)

result = agent.research(\"\"\"
Research the current best practices for API authentication,
comparing our internal implementation with industry standards.
Provide specific recommendations for improvement.
\"\"\")
print(result["answer"])
"""

    print(research_code)


# =============================================================================
# PART 6: PLANNING AND EXECUTION
# =============================================================================

def plan_and_execute():
    """
    Plan-then-execute pattern for complex queries.
    """

    print("\nPLAN AND EXECUTE PATTERN")
    print("=" * 60)

    plan_code = """
from typing import List
from pydantic import BaseModel, Field

class Step(BaseModel):
    \"\"\"A single step in the plan.\"\"\"
    step_number: int
    description: str
    tool_to_use: str  # "search", "analyze", "synthesize"
    query: str

class Plan(BaseModel):
    \"\"\"A research plan.\"\"\"
    goal: str
    steps: List[Step]

class PlanAndExecuteRAG:
    \"\"\"
    Creates a plan for complex queries, then executes step by step.
    \"\"\"

    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def create_plan(self, question: str) -> Plan:
        \"\"\"Create a research plan.\"\"\"
        plan_prompt = ChatPromptTemplate.from_template(\"\"\"
Create a research plan to answer this question.

Question: {question}

Available tools:
- search: Search documents for specific information
- analyze: Analyze and compare information
- synthesize: Combine findings into an answer

Create a plan with 2-5 steps. Return as JSON:
{{
    "goal": "the main goal",
    "steps": [
        {{"step_number": 1, "description": "...", "tool_to_use": "...", "query": "..."}}
    ]
}}

Plan:
\"\"\")

        chain = plan_prompt | self.llm | StrOutputParser()
        result = chain.invoke({"question": question})

        import json
        try:
            plan_dict = json.loads(result)
            return Plan(**plan_dict)
        except:
            # Fallback simple plan
            return Plan(
                goal=question,
                steps=[
                    Step(step_number=1, description="Search for relevant info",
                         tool_to_use="search", query=question),
                    Step(step_number=2, description="Synthesize answer",
                         tool_to_use="synthesize", query="Combine findings")
                ]
            )

    def execute_step(self, step: Step, context: str = "") -> str:
        \"\"\"Execute a single step.\"\"\"
        print(f"\\n[Step {step.step_number}] {step.description}")

        if step.tool_to_use == "search":
            docs = self.vectorstore.similarity_search(step.query, k=5)
            return "\\n\\n".join([d.page_content for d in docs])

        elif step.tool_to_use == "analyze":
            analyze_prompt = ChatPromptTemplate.from_template(\"\"\"
Analyze the following information:

{context}

Analysis task: {query}

Analysis:
\"\"\")
            chain = analyze_prompt | self.llm | StrOutputParser()
            return chain.invoke({"context": context, "query": step.query})

        elif step.tool_to_use == "synthesize":
            synthesize_prompt = ChatPromptTemplate.from_template(\"\"\"
Synthesize the following research into a comprehensive answer.

Research findings:
{context}

Original question: {query}

Synthesized answer:
\"\"\")
            chain = synthesize_prompt | self.llm | StrOutputParser()
            return chain.invoke({"context": context, "query": step.query})

        return ""

    def query(self, question: str) -> dict:
        \"\"\"Plan and execute research.\"\"\"
        # Create plan
        plan = self.create_plan(question)
        print(f"\\n[Plan] Goal: {plan.goal}")
        for step in plan.steps:
            print(f"  Step {step.step_number}: {step.description}")

        # Execute plan
        context = ""
        results = []

        for step in plan.steps:
            result = self.execute_step(step, context)
            results.append({"step": step.step_number, "result": result})
            context += f"\\n\\n[Step {step.step_number} result]:\\n{result}"

        # Final answer is last step result
        return {
            "answer": results[-1]["result"],
            "plan": plan.dict(),
            "execution": results
        }


# Usage
planner = PlanAndExecuteRAG(vectorstore)

result = planner.query(\"\"\"
Compare our authentication system with OAuth 2.0 best practices,
identify gaps, and recommend specific improvements with implementation priority.
\"\"\")
print(result["answer"])
"""

    print(plan_code)


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 6.6: AGENTIC RAG - MULTI-AGENT SYSTEMS")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: Self-Correcting RAG")
    print("=" * 70)
    self_correcting_rag()

    print("\n" + "=" * 70)
    print("PART 2: Adaptive RAG")
    print("=" * 70)
    adaptive_rag()

    print("\n" + "=" * 70)
    print("PART 3: Multi-Agent RAG")
    print("=" * 70)
    multi_agent_rag()

    print("\n" + "=" * 70)
    print("PART 4: Autonomous Research Agent")
    print("=" * 70)
    research_agent()

    print("\n" + "=" * 70)
    print("PART 5: Plan and Execute")
    print("=" * 70)
    plan_and_execute()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. SELF-CORRECTING RAG:
       - Check answer grounding
       - Retry with improved queries
       - Reduce hallucinations

    2. ADAPTIVE RAG:
       - Classify query complexity
       - Route to appropriate strategy
       - Simple vs complex vs multi-hop

    3. MULTI-AGENT RAG:
       - Researcher: gathers information
       - Critic: evaluates completeness
       - Writer: synthesizes answer

    4. AUTONOMOUS AGENTS:
       - Can use multiple tools
       - Take notes and iterate
       - Know when to stop

    5. PLAN-AND-EXECUTE:
       - Create explicit plan
       - Execute step by step
       - Better for complex queries

    USE AGENTIC RAG WHEN:
    - Questions are complex/multi-part
    - Simple RAG gives poor results
    - Need higher accuracy
    - Can accept higher latency

    AVOID WHEN:
    - Simple factual queries
    - Real-time requirements
    - Cost is critical (more LLM calls)

    You've completed Module 6!
    NEXT: Module 7 - Capstone Projects
    """)
