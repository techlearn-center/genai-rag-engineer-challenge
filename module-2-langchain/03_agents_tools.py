"""
Module 2: LangChain - Agents and Tools
======================================

Learn to build AI agents that can use tools to accomplish tasks.
Agents are a hot topic in GenAI interviews - they demonstrate
understanding of autonomous AI systems.

Key Concepts:
- Tools (functions the agent can call)
- Agent types (ReAct, function calling)
- Agent executors
- Custom tool creation

Run: python 03_agents_tools.py
"""

import os
from typing import Optional

# ============================================
# SETUP - Choose your LLM provider
# ============================================

USE_OLLAMA = True  # Set to False to use OpenAI

if USE_OLLAMA:
    from langchain_community.llms import Ollama
    llm = Ollama(model="llama3.2")  # Agents work best with capable models
else:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-4", temperature=0)  # GPT-4 recommended for agents

# ============================================
# PART 1: Understanding Tools
# ============================================

print("=" * 60)
print("PART 1: Understanding Tools")
print("=" * 60)

from langchain.tools import Tool, tool
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

# Method 1: Using the @tool decorator (simplest)
@tool
def get_word_length(word: str) -> int:
    """Returns the length of a word. Useful for counting characters."""
    return len(word)

print(f"Tool name: {get_word_length.name}")
print(f"Tool description: {get_word_length.description}")

# Method 2: Using Tool class directly
def search_database(query: str) -> str:
    """Simulates searching a database."""
    # In production, this would query a real database
    fake_db = {
        "python": "Python is a high-level programming language.",
        "javascript": "JavaScript is a scripting language for web development.",
        "machine learning": "Machine learning is a subset of AI."
    }
    query_lower = query.lower()
    for key, value in fake_db.items():
        if key in query_lower:
            return value
    return "No results found."

search_tool = Tool(
    name="search_database",
    description="Searches the internal database for information. Input should be a search query.",
    func=search_database
)

print(f"\nTool created: {search_tool.name}")

# Method 3: StructuredTool with Pydantic schema (most robust)
class CalculatorInput(BaseModel):
    """Input for calculator operations."""
    a: float = Field(description="First number")
    b: float = Field(description="Second number")
    operation: str = Field(description="Operation: add, subtract, multiply, divide")

def calculate(a: float, b: float, operation: str) -> str:
    """Performs basic math operations."""
    if operation == "add":
        return str(a + b)
    elif operation == "subtract":
        return str(a - b)
    elif operation == "multiply":
        return str(a * b)
    elif operation == "divide":
        if b == 0:
            return "Error: Cannot divide by zero"
        return str(a / b)
    else:
        return f"Unknown operation: {operation}"

calculator_tool = StructuredTool.from_function(
    func=calculate,
    name="calculator",
    description="Performs basic math operations (add, subtract, multiply, divide)",
    args_schema=CalculatorInput
)

print(f"Structured tool: {calculator_tool.name}")
print(f"Schema: {calculator_tool.args}")

# ============================================
# PART 2: Built-in Tools
# ============================================

print("\n" + "=" * 60)
print("PART 2: Built-in Tools")
print("=" * 60)

# LangChain provides many built-in tools

# Wikipedia tool
print("--- Wikipedia Tool ---")
try:
    from langchain_community.tools import WikipediaQueryRun
    from langchain_community.utilities import WikipediaAPIWrapper

    wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
    print(f"Wikipedia tool ready: {wikipedia.name}")
    # result = wikipedia.run("Python programming language")
    # print(result[:200])
except ImportError:
    print("Install with: pip install wikipedia")

# DuckDuckGo Search
print("\n--- DuckDuckGo Search Tool ---")
try:
    from langchain_community.tools import DuckDuckGoSearchRun

    search = DuckDuckGoSearchRun()
    print(f"Search tool ready: {search.name}")
    # result = search.run("LangChain framework")
    # print(result[:200])
except ImportError:
    print("Install with: pip install duckduckgo-search")

# Python REPL (for code execution)
print("\n--- Python REPL Tool ---")
from langchain_experimental.tools import PythonREPLTool

python_repl = PythonREPLTool()
print(f"Python REPL ready: {python_repl.name}")

# ============================================
# PART 3: Creating a Custom Tool
# ============================================

print("\n" + "=" * 60)
print("PART 3: Custom Tool - Weather API")
print("=" * 60)

class WeatherInput(BaseModel):
    """Input for weather lookup."""
    city: str = Field(description="The city to get weather for")

@tool(args_schema=WeatherInput)
def get_weather(city: str) -> str:
    """
    Gets the current weather for a city.
    Use this when asked about weather conditions.
    """
    # Simulated weather data (in production, call real API)
    weather_data = {
        "new york": {"temp": 72, "condition": "Sunny", "humidity": 45},
        "london": {"temp": 58, "condition": "Cloudy", "humidity": 75},
        "tokyo": {"temp": 80, "condition": "Humid", "humidity": 85},
        "paris": {"temp": 65, "condition": "Partly cloudy", "humidity": 60},
    }

    city_lower = city.lower()
    if city_lower in weather_data:
        w = weather_data[city_lower]
        return f"Weather in {city}: {w['temp']}°F, {w['condition']}, Humidity: {w['humidity']}%"
    else:
        return f"Weather data not available for {city}"

# Test the tool
print(f"Testing weather tool:")
print(get_weather.invoke({"city": "New York"}))

# ============================================
# PART 4: Building an Agent
# ============================================

print("\n" + "=" * 60)
print("PART 4: Building an Agent")
print("=" * 60)

from langchain.agents import AgentExecutor, create_react_agent
from langchain import hub

# Collect tools for the agent
tools = [
    get_word_length,
    search_tool,
    calculator_tool,
    get_weather,
]

print(f"Agent will have access to {len(tools)} tools:")
for t in tools:
    print(f"  - {t.name}: {t.description[:50]}...")

# Get the ReAct prompt template
try:
    react_prompt = hub.pull("hwchase17/react")
    print("\n✓ Loaded ReAct prompt from LangChain Hub")
except Exception as e:
    # Fallback prompt if hub is unavailable
    from langchain.prompts import PromptTemplate
    react_prompt = PromptTemplate.from_template("""Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}""")
    print("Using fallback ReAct prompt")

# Create the agent
agent = create_react_agent(llm, tools, react_prompt)

# Create agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,  # Shows agent's reasoning
    max_iterations=5,  # Prevent infinite loops
    handle_parsing_errors=True
)

print("\n--- Testing Agent ---")

# Test queries that require different tools
test_queries = [
    "How many characters are in the word 'artificial'?",
    "What is 15 multiplied by 7?",
    "What's the weather in Tokyo?",
]

for query in test_queries:
    print(f"\n{'='*40}")
    print(f"Query: {query}")
    print("=" * 40)
    try:
        result = agent_executor.invoke({"input": query})
        print(f"\nFinal Answer: {result['output']}")
    except Exception as e:
        print(f"Error: {e}")

# ============================================
# PART 5: Agent with Memory
# ============================================

print("\n" + "=" * 60)
print("PART 5: Agent with Conversation Memory")
print("=" * 60)

from langchain.memory import ConversationBufferMemory

# Create memory
memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# For agents with memory, we need a conversational prompt
from langchain.agents import create_structured_chat_agent
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder

conversational_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant with access to tools.

Available tools:
{tools}

Use tools when helpful. Always explain your reasoning.

Tool names: {tool_names}
"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

print("Conversational agent configured with memory")
print("(Memory allows the agent to reference previous turns)")

# ============================================
# PART 6: Tool Error Handling
# ============================================

print("\n" + "=" * 60)
print("PART 6: Tool Error Handling")
print("=" * 60)

@tool
def risky_operation(value: str) -> str:
    """A tool that might fail - demonstrates error handling."""
    if not value:
        raise ValueError("Value cannot be empty")
    if value.lower() == "crash":
        raise RuntimeError("Intentional crash for testing")
    return f"Successfully processed: {value}"

# Create error-handling wrapper
def safe_tool_call(tool_func, input_value):
    """Wrapper to safely call tools with error handling."""
    try:
        return tool_func.invoke({"value": input_value})
    except ValueError as e:
        return f"Validation error: {e}"
    except RuntimeError as e:
        return f"Runtime error: {e}"
    except Exception as e:
        return f"Unexpected error: {e}"

# Test error handling
print("Testing error handling:")
print(safe_tool_call(risky_operation, "hello"))
print(safe_tool_call(risky_operation, ""))
print(safe_tool_call(risky_operation, "crash"))

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 60)
print("INTERVIEW TIPS: Agents and Tools")
print("=" * 60)

tips = """
Key Points to Discuss:

1. WHEN TO USE AGENTS
   - Dynamic tool selection based on query
   - Multi-step reasoning tasks
   - When you can't predict tool order
   - NOT for simple, predictable workflows (use chains)

2. AGENT TYPES
   - ReAct: Think → Act → Observe loop
   - Function Calling: Uses LLM's native tool calling (OpenAI)
   - Structured Chat: For conversational agents
   - Plan-and-Execute: For complex, multi-step tasks

3. TOOL DESIGN BEST PRACTICES
   - Clear, specific descriptions (agents choose based on description)
   - Validate inputs with Pydantic schemas
   - Return informative error messages
   - Keep tools focused (single responsibility)

4. COMMON PITFALLS
   - Infinite loops: Set max_iterations
   - Wrong tool selection: Improve descriptions
   - Parsing errors: Use handle_parsing_errors=True
   - Cost explosion: Monitor API calls in loops

5. PRODUCTION CONSIDERATIONS
   - Rate limiting on external APIs
   - Caching tool results
   - Logging agent decisions for debugging
   - Human-in-the-loop for sensitive operations

6. COMMON INTERVIEW QUESTIONS
   - "When would you use an agent vs a chain?"
     → Agent: dynamic tool selection
     → Chain: predictable workflow

   - "How do you prevent agents from hallucinating tool calls?"
     → Clear tool descriptions
     → Input validation
     → Output verification

   - "How do you debug agent behavior?"
     → verbose=True for logging
     → Trace with LangSmith
     → Unit test individual tools
"""
print(tips)

print("\n✓ Module completed! Practice building agents with different tool combinations.")
