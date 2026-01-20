"""
Module 2.1: LangChain Basics - Chains
=====================================

Learn the fundamental building blocks of LangChain.

Learning Objectives:
- Understand the LCEL (LangChain Expression Language)
- Build chains with prompts, LLMs, and output parsers
- Compose complex workflows from simple chains

Run: python 01_chains_basics.py
"""

import os
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# What is a Chain?
# =============================================================================

def explain_chains():
    """
    Explain LangChain chains.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    WHAT IS A CHAIN?                              ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  A Chain is a sequence of operations that process data.         ║
    ║                                                                  ║
    ║  Simple Chain:                                                   ║
    ║  ┌──────────┐    ┌──────────┐    ┌──────────┐                   ║
    ║  │  Prompt  │───▶│   LLM    │───▶│  Output  │                   ║
    ║  │ Template │    │          │    │  Parser  │                   ║
    ║  └──────────┘    └──────────┘    └──────────┘                   ║
    ║                                                                  ║
    ║  LCEL Syntax (LangChain Expression Language):                    ║
    ║  chain = prompt | llm | parser                                   ║
    ║                                                                  ║
    ║  The pipe operator (|) connects components!                      ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(explanation)


# =============================================================================
# Get LLM
# =============================================================================

def get_llm():
    """Get an LLM (OpenAI or Ollama)."""
    if os.getenv("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    try:
        from langchain_ollama import OllamaLLM
        return OllamaLLM(model="llama2")
    except:
        pass

    raise ValueError("No LLM available. Set OPENAI_API_KEY or install Ollama.")


# =============================================================================
# Example 1: Simple Chain
# =============================================================================

def example_simple_chain():
    """
    Build the simplest possible chain.
    """
    print("\n" + "="*60)
    print("EXAMPLE 1: SIMPLE CHAIN")
    print("="*60)

    from langchain.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    llm = get_llm()

    # Define prompt template
    prompt = ChatPromptTemplate.from_template(
        "What is the capital of {country}? Answer in one word."
    )

    # Create chain using LCEL
    chain = prompt | llm | StrOutputParser()

    # Run the chain
    result = chain.invoke({"country": "France"})

    print(f"\nInput: country = 'France'")
    print(f"Output: {result}")

    # Try another
    result2 = chain.invoke({"country": "Japan"})
    print(f"\nInput: country = 'Japan'")
    print(f"Output: {result2}")

    return chain


# =============================================================================
# Example 2: Chain with Multiple Variables
# =============================================================================

def example_multi_variable_chain():
    """
    Chain with multiple input variables.
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: MULTI-VARIABLE CHAIN")
    print("="*60)

    from langchain.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    llm = get_llm()

    # Prompt with multiple variables
    prompt = ChatPromptTemplate.from_template(
        """Write a {length} {style} about {topic}.

Keep it appropriate for a {audience} audience."""
    )

    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "length": "two-sentence",
        "style": "poem",
        "topic": "coding",
        "audience": "professional"
    })

    print(f"\nGenerated content:")
    print(result)

    return chain


# =============================================================================
# Example 3: Structured Output
# =============================================================================

def example_structured_output():
    """
    Parse LLM output into structured data.
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: STRUCTURED OUTPUT")
    print("="*60)

    from langchain.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser
    from pydantic import BaseModel, Field

    llm = get_llm()

    # Define output structure
    class BookRecommendation(BaseModel):
        title: str = Field(description="Book title")
        author: str = Field(description="Author name")
        genre: str = Field(description="Book genre")
        reason: str = Field(description="Why this book is recommended")

    # Create parser
    parser = JsonOutputParser(pydantic_object=BookRecommendation)

    # Prompt with format instructions
    prompt = ChatPromptTemplate.from_template(
        """Recommend a book about {topic}.

{format_instructions}

Respond with valid JSON only."""
    )

    chain = prompt | llm | parser

    try:
        result = chain.invoke({
            "topic": "machine learning",
            "format_instructions": parser.get_format_instructions()
        })

        print(f"\nStructured output:")
        print(f"  Title: {result.get('title', 'N/A')}")
        print(f"  Author: {result.get('author', 'N/A')}")
        print(f"  Genre: {result.get('genre', 'N/A')}")
        print(f"  Reason: {result.get('reason', 'N/A')}")
    except Exception as e:
        print(f"Error parsing output: {e}")
        print("Tip: Some smaller models struggle with JSON output")


# =============================================================================
# Example 4: Sequential Chains
# =============================================================================

def example_sequential_chain():
    """
    Chain multiple LLM calls together.
    """
    print("\n" + "="*60)
    print("EXAMPLE 4: SEQUENTIAL CHAIN")
    print("="*60)

    from langchain.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    llm = get_llm()

    # Chain 1: Generate a topic
    topic_prompt = ChatPromptTemplate.from_template(
        "Generate a random interesting topic for a blog post. Just the topic, nothing else."
    )
    topic_chain = topic_prompt | llm | StrOutputParser()

    # Chain 2: Generate an outline
    outline_prompt = ChatPromptTemplate.from_template(
        """Create a brief 3-point outline for a blog post about: {topic}

Format:
1. Point 1
2. Point 2
3. Point 3"""
    )
    outline_chain = outline_prompt | llm | StrOutputParser()

    # Combine: topic_chain output becomes outline_chain input
    combined_chain = (
        {"topic": topic_chain}  # First get topic
        | outline_prompt        # Then use in outline prompt
        | llm
        | StrOutputParser()
    )

    print("\nRunning sequential chain...")
    result = combined_chain.invoke({})

    print(f"\nGenerated outline:")
    print(result)


# =============================================================================
# Example 5: Parallel Chains
# =============================================================================

def example_parallel_chain():
    """
    Run multiple chains in parallel.
    """
    print("\n" + "="*60)
    print("EXAMPLE 5: PARALLEL CHAINS")
    print("="*60)

    from langchain.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableParallel

    llm = get_llm()

    # Define parallel tasks
    joke_prompt = ChatPromptTemplate.from_template(
        "Tell a short joke about {topic}."
    )
    joke_chain = joke_prompt | llm | StrOutputParser()

    fact_prompt = ChatPromptTemplate.from_template(
        "Tell an interesting fact about {topic}."
    )
    fact_chain = fact_prompt | llm | StrOutputParser()

    # Run in parallel
    parallel_chain = RunnableParallel(
        joke=joke_chain,
        fact=fact_chain
    )

    print("\nRunning chains in parallel...")
    result = parallel_chain.invoke({"topic": "Python programming"})

    print(f"\nJoke: {result['joke']}")
    print(f"\nFact: {result['fact']}")


# =============================================================================
# Example 6: Conditional Chains (Routing)
# =============================================================================

def example_routing():
    """
    Route to different chains based on input.
    """
    print("\n" + "="*60)
    print("EXAMPLE 6: CONDITIONAL ROUTING")
    print("="*60)

    from langchain.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableBranch

    llm = get_llm()

    # Different chains for different intents
    greeting_chain = (
        ChatPromptTemplate.from_template("Respond warmly to: {input}")
        | llm
        | StrOutputParser()
    )

    question_chain = (
        ChatPromptTemplate.from_template("Answer this question: {input}")
        | llm
        | StrOutputParser()
    )

    default_chain = (
        ChatPromptTemplate.from_template("Respond to: {input}")
        | llm
        | StrOutputParser()
    )

    # Simple classifier function
    def is_greeting(x):
        greetings = ["hello", "hi", "hey", "good morning", "good evening"]
        return any(g in x["input"].lower() for g in greetings)

    def is_question(x):
        return "?" in x["input"]

    # Create branching chain
    branch_chain = RunnableBranch(
        (is_greeting, greeting_chain),
        (is_question, question_chain),
        default_chain  # Default
    )

    # Test routing
    test_inputs = [
        "Hello there!",
        "What is the capital of France?",
        "Tell me about Python",
    ]

    for input_text in test_inputs:
        result = branch_chain.invoke({"input": input_text})
        print(f"\nInput: '{input_text}'")
        print(f"Output: {result[:100]}...")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("MODULE 2.1: LANGCHAIN CHAINS BASICS")
    print("="*60)

    explain_chains()

    try:
        example_simple_chain()
        example_multi_variable_chain()
        example_structured_output()
        example_sequential_chain()
        example_parallel_chain()
        example_routing()

    except Exception as e:
        print(f"\nError: {e}")
        print("\nMake sure you have:")
        print("1. Set OPENAI_API_KEY in .env file, OR")
        print("2. Installed Ollama with 'ollama pull llama2'")

    print("\n" + "="*60)
    print("MODULE 2.1 COMPLETE!")
    print("="*60)
    print("\nKey Takeaways:")
    print("• Chains connect prompts, LLMs, and parsers with |")
    print("• Use RunnableParallel for concurrent operations")
    print("• Use RunnableBranch for conditional routing")
    print("\nNext: Run 02_document_qa.py to build a document Q&A system.")
