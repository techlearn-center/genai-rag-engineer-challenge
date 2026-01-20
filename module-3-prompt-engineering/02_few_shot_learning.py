"""
Module 3: Prompt Engineering - Few-Shot Learning
================================================

Master few-shot prompting techniques for better LLM outputs.
Few-shot learning is essential for teaching LLMs new tasks without fine-tuning.

Key Concepts:
- Zero-shot vs few-shot
- Example selection strategies
- Dynamic example selection
- When few-shot helps (and when it doesn't)

Run: python 02_few_shot_learning.py
"""

import os

# ============================================
# SETUP
# ============================================

USE_OLLAMA = True

if USE_OLLAMA:
    from langchain_community.llms import Ollama
    llm = Ollama(model="llama3.2")
else:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# ============================================
# PART 1: Zero-Shot vs Few-Shot
# ============================================

print("=" * 60)
print("PART 1: Zero-Shot vs Few-Shot Comparison")
print("=" * 60)

# Zero-shot: No examples provided
zero_shot_prompt = """Classify the sentiment of this text as positive, negative, or neutral.

Text: The movie was okay, nothing special but not terrible either.

Sentiment:"""

# Few-shot: Examples provided
few_shot_prompt = """Classify the sentiment of the text as positive, negative, or neutral.

Text: I absolutely loved this restaurant! Best meal ever!
Sentiment: positive

Text: The service was terrible and the food was cold.
Sentiment: negative

Text: The movie was okay, nothing special but not terrible either.
Sentiment:"""

print("--- Zero-Shot Prompting ---")
print("(No examples, relies on model's knowledge)")
try:
    response = llm.invoke(zero_shot_prompt)
    print(f"Result: {response}")
except Exception as e:
    print(f"Error: {e}")

print("\n--- Few-Shot Prompting ---")
print("(Examples teach the model the task)")
try:
    response = llm.invoke(few_shot_prompt)
    print(f"Result: {response}")
except Exception as e:
    print(f"Error: {e}")

# ============================================
# PART 2: Few-Shot with LangChain
# ============================================

print("\n" + "=" * 60)
print("PART 2: Few-Shot with LangChain")
print("=" * 60)

from langchain.prompts import FewShotPromptTemplate, PromptTemplate

# Define examples
examples = [
    {
        "input": "I love sunny days",
        "output": "positive"
    },
    {
        "input": "This is the worst product I've ever bought",
        "output": "negative"
    },
    {
        "input": "The meeting is at 3pm",
        "output": "neutral"
    },
    {
        "input": "What a fantastic experience!",
        "output": "positive"
    },
    {
        "input": "I'm so disappointed with the results",
        "output": "negative"
    }
]

# Template for each example
example_template = """
Text: {input}
Sentiment: {output}"""

example_prompt = PromptTemplate(
    template=example_template,
    input_variables=["input", "output"]
)

# Create few-shot prompt template
few_shot_template = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    prefix="Classify the sentiment of each text as positive, negative, or neutral.\n",
    suffix="\nText: {input}\nSentiment:",
    input_variables=["input"]
)

# Test it
test_inputs = [
    "This product exceeded my expectations!",
    "I regret buying this",
    "The package arrived on Tuesday"
]

print("Testing few-shot sentiment classifier:")
for text in test_inputs:
    prompt = few_shot_template.format(input=text)
    print(f"\nInput: {text}")
    try:
        response = llm.invoke(prompt)
        print(f"Sentiment: {response.strip()}")
    except Exception as e:
        print(f"Error: {e}")

# ============================================
# PART 3: Dynamic Example Selection
# ============================================

print("\n" + "=" * 60)
print("PART 3: Dynamic Example Selection")
print("=" * 60)

from langchain.prompts.example_selector import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import Chroma

# More examples for a code task
code_examples = [
    {
        "task": "reverse a string",
        "code": "def reverse_string(s):\n    return s[::-1]"
    },
    {
        "task": "find the maximum in a list",
        "code": "def find_max(lst):\n    return max(lst)"
    },
    {
        "task": "check if number is even",
        "code": "def is_even(n):\n    return n % 2 == 0"
    },
    {
        "task": "count vowels in a string",
        "code": "def count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')"
    },
    {
        "task": "calculate factorial",
        "code": "def factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)"
    },
    {
        "task": "check if palindrome",
        "code": "def is_palindrome(s):\n    return s == s[::-1]"
    },
    {
        "task": "sum all numbers in a list",
        "code": "def sum_list(lst):\n    return sum(lst)"
    },
    {
        "task": "remove duplicates from list",
        "code": "def remove_duplicates(lst):\n    return list(set(lst))"
    }
]

print("Setting up semantic example selector...")

# Create example selector that finds similar examples
try:
    if USE_OLLAMA:
        from langchain_community.embeddings import OllamaEmbeddings
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
    else:
        from langchain_openai import OpenAIEmbeddings
        embeddings = OpenAIEmbeddings()

    example_selector = SemanticSimilarityExampleSelector.from_examples(
        code_examples,
        embeddings,
        Chroma,
        k=2  # Select 2 most similar examples
    )

    # Example prompt template
    code_example_prompt = PromptTemplate(
        template="Task: {task}\nCode:\n```python\n{code}\n```\n",
        input_variables=["task", "code"]
    )

    # Dynamic few-shot template
    dynamic_few_shot = FewShotPromptTemplate(
        example_selector=example_selector,
        example_prompt=code_example_prompt,
        prefix="Write Python code for the given task. Here are some examples:\n",
        suffix="\nTask: {input}\nCode:",
        input_variables=["input"]
    )

    # Test with different queries
    test_tasks = [
        "reverse a list",          # Similar to reverse string
        "find minimum in array",   # Similar to find max
        "check if number is odd"   # Similar to check even
    ]

    print("\nDynamic example selection (picks most relevant examples):")
    for task in test_tasks:
        print(f"\n--- Task: {task} ---")
        selected = example_selector.select_examples({"input": task})
        print("Selected examples:")
        for ex in selected:
            print(f"  - {ex['task']}")

except Exception as e:
    print(f"Note: Dynamic selection requires embeddings: {e}")
    print("Using static examples instead")

# ============================================
# PART 4: Few-Shot for Different Tasks
# ============================================

print("\n" + "=" * 60)
print("PART 4: Few-Shot for Different Tasks")
print("=" * 60)

# --- Named Entity Recognition ---
print("\n--- NER with Few-Shot ---")

ner_examples = [
    {
        "text": "Apple CEO Tim Cook announced new products in Cupertino.",
        "entities": "ORG: Apple | PERSON: Tim Cook | LOC: Cupertino"
    },
    {
        "text": "Microsoft acquired GitHub for $7.5 billion in 2018.",
        "entities": "ORG: Microsoft, GitHub | MONEY: $7.5 billion | DATE: 2018"
    },
    {
        "text": "Dr. Jane Smith from Harvard published a paper on AI.",
        "entities": "PERSON: Dr. Jane Smith | ORG: Harvard | TOPIC: AI"
    }
]

ner_prompt = """Extract named entities from the text. Format: TYPE: entity | TYPE: entity

Text: Apple CEO Tim Cook announced new products in Cupertino.
Entities: ORG: Apple | PERSON: Tim Cook | LOC: Cupertino

Text: Microsoft acquired GitHub for $7.5 billion in 2018.
Entities: ORG: Microsoft, GitHub | MONEY: $7.5 billion | DATE: 2018

Text: Dr. Jane Smith from Harvard published a paper on AI.
Entities: PERSON: Dr. Jane Smith | ORG: Harvard | TOPIC: AI

Text: Google's Sundar Pichai spoke at the conference in San Francisco.
Entities:"""

try:
    response = llm.invoke(ner_prompt)
    print(f"Input: Google's Sundar Pichai spoke at the conference in San Francisco.")
    print(f"Entities: {response}")
except Exception as e:
    print(f"Error: {e}")

# --- Translation Style ---
print("\n--- Translation with Few-Shot ---")

translation_prompt = """Translate English to French with a casual, friendly tone.

English: How are you doing today?
French: Ça va aujourd'hui ?

English: I would like to order a coffee, please.
French: Je voudrais un café, s'il te plaît.

English: That movie was really amazing!
French: Ce film était vraiment génial !

English: Can you help me with this problem?
French:"""

try:
    response = llm.invoke(translation_prompt)
    print(f"English: Can you help me with this problem?")
    print(f"French: {response}")
except Exception as e:
    print(f"Error: {e}")

# --- Data Extraction ---
print("\n--- Structured Data Extraction ---")

extraction_prompt = """Extract product information as JSON.

Text: The iPhone 15 Pro Max costs $1199 and comes in 256GB and 512GB options.
JSON: {"product": "iPhone 15 Pro Max", "price": 1199, "storage": ["256GB", "512GB"]}

Text: Samsung Galaxy S24 Ultra is priced at $1299 with 12GB RAM.
JSON: {"product": "Samsung Galaxy S24 Ultra", "price": 1299, "ram": "12GB"}

Text: The new MacBook Air M3 starts at $1099 with 8GB RAM and 256GB SSD.
JSON:"""

try:
    response = llm.invoke(extraction_prompt)
    print(f"Extracted: {response}")
except Exception as e:
    print(f"Error: {e}")

# ============================================
# PART 5: Best Practices
# ============================================

print("\n" + "=" * 60)
print("PART 5: Few-Shot Best Practices")
print("=" * 60)

best_practices = """
EXAMPLE SELECTION GUIDELINES:

1. NUMBER OF EXAMPLES
   - Start with 3-5 examples
   - More examples = more consistent output format
   - More examples = higher token cost
   - Test to find optimal number for your task

2. EXAMPLE DIVERSITY
   - Cover edge cases
   - Include different categories/classes
   - Vary complexity levels
   - Represent real-world distribution

3. EXAMPLE QUALITY
   ✓ Clear, correct, consistent format
   ✓ Representative of desired output
   ✓ No ambiguous cases
   ✗ Avoid contradicting examples
   ✗ Avoid overly long examples

4. EXAMPLE ORDER
   - Most similar examples closer to the query (recency bias)
   - Place hardest examples first
   - Consistent order during evaluation

5. WHEN FEW-SHOT HELPS MOST
   ✓ Specific output format (JSON, tables)
   ✓ Classification with custom categories
   ✓ Domain-specific terminology
   ✓ Consistent style/tone
   ✗ Simple factual questions
   ✗ Creative/open-ended generation

ANTI-PATTERNS TO AVOID:

1. Too many examples → Token waste, diminishing returns
2. Inconsistent formatting → Confuses the model
3. All positive examples → Model doesn't learn boundaries
4. Overly complex examples → Model may not generalize
5. Hard-coded examples → Use dynamic selection for variety
"""
print(best_practices)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 60)
print("INTERVIEW TIPS: Few-Shot Learning")
print("=" * 60)

tips = """
COMMON INTERVIEW QUESTIONS:

1. "When would you use few-shot vs fine-tuning?"

   Few-shot when:
   - Quick iteration needed
   - Limited training data
   - Task is straightforward
   - Cost sensitivity

   Fine-tuning when:
   - Consistent, high-volume task
   - Specific domain expertise needed
   - Few-shot quality insufficient
   - Can amortize training cost

2. "How do you select examples for few-shot prompting?"

   Answer:
   - Start with diverse, high-quality examples
   - Use semantic similarity for dynamic selection
   - Include edge cases and different categories
   - Test with held-out examples
   - Iterate based on failure cases

3. "How many examples should you use?"

   Answer:
   - It depends on the task complexity
   - Start with 3-5 examples
   - Measure performance vs. token cost
   - More examples for: complex formats, many classes
   - Fewer examples for: simple tasks, long inputs

4. "How do you handle class imbalance in few-shot?"

   Answer:
   - Ensure all classes are represented
   - Don't mirror real-world distribution blindly
   - Consider separate examples for rare classes
   - Test specifically on minority classes

5. "What's the difference between few-shot and in-context learning?"

   Answer:
   - In-context learning is the broader concept
   - Few-shot is a specific technique (providing examples)
   - Other in-context techniques: chain-of-thought, instructions
   - All rely on model's ability to learn from context

PRACTICAL DEMONSTRATION:

Show you can:
1. Write effective few-shot prompts
2. Choose appropriate number of examples
3. Use dynamic example selection
4. Measure and iterate on quality
"""
print(tips)

print("\n✓ Module completed! Practice creating few-shot prompts for different tasks.")
