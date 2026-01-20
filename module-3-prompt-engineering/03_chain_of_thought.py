"""
Module 3: Prompt Engineering - Chain-of-Thought (CoT)
=====================================================

Master chain-of-thought prompting for complex reasoning tasks.
CoT is crucial for improving accuracy on math, logic, and multi-step problems.

Key Concepts:
- Standard CoT prompting
- Zero-shot CoT ("Let's think step by step")
- Self-consistency
- Tree-of-thought
- When CoT helps (and when it hurts)

Run: python 03_chain_of_thought.py
"""

import os
from typing import List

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
# PART 1: The Problem with Direct Answers
# ============================================

print("=" * 60)
print("PART 1: Direct Answer vs Chain-of-Thought")
print("=" * 60)

# Complex word problem
problem = """
A farmer has 3 fields. The first field has 12 cows, the second has twice as many
cows as the first, and the third has 5 fewer cows than the second.
How many cows does the farmer have in total?
"""

# Direct answer prompt
direct_prompt = f"""Answer this math problem:
{problem}
Answer (just the number):"""

# Chain-of-thought prompt
cot_prompt = f"""Solve this math problem step by step:
{problem}
Let's solve this step by step:
1."""

print("--- Direct Answer Approach ---")
try:
    response = llm.invoke(direct_prompt)
    print(f"Direct answer: {response}")
except Exception as e:
    print(f"Error: {e}")

print("\n--- Chain-of-Thought Approach ---")
try:
    response = llm.invoke(cot_prompt)
    print(f"CoT answer:\n{response}")
except Exception as e:
    print(f"Error: {e}")

print("\nCorrect calculation:")
print("Field 1: 12 cows")
print("Field 2: 12 × 2 = 24 cows")
print("Field 3: 24 - 5 = 19 cows")
print("Total: 12 + 24 + 19 = 55 cows")

# ============================================
# PART 2: Zero-Shot Chain-of-Thought
# ============================================

print("\n" + "=" * 60)
print("PART 2: Zero-Shot CoT (The Magic Phrase)")
print("=" * 60)

# The magic phrase: "Let's think step by step"
logic_problem = """
If all roses are flowers, and some flowers fade quickly,
can we conclude that some roses fade quickly?
"""

# Without CoT
without_cot = f"""Answer this logic question:
{logic_problem}
Answer (yes/no):"""

# With zero-shot CoT
with_cot = f"""Answer this logic question:
{logic_problem}
Let's think step by step:"""

print("Logic Problem:", logic_problem.strip())

print("\n--- Without CoT ---")
try:
    response = llm.invoke(without_cot)
    print(f"Answer: {response}")
except Exception as e:
    print(f"Error: {e}")

print("\n--- With Zero-Shot CoT ---")
try:
    response = llm.invoke(with_cot)
    print(f"Answer:\n{response}")
except Exception as e:
    print(f"Error: {e}")

print("\nCorrect answer: NO")
print("Explanation: 'Some flowers fade quickly' doesn't mean ALL flowers do.")
print("Roses are flowers, but they might be in the set that doesn't fade quickly.")

# ============================================
# PART 3: Few-Shot Chain-of-Thought
# ============================================

print("\n" + "=" * 60)
print("PART 3: Few-Shot Chain-of-Thought")
print("=" * 60)

few_shot_cot = """Solve each problem step by step.

Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. Each can has 3 balls. How many tennis balls does he have now?
A: Let's think step by step.
1. Roger starts with 5 balls
2. He buys 2 cans × 3 balls = 6 balls
3. Total: 5 + 6 = 11 balls
Answer: 11

Q: A train travels at 60 mph for 2 hours, then 40 mph for 3 hours. What is the total distance traveled?
A: Let's think step by step.
1. First leg: 60 mph × 2 hours = 120 miles
2. Second leg: 40 mph × 3 hours = 120 miles
3. Total: 120 + 120 = 240 miles
Answer: 240

Q: A store sells apples for $2 each and oranges for $3 each. If I buy 4 apples and 5 oranges, and pay with a $50 bill, how much change do I get?
A: Let's think step by step."""

print("Few-Shot CoT Example:")
try:
    response = llm.invoke(few_shot_cot)
    print(response)
except Exception as e:
    print(f"Error: {e}")

print("\nCorrect calculation:")
print("Apples: 4 × $2 = $8")
print("Oranges: 5 × $3 = $15")
print("Total: $8 + $15 = $23")
print("Change: $50 - $23 = $27")

# ============================================
# PART 4: Self-Consistency
# ============================================

print("\n" + "=" * 60)
print("PART 4: Self-Consistency (Multiple Reasoning Paths)")
print("=" * 60)

from collections import Counter

def self_consistency_solve(problem: str, num_samples: int = 3) -> str:
    """
    Generate multiple reasoning paths and take majority vote.
    Uses higher temperature for diversity.
    """
    if USE_OLLAMA:
        diverse_llm = Ollama(model="llama3.2", temperature=0.7)
    else:
        diverse_llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

    prompt = f"""Solve this problem step by step, then give a final numeric answer.

Problem: {problem}

Solution:"""

    answers = []
    print(f"Generating {num_samples} reasoning paths...")

    for i in range(num_samples):
        try:
            response = diverse_llm.invoke(prompt)
            print(f"\n--- Path {i+1} ---")
            print(response[:300] + "...")

            # Extract numeric answer (simple extraction)
            # In production, use more robust extraction
            import re
            numbers = re.findall(r'\b\d+\b', response.split('\n')[-1])
            if numbers:
                answers.append(numbers[-1])
        except Exception as e:
            print(f"Error: {e}")

    if answers:
        # Majority vote
        vote_result = Counter(answers).most_common(1)[0]
        print(f"\n--- Self-Consistency Result ---")
        print(f"Answers found: {answers}")
        print(f"Majority answer: {vote_result[0]} (appeared {vote_result[1]} times)")
        return vote_result[0]
    return "No consensus"

# Test self-consistency
test_problem = "A store has 156 books. If 38 books are sold on Monday and 47 books are sold on Tuesday, how many books are left?"

print(f"\nProblem: {test_problem}")
result = self_consistency_solve(test_problem, num_samples=3)
print(f"\nFinal answer: {result}")
print("Correct answer: 156 - 38 - 47 = 71")

# ============================================
# PART 5: Structured CoT Templates
# ============================================

print("\n" + "=" * 60)
print("PART 5: Structured CoT Templates")
print("=" * 60)

# Template for complex analysis
analysis_template = """Analyze this situation using a structured approach.

Situation: {situation}

## Step 1: Identify the Key Facts
What are the important facts given?

## Step 2: Identify What We Need to Find
What is the question asking for?

## Step 3: Plan the Approach
What steps do we need to take?

## Step 4: Execute the Plan
Show the work for each step.

## Step 5: Verify the Answer
Does our answer make sense?

## Final Answer:
State the answer clearly.
"""

situation = """
A company's revenue increased by 20% in Q1, decreased by 10% in Q2,
and increased by 15% in Q3. If the starting revenue was $100,000,
what is the revenue at the end of Q3?
"""

prompt = analysis_template.format(situation=situation)
print("Structured Analysis:")
try:
    response = llm.invoke(prompt)
    print(response)
except Exception as e:
    print(f"Error: {e}")

print("\nCorrect calculation:")
print("Start: $100,000")
print("After Q1 (+20%): $100,000 × 1.20 = $120,000")
print("After Q2 (-10%): $120,000 × 0.90 = $108,000")
print("After Q3 (+15%): $108,000 × 1.15 = $124,200")

# ============================================
# PART 6: When to Use CoT
# ============================================

print("\n" + "=" * 60)
print("PART 6: When to Use Chain-of-Thought")
print("=" * 60)

usage_guide = """
WHEN CoT HELPS:
✓ Math word problems
✓ Multi-step logical reasoning
✓ Complex decision making
✓ Code debugging/tracing
✓ Causal reasoning
✓ Tasks requiring working memory

WHEN CoT DOESN'T HELP (or hurts):
✗ Simple factual recall ("What's the capital of France?")
✗ Simple classification
✗ Creative writing
✗ Very short responses needed
✗ Time-critical applications (adds latency)

COST-BENEFIT ANALYSIS:

Task Type                    | CoT Benefit | Token Cost
-----------------------------|-------------|------------
Arithmetic word problems     | High        | Medium
Multi-hop reasoning          | High        | Medium
Simple Q&A                   | None/Negative| Waste
Code generation              | Medium      | Medium
Summarization                | Low         | Medium
Classification               | Low-Medium  | Medium

TIPS FOR EFFECTIVE CoT:

1. Use clear step markers ("Step 1:", "First,", "1.")
2. Include intermediate calculations
3. Verify the final answer
4. Keep reasoning relevant (avoid tangents)
5. Use consistent formatting
"""
print(usage_guide)

# ============================================
# PART 7: Advanced CoT Techniques
# ============================================

print("\n" + "=" * 60)
print("PART 7: Advanced CoT Techniques")
print("=" * 60)

advanced_techniques = """
1. PLAN-AND-SOLVE PROMPTING
   - First: Ask LLM to create a plan
   - Then: Execute the plan step by step

   Prompt: "Let's first understand the problem and devise a plan.
   Then, let's carry out the plan to solve the problem step by step."

2. TREE-OF-THOUGHT (ToT)
   - Explore multiple reasoning paths
   - Evaluate each path's promise
   - Backtrack if needed
   - Best for problems with clear intermediate states

3. LEAST-TO-MOST PROMPTING
   - Break complex problem into simpler sub-problems
   - Solve sub-problems in order
   - Use earlier answers for later sub-problems

4. CHAIN-OF-VERIFICATION
   - Generate initial answer
   - Create verification questions
   - Answer verification questions
   - Revise if inconsistencies found

5. SCRATCHPAD PROMPTING
   - Encourage model to use a "scratchpad" for working
   - Separate working area from final answer
   - Useful for complex calculations

EXAMPLE - Least-to-Most:

Complex Problem: Calculate total interest on a loan with compounding

Sub-problems:
1. What is the formula for compound interest?
2. What are the values for principal, rate, and time?
3. Plug in values and calculate
4. Interpret the result
"""
print(advanced_techniques)

# ============================================
# INTERVIEW TIPS
# ============================================

print("\n" + "=" * 60)
print("INTERVIEW TIPS: Chain-of-Thought")
print("=" * 60)

tips = """
COMMON INTERVIEW QUESTIONS:

1. "What is chain-of-thought prompting and why does it work?"

   Answer:
   - CoT prompts the model to show intermediate reasoning steps
   - Works because:
     a) Breaks complex problems into manageable steps
     b) Reduces compounding errors
     c) Allows model to use "working memory" in context
     d) Mirrors how humans solve complex problems
   - Research: Wei et al. (2022) showed significant improvements

2. "When would you NOT use chain-of-thought?"

   Answer:
   - Simple factual queries (adds unnecessary tokens)
   - When latency is critical
   - Tasks where the answer is obvious
   - Creative tasks where reasoning may constrain creativity
   - When token cost is a major concern

3. "How does self-consistency improve CoT?"

   Answer:
   - Generate multiple reasoning paths (high temperature)
   - Take majority vote on final answers
   - Reduces errors from single faulty reasoning chain
   - Trade-off: Higher cost (multiple API calls)

4. "How do you evaluate if CoT is helping?"

   Answer:
   - A/B test with and without CoT
   - Measure accuracy on held-out test set
   - Check if intermediate steps are correct (not just final answer)
   - Monitor token usage and latency

5. "Explain Tree-of-Thought vs Chain-of-Thought"

   Answer:
   - CoT: Single linear reasoning path
   - ToT: Multiple branching paths with backtracking
   - ToT better for: puzzles, planning, search problems
   - ToT trade-off: Much higher compute cost

PRACTICAL DEMONSTRATION:

In an interview, show you can:
1. Identify when CoT is appropriate
2. Write effective CoT prompts
3. Implement self-consistency
4. Measure improvement quantitatively
"""
print(tips)

print("\n✓ Module completed! Practice CoT on different problem types.")
