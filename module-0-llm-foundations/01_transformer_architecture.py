"""
Module 0.1: Transformer Architecture - How LLMs Work
=====================================================

This module explains the fundamental architecture behind modern LLMs.
Understanding these concepts helps you make better decisions when building
RAG systems and working with different models.

Learning Objectives:
- Understand the Transformer architecture
- Learn how attention mechanisms work
- Understand tokens and context windows
- Know the difference between encoder, decoder, and encoder-decoder models

Prerequisites:
- Basic Python knowledge
- pip install transformers torch numpy matplotlib
"""

import numpy as np
from typing import List, Tuple, Optional

# =============================================================================
# PART 1: WHAT IS A TRANSFORMER?
# =============================================================================

"""
THE TRANSFORMER ARCHITECTURE
============================

Before Transformers (2017), NLP used RNNs/LSTMs which processed text sequentially.
Transformers introduced "attention" - allowing the model to look at ALL tokens
at once, enabling massive parallelization and better long-range dependencies.

┌─────────────────────────────────────────────────────────────────────────────┐
│                         TRANSFORMER ARCHITECTURE                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Input: "The cat sat on the mat"                                           │
│              │                                                               │
│              ▼                                                               │
│   ┌─────────────────────┐                                                   │
│   │   TOKEN EMBEDDINGS  │  Convert words to vectors                        │
│   │   + POSITIONAL ENC  │  Add position information                        │
│   └─────────────────────┘                                                   │
│              │                                                               │
│              ▼                                                               │
│   ┌─────────────────────┐                                                   │
│   │   ATTENTION LAYERS  │  "Which words should I focus on?"                │
│   │   (Multi-Head)      │  Multiple attention "perspectives"               │
│   └─────────────────────┘                                                   │
│              │                                                               │
│              ▼                                                               │
│   ┌─────────────────────┐                                                   │
│   │   FEED-FORWARD      │  Process attention outputs                       │
│   │   NEURAL NETWORK    │  Add non-linearity                               │
│   └─────────────────────┘                                                   │
│              │                                                               │
│              ▼                                                               │
│   ┌─────────────────────┐                                                   │
│   │   OUTPUT LAYER      │  Predict next token probabilities                │
│   └─────────────────────┘                                                   │
│              │                                                               │
│              ▼                                                               │
│   Output: Probability distribution over vocabulary                          │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

KEY INSIGHT: Transformers can process all tokens in parallel, unlike RNNs
which must process one at a time. This is why training became so much faster.
"""


# =============================================================================
# PART 2: UNDERSTANDING ATTENTION
# =============================================================================

def simple_attention_example():
    """
    Demonstrate attention with a simple example.

    Attention answers: "For each word, which other words are most relevant?"

    Example: "The cat sat on the mat because it was tired"
    Question: What does "it" refer to?

    Attention helps the model understand that "it" relates to "cat"
    by computing similarity scores between all word pairs.
    """

    # Simple sentence
    sentence = ["The", "cat", "sat", "because", "it", "was", "tired"]

    # Simplified attention scores (in reality, these are learned)
    # Higher score = more attention between words
    # Notice "it" (index 4) has high attention to "cat" (index 1)
    attention_scores = {
        ("it", "The"): 0.05,
        ("it", "cat"): 0.70,      # High attention - "it" refers to "cat"
        ("it", "sat"): 0.10,
        ("it", "because"): 0.05,
        ("it", "was"): 0.05,
        ("it", "tired"): 0.05,
    }

    print("ATTENTION EXAMPLE: What does 'it' refer to?")
    print("=" * 50)
    print(f"Sentence: {' '.join(sentence)}")
    print("\nAttention scores from 'it' to other words:")

    for (src, tgt), score in sorted(attention_scores.items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 20)
        print(f"  it → {tgt:10} : {score:.2f} {bar}")

    print("\n→ The model learns that 'it' most likely refers to 'cat'")

    return attention_scores


def self_attention_math():
    """
    The actual math behind self-attention (simplified).

    For each token, we compute:
    1. Query (Q): "What am I looking for?"
    2. Key (K): "What do I contain?"
    3. Value (V): "What information do I provide?"

    Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V
    """

    print("\nSELF-ATTENTION MATHEMATICS")
    print("=" * 50)

    # Simplified example with 3 tokens, dimension 4
    np.random.seed(42)

    # Token embeddings (normally learned, here random)
    embeddings = np.random.randn(3, 4)  # 3 tokens, 4 dimensions
    tokens = ["cat", "sat", "mat"]

    # Weight matrices (normally learned)
    W_q = np.random.randn(4, 4) * 0.1
    W_k = np.random.randn(4, 4) * 0.1
    W_v = np.random.randn(4, 4) * 0.1

    # Compute Q, K, V
    Q = embeddings @ W_q  # Queries
    K = embeddings @ W_k  # Keys
    V = embeddings @ W_v  # Values

    # Compute attention scores
    d_k = K.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)

    # Apply softmax to get attention weights
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    attention_weights = softmax(scores)

    # Compute output
    output = attention_weights @ V

    print("Step 1: Token Embeddings")
    for i, token in enumerate(tokens):
        print(f"  {token}: {embeddings[i][:2]}... (showing first 2 dims)")

    print("\nStep 2: Compute Q, K, V by multiplying with learned weights")
    print("  Q = Embeddings × W_q")
    print("  K = Embeddings × W_k")
    print("  V = Embeddings × W_v")

    print("\nStep 3: Attention Scores = softmax(Q·K^T / √d_k)")
    print("  Attention weights (each row sums to 1):")
    for i, token in enumerate(tokens):
        weights_str = ", ".join([f"{w:.2f}" for w in attention_weights[i]])
        print(f"  {token} attends to [{weights_str}]")

    print("\nStep 4: Output = Attention_weights × V")
    print("  This creates a weighted combination of all value vectors")

    return attention_weights


# =============================================================================
# PART 3: MULTI-HEAD ATTENTION
# =============================================================================

"""
MULTI-HEAD ATTENTION
====================

Instead of computing attention once, we do it multiple times ("heads")
with different learned projections. This allows the model to:

1. Attend to different positions
2. Capture different types of relationships
3. Learn different "perspectives" on the data

Example heads might learn:
- Head 1: Subject-verb relationships
- Head 2: Adjective-noun relationships
- Head 3: Long-range dependencies
- Head 4: Coreference (pronouns to nouns)

┌─────────────────────────────────────────────────────────────────┐
│                     MULTI-HEAD ATTENTION                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Input                                                          │
│     │                                                            │
│     ├──────────┬──────────┬──────────┬──────────┐               │
│     ▼          ▼          ▼          ▼          │               │
│   ┌────┐    ┌────┐    ┌────┐    ┌────┐         │               │
│   │Head│    │Head│    │Head│    │Head│   ...   │               │
│   │ 1  │    │ 2  │    │ 3  │    │ 4  │         │               │
│   └────┘    └────┘    └────┘    └────┘         │               │
│     │          │          │          │          │               │
│     └──────────┴──────────┴──────────┴──────────┘               │
│                         │                                        │
│                    Concatenate                                   │
│                         │                                        │
│                    Linear Layer                                  │
│                         │                                        │
│                      Output                                      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

GPT-3 uses 96 attention heads
GPT-4 likely uses even more
"""


# =============================================================================
# PART 4: MODEL TYPES
# =============================================================================

def explain_model_types():
    """
    Three main Transformer architectures:

    1. ENCODER-ONLY (BERT, RoBERTa)
       - Sees all tokens at once (bidirectional)
       - Good for: classification, embeddings, understanding
       - Used in: semantic search, sentence embeddings

    2. DECODER-ONLY (GPT, Claude, Llama)
       - Sees only previous tokens (causal/autoregressive)
       - Good for: text generation, completion
       - Used in: chatbots, code generation, RAG

    3. ENCODER-DECODER (T5, BART)
       - Encoder sees full input, decoder generates output
       - Good for: translation, summarization
       - Used in: specific transformation tasks
    """

    print("\nMODEL ARCHITECTURE TYPES")
    print("=" * 60)

    architectures = {
        "Encoder-Only": {
            "examples": ["BERT", "RoBERTa", "DeBERTa"],
            "attention": "Bidirectional (sees all tokens)",
            "use_cases": ["Embeddings", "Classification", "NER"],
            "rag_use": "Creating embeddings for vector search"
        },
        "Decoder-Only": {
            "examples": ["GPT-4", "Claude", "Llama", "Mistral"],
            "attention": "Causal (sees only previous tokens)",
            "use_cases": ["Text generation", "Chat", "Code"],
            "rag_use": "Generating answers from retrieved context"
        },
        "Encoder-Decoder": {
            "examples": ["T5", "BART", "Flan-T5"],
            "attention": "Encoder: bidirectional, Decoder: causal",
            "use_cases": ["Translation", "Summarization"],
            "rag_use": "Summarizing retrieved documents"
        }
    }

    for arch_name, details in architectures.items():
        print(f"\n{arch_name}")
        print("-" * 40)
        print(f"  Examples: {', '.join(details['examples'])}")
        print(f"  Attention: {details['attention']}")
        print(f"  Use cases: {', '.join(details['use_cases'])}")
        print(f"  RAG use: {details['rag_use']}")


# =============================================================================
# PART 5: VISUALIZING ATTENTION WITH REAL MODELS
# =============================================================================

def visualize_attention_with_transformers():
    """
    Use HuggingFace Transformers to visualize actual attention patterns.

    Requirements:
        pip install transformers torch
    """
    try:
        from transformers import AutoTokenizer, AutoModel
        import torch

        print("\nVISUALIZING REAL ATTENTION PATTERNS")
        print("=" * 60)

        # Load a small BERT model
        model_name = "prajjwal1/bert-tiny"  # Tiny for speed
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name, output_attentions=True)

        # Example sentence
        text = "The cat sat on the mat because it was soft"
        inputs = tokenizer(text, return_tensors="pt")

        # Get attention weights
        with torch.no_grad():
            outputs = model(**inputs)

        # outputs.attentions is a tuple of attention weights per layer
        # Shape: (batch, num_heads, seq_len, seq_len)
        attention = outputs.attentions[-1]  # Last layer

        # Average across heads
        avg_attention = attention[0].mean(dim=0)

        # Get tokens
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

        print(f"Sentence: {text}")
        print(f"Tokens: {tokens}")
        print(f"\nAttention from 'it' (token 9) to other tokens:")

        it_index = tokens.index("it") if "it" in tokens else 8

        for i, (token, score) in enumerate(zip(tokens, avg_attention[it_index])):
            bar = "█" * int(score.item() * 30)
            print(f"  {token:12} : {score.item():.3f} {bar}")

        return avg_attention

    except ImportError:
        print("Install transformers and torch to run this example:")
        print("  pip install transformers torch")
        return None


# =============================================================================
# PART 6: WHY THIS MATTERS FOR RAG
# =============================================================================

"""
WHY UNDERSTANDING TRANSFORMERS MATTERS FOR RAG
==============================================

1. CONTEXT WINDOW LIMITATIONS
   - Transformers have fixed context windows (4K, 8K, 32K, 128K tokens)
   - Attention is O(n²) in memory - longer contexts = more resources
   - RAG helps by retrieving only relevant content to fit in context

2. CHOOSING EMBEDDING MODELS
   - Encoder models (BERT variants) are best for embeddings
   - They see the full text bidirectionally
   - Understanding this helps pick the right model

3. CHUNKING STRATEGY
   - Attention works best when related info is close together
   - Chunking should preserve semantic units
   - Understanding attention helps design better chunks

4. PROMPT ENGINEERING
   - Models attend more to certain positions (beginning, end)
   - "Lost in the middle" problem - middle content gets less attention
   - Place important info at start or end of prompts

5. MODEL SELECTION
   - Decoder-only models (GPT, Claude) for generation
   - Encoder models (BERT) for embeddings
   - Different models have different strengths

PRACTICAL IMPLICATIONS:
- Use specialized embedding models, not generation models for search
- Keep retrieved chunks concise to maximize attention
- Place most relevant context first in your prompts
- Consider context window when selecting models
"""


# =============================================================================
# PART 7: HANDS-ON EXERCISES
# =============================================================================

def exercise_attention_visualization():
    """
    EXERCISE 1: Visualize Attention

    Task: Modify the text and observe how attention patterns change.

    Try these sentences:
    1. "The dog chased the cat because it was fast"
       - What does "it" attend to? dog or cat?

    2. "The trophy didn't fit in the suitcase because it was too big"
       - What does "it" attend to? trophy or suitcase?

    3. "The lawyers asked the judges to recuse themselves"
       - What does "themselves" attend to?
    """
    print("\nEXERCISE 1: Attention Visualization")
    print("=" * 50)
    print("Modify the text in visualize_attention_with_transformers()")
    print("and observe how attention patterns change for pronouns.")


def exercise_context_window():
    """
    EXERCISE 2: Context Window Experiment

    Task: Understand how context length affects model behavior.

    1. Try asking a question about text at the beginning vs middle vs end
    2. Observe if accuracy differs based on position
    3. This demonstrates the "lost in the middle" phenomenon
    """
    print("\nEXERCISE 2: Context Window Experiment")
    print("=" * 50)
    print("Place key information at different positions (start, middle, end)")
    print("and test if the model retrieves it equally well.")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 0.1: TRANSFORMER ARCHITECTURE - HOW LLMS WORK")
    print("=" * 70)

    # Run examples
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Simple Attention")
    print("=" * 70)
    simple_attention_example()

    print("\n" + "=" * 70)
    print("EXAMPLE 2: Self-Attention Mathematics")
    print("=" * 70)
    self_attention_math()

    print("\n" + "=" * 70)
    print("EXAMPLE 3: Model Architecture Types")
    print("=" * 70)
    explain_model_types()

    print("\n" + "=" * 70)
    print("EXAMPLE 4: Real Attention Visualization")
    print("=" * 70)
    visualize_attention_with_transformers()

    print("\n" + "=" * 70)
    print("EXERCISES")
    print("=" * 70)
    exercise_attention_visualization()
    exercise_context_window()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. Transformers use ATTENTION to understand relationships between all tokens
    2. Multi-head attention allows learning multiple types of relationships
    3. Encoder models (BERT) are best for embeddings - bidirectional attention
    4. Decoder models (GPT) are best for generation - causal attention
    5. Context windows are limited - RAG helps by retrieving relevant content
    6. Understanding attention helps design better chunking and prompts

    NEXT: Module 0.2 - Tokenization and Embeddings
    """)
