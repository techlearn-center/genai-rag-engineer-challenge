"""
Module 0.2: Tokenization and Embeddings
=======================================

This module covers how text is converted to numbers that models can process.
Understanding tokenization is crucial for cost estimation, context management,
and debugging LLM applications.

Learning Objectives:
- Understand how tokenization works (BPE, WordPiece, SentencePiece)
- Learn why tokenization matters for costs and context windows
- Compare different tokenizers
- Understand the relationship between tokens and embeddings

Prerequisites:
- Basic Python knowledge
- pip install tiktoken transformers sentence-transformers
"""

from typing import List, Dict, Tuple
import json

# =============================================================================
# PART 1: WHAT IS TOKENIZATION?
# =============================================================================

"""
TOKENIZATION: TEXT → NUMBERS
============================

LLMs don't understand text directly. They work with numbers (tokens).
Tokenization is the process of converting text to a sequence of token IDs.

Example: "Hello, world!" → [15496, 11, 995, 0]

WHY NOT JUST USE CHARACTERS OR WORDS?
-------------------------------------

Characters: Too fine-grained
- "Hello" = ['H', 'e', 'l', 'l', 'o'] = 5 tokens
- Very long sequences, hard to learn patterns

Words: Too coarse
- Unknown words ("ChatGPT") can't be handled
- Vocabulary would be enormous
- Different forms of same word treated differently

Subwords (BPE): Just right!
- Common words → single token: "the" = 1 token
- Rare words → multiple tokens: "ChatGPT" = "Chat" + "G" + "PT" = 3 tokens
- Balances vocabulary size and sequence length

┌─────────────────────────────────────────────────────────────────────────────┐
│                         TOKENIZATION PROCESS                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Input: "The transformer model is amazing!"                                │
│                          │                                                   │
│                          ▼                                                   │
│   ┌─────────────────────────────────────────┐                               │
│   │           TOKENIZER                      │                               │
│   │   (BPE, WordPiece, or SentencePiece)    │                               │
│   └─────────────────────────────────────────┘                               │
│                          │                                                   │
│                          ▼                                                   │
│   Tokens: ["The", " transform", "er", " model", " is", " amazing", "!"]     │
│                          │                                                   │
│                          ▼                                                   │
│   Token IDs: [464, 6121, 263, 2746, 318, 4998, 0]                           │
│                                                                              │
│   Note: Some tokenizers include spaces as part of tokens (leading space)    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""


# =============================================================================
# PART 2: TOKENIZATION ALGORITHMS
# =============================================================================

def explain_bpe():
    """
    Byte Pair Encoding (BPE) - Used by GPT models

    BPE starts with individual characters and iteratively merges
    the most frequent pairs until reaching the desired vocabulary size.

    Training process:
    1. Start with character vocabulary
    2. Count all adjacent pairs
    3. Merge most frequent pair
    4. Repeat until vocabulary size reached
    """

    print("BYTE PAIR ENCODING (BPE) EXAMPLE")
    print("=" * 50)

    # Simplified BPE demonstration
    corpus = "low lower lowest low"

    # Initial: split into characters (simplified)
    print(f"Corpus: '{corpus}'")
    print("\nStep 1: Start with characters")
    vocab = list(set(corpus.replace(" ", "")))
    print(f"  Initial vocab: {sorted(vocab)}")

    # Simulated merge steps
    merges = [
        ("l", "o", "lo"),
        ("lo", "w", "low"),
        ("e", "r", "er"),
        ("e", "s", "es"),
    ]

    print("\nStep 2: Iteratively merge frequent pairs")
    for char1, char2, merged in merges:
        print(f"  Merge '{char1}' + '{char2}' → '{merged}'")

    print("\nFinal: 'lowest' tokenizes as ['low', 'es', 't']")
    print("  - 'low' is common, so it's one token")
    print("  - 'est' is split because 'es' was merged first")


def explain_wordpiece():
    """
    WordPiece - Used by BERT models

    Similar to BPE but uses likelihood instead of frequency.
    Subword tokens start with ## to indicate continuation.

    Example: "embedding" → ["em", "##bed", "##ding"]
    """

    print("\nWORDPIECE (BERT) EXAMPLE")
    print("=" * 50)

    examples = {
        "embedding": ["em", "##bed", "##ding"],
        "unbelievable": ["un", "##bel", "##ie", "##va", "##ble"],
        "transformer": ["transform", "##er"],
        "the": ["the"],  # Common word = single token
    }

    print("WordPiece uses ## prefix for continuation tokens:\n")
    for word, tokens in examples.items():
        print(f"  '{word}' → {tokens}")

    print("\nThe ## tells the model this is NOT a word start")


# =============================================================================
# PART 3: HANDS-ON TOKENIZATION
# =============================================================================

def tokenize_with_tiktoken():
    """
    Use tiktoken (OpenAI's tokenizer) to tokenize text.

    This is what GPT-3.5, GPT-4, and OpenAI embeddings use.
    """
    try:
        import tiktoken

        print("\nTIKTOKEN (OpenAI) TOKENIZATION")
        print("=" * 50)

        # Different encodings for different models
        encodings = {
            "cl100k_base": "GPT-4, GPT-3.5-turbo, text-embedding-ada-002",
            "p50k_base": "GPT-3, Codex",
            "o200k_base": "GPT-4o"
        }

        # Use GPT-4's encoding
        enc = tiktoken.get_encoding("cl100k_base")

        examples = [
            "Hello, world!",
            "The quick brown fox jumps over the lazy dog.",
            "Tokenization is fascinating!",
            "GPT-4 uses cl100k_base encoding.",
            "🎉 Emojis are tokens too! 🚀",
            "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
        ]

        print(f"Using encoding: cl100k_base (GPT-4)\n")

        for text in examples:
            tokens = enc.encode(text)
            token_strings = [enc.decode([t]) for t in tokens]

            print(f"Text: {text[:50]}{'...' if len(text) > 50 else ''}")
            print(f"  Tokens ({len(tokens)}): {tokens[:10]}{'...' if len(tokens) > 10 else ''}")
            print(f"  Decoded: {token_strings[:10]}{'...' if len(token_strings) > 10 else ''}")
            print()

        return enc

    except ImportError:
        print("Install tiktoken: pip install tiktoken")
        return None


def tokenize_with_transformers():
    """
    Use HuggingFace tokenizers for BERT, Llama, etc.
    """
    try:
        from transformers import AutoTokenizer

        print("\nHUGGINGFACE TOKENIZERS")
        print("=" * 50)

        text = "The transformer architecture revolutionized NLP."

        tokenizers = {
            "bert-base-uncased": "BERT (WordPiece)",
            "gpt2": "GPT-2 (BPE)",
            # "meta-llama/Llama-2-7b-hf": "Llama 2 (BPE)",  # Requires auth
        }

        for model_name, description in tokenizers.items():
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                tokens = tokenizer.tokenize(text)
                token_ids = tokenizer.encode(text)

                print(f"\n{description} ({model_name})")
                print(f"  Text: {text}")
                print(f"  Tokens ({len(tokens)}): {tokens}")
                print(f"  Token IDs: {token_ids}")
            except Exception as e:
                print(f"\n{description}: Error loading - {e}")

    except ImportError:
        print("Install transformers: pip install transformers")


# =============================================================================
# PART 4: TOKEN COUNTING FOR COST ESTIMATION
# =============================================================================

def estimate_costs():
    """
    Understanding tokens is crucial for cost estimation.

    OpenAI Pricing (as of 2024):
    - GPT-4o: $5 / 1M input tokens, $15 / 1M output tokens
    - GPT-4 Turbo: $10 / 1M input tokens, $30 / 1M output tokens
    - text-embedding-ada-002: $0.10 / 1M tokens

    Rule of thumb: 1 token ≈ 4 characters ≈ 0.75 words (English)
    """

    print("\nTOKEN COST ESTIMATION")
    print("=" * 50)

    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")

        # Sample RAG scenario
        scenarios = [
            {
                "name": "Simple Q&A",
                "system_prompt": "You are a helpful assistant.",
                "retrieved_context": "The product costs $99. It comes in red, blue, and green. Free shipping on orders over $50.",
                "user_question": "How much does the product cost?",
                "expected_output_tokens": 20,
            },
            {
                "name": "Document Analysis",
                "system_prompt": "You are a document analysis expert. Analyze the following document and provide a summary.",
                "retrieved_context": "Lorem ipsum " * 500,  # ~1000 tokens of context
                "user_question": "Summarize the key points of this document.",
                "expected_output_tokens": 200,
            },
            {
                "name": "Code Generation",
                "system_prompt": "You are a Python expert. Write clean, documented code.",
                "retrieved_context": "API Reference: The function takes parameters x, y, z and returns a tuple of results...",
                "user_question": "Write a function to process user data according to the API spec.",
                "expected_output_tokens": 300,
            },
        ]

        # Pricing per 1M tokens
        pricing = {
            "gpt-4o": {"input": 5.0, "output": 15.0},
            "gpt-4-turbo": {"input": 10.0, "output": 30.0},
            "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
        }

        for scenario in scenarios:
            # Count input tokens
            full_input = f"{scenario['system_prompt']}\n\nContext:\n{scenario['retrieved_context']}\n\nQuestion: {scenario['user_question']}"
            input_tokens = len(enc.encode(full_input))
            output_tokens = scenario["expected_output_tokens"]

            print(f"\n{scenario['name']}")
            print("-" * 40)
            print(f"  Input tokens: {input_tokens:,}")
            print(f"  Output tokens: {output_tokens:,}")
            print(f"  Total tokens: {input_tokens + output_tokens:,}")

            print("\n  Cost per request:")
            for model, prices in pricing.items():
                input_cost = (input_tokens / 1_000_000) * prices["input"]
                output_cost = (output_tokens / 1_000_000) * prices["output"]
                total_cost = input_cost + output_cost
                print(f"    {model}: ${total_cost:.6f}")

            # Cost at scale
            requests_per_day = 10000
            print(f"\n  At {requests_per_day:,} requests/day:")
            for model, prices in pricing.items():
                input_cost = (input_tokens / 1_000_000) * prices["input"]
                output_cost = (output_tokens / 1_000_000) * prices["output"]
                daily_cost = (input_cost + output_cost) * requests_per_day
                monthly_cost = daily_cost * 30
                print(f"    {model}: ${daily_cost:.2f}/day, ${monthly_cost:.2f}/month")

    except ImportError:
        print("Install tiktoken: pip install tiktoken")


# =============================================================================
# PART 5: CONTEXT WINDOWS
# =============================================================================

"""
CONTEXT WINDOWS
===============

Every model has a maximum context window - the total number of tokens
it can process at once (input + output).

Model Context Windows (2024):
┌─────────────────────────────────────────────────────────────────┐
│ Model              │ Context Window │ Approx. Words │ Pages    │
├─────────────────────────────────────────────────────────────────┤
│ GPT-3.5-turbo     │ 16K tokens     │ ~12,000       │ ~24      │
│ GPT-4             │ 8K / 32K       │ ~6K / ~24K    │ ~12 / 48 │
│ GPT-4-turbo       │ 128K tokens    │ ~96,000       │ ~192     │
│ GPT-4o            │ 128K tokens    │ ~96,000       │ ~192     │
│ Claude 3 Opus     │ 200K tokens    │ ~150,000      │ ~300     │
│ Claude 3.5 Sonnet │ 200K tokens    │ ~150,000      │ ~300     │
│ Llama 3 8B        │ 8K tokens      │ ~6,000        │ ~12      │
│ Llama 3 70B       │ 8K tokens      │ ~6,000        │ ~12      │
│ Gemini 1.5 Pro    │ 1M tokens      │ ~750,000      │ ~1,500   │
└─────────────────────────────────────────────────────────────────┘

WHY THIS MATTERS FOR RAG:
- Retrieved context must fit in the context window
- Leave room for system prompt + user question + response
- Larger windows cost more (attention is O(n²))
- "Lost in the middle" - models attend less to middle content
"""

def context_window_planning():
    """
    Plan your context window usage for RAG.
    """

    print("\nCONTEXT WINDOW PLANNING")
    print("=" * 50)

    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")

        # Typical RAG setup
        context_window = 8192  # GPT-4 default

        system_prompt = """You are a helpful assistant that answers questions based on the provided context.
Always cite your sources by mentioning which document the information came from.
If you cannot find the answer in the context, say "I don't have enough information to answer that."
"""

        user_question = "What are the key features of the product and how does pricing work?"

        # Calculate fixed overhead
        system_tokens = len(enc.encode(system_prompt))
        question_tokens = len(enc.encode(user_question))
        response_buffer = 500  # Leave room for response

        overhead = system_tokens + question_tokens + response_buffer
        available_for_context = context_window - overhead

        print(f"Context Window: {context_window:,} tokens")
        print(f"\nFixed Overhead:")
        print(f"  System prompt: {system_tokens} tokens")
        print(f"  User question: {question_tokens} tokens")
        print(f"  Response buffer: {response_buffer} tokens")
        print(f"  Total overhead: {overhead} tokens")
        print(f"\nAvailable for retrieved context: {available_for_context:,} tokens")

        # Calculate how many chunks you can fit
        chunk_sizes = [256, 512, 1024, 2048]

        print(f"\nChunks that fit:")
        for chunk_size in chunk_sizes:
            num_chunks = available_for_context // chunk_size
            print(f"  {chunk_size}-token chunks: {num_chunks} chunks")

        print(f"\nRecommendation:")
        print(f"  - Use 512-token chunks for good balance")
        print(f"  - Retrieve top 5-10 chunks")
        print(f"  - Place most relevant chunks first (attention bias)")

    except ImportError:
        print("Install tiktoken: pip install tiktoken")


# =============================================================================
# PART 6: EMBEDDINGS
# =============================================================================

"""
EMBEDDINGS: TOKENS → VECTORS
============================

After tokenization, tokens are converted to embeddings - dense vectors
that capture semantic meaning.

Token ID 1234 → [0.12, -0.45, 0.78, ..., 0.33]  (e.g., 768 dimensions)

Key properties:
- Similar meanings → similar vectors
- "king" - "man" + "woman" ≈ "queen" (semantic arithmetic)
- Used for similarity search in RAG

Embedding Models:
┌─────────────────────────────────────────────────────────────────┐
│ Model                    │ Dimensions │ Best For               │
├─────────────────────────────────────────────────────────────────┤
│ text-embedding-ada-002   │ 1536       │ General purpose        │
│ text-embedding-3-small   │ 1536       │ Cost-effective         │
│ text-embedding-3-large   │ 3072       │ Best quality           │
│ all-MiniLM-L6-v2        │ 384        │ Fast, local            │
│ all-mpnet-base-v2       │ 768        │ Better quality, local  │
│ nomic-embed-text        │ 768        │ Ollama, local          │
│ mxbai-embed-large       │ 1024       │ Ollama, high quality   │
└─────────────────────────────────────────────────────────────────┘
"""

def embedding_example():
    """
    Create embeddings and measure similarity.
    """
    try:
        from sentence_transformers import SentenceTransformer
        import numpy as np

        print("\nEMBEDDING EXAMPLE")
        print("=" * 50)

        # Load a local embedding model
        model = SentenceTransformer('all-MiniLM-L6-v2')

        sentences = [
            "The cat sat on the mat.",
            "A feline rested on the rug.",
            "The dog ran in the park.",
            "Machine learning is a subset of AI.",
            "Deep learning uses neural networks.",
        ]

        # Create embeddings
        embeddings = model.encode(sentences)

        print(f"Model: all-MiniLM-L6-v2")
        print(f"Embedding dimensions: {embeddings.shape[1]}")
        print(f"\nSentences and their embedding norms:")
        for i, sent in enumerate(sentences):
            norm = np.linalg.norm(embeddings[i])
            print(f"  {i+1}. '{sent[:40]}...' | norm: {norm:.3f}")

        # Compute cosine similarity
        def cosine_similarity(a, b):
            return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

        print(f"\nCosine Similarity Matrix:")
        print("  " + " ".join([f"  S{i+1}  " for i in range(len(sentences))]))

        for i, sent_i in enumerate(sentences):
            row = f"S{i+1}"
            for j, sent_j in enumerate(sentences):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                row += f" {sim:.3f}"
            print(row)

        print("\nObservations:")
        print("  - S1 (cat/mat) and S2 (feline/rug) are similar (~0.7)")
        print("  - S4 (ML) and S5 (deep learning) are similar (~0.6)")
        print("  - S3 (dog/park) is different from cat sentences")

        return embeddings

    except ImportError:
        print("Install sentence-transformers: pip install sentence-transformers")
        return None


# =============================================================================
# PART 7: TOKENIZATION GOTCHAS
# =============================================================================

def tokenization_gotchas():
    """
    Common tokenization issues to watch out for.
    """

    print("\nTOKENIZATION GOTCHAS")
    print("=" * 50)

    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")

        gotchas = [
            {
                "name": "Whitespace matters",
                "examples": [" hello", "hello", "  hello"],
                "explanation": "Leading/trailing spaces become separate tokens"
            },
            {
                "name": "Numbers are tricky",
                "examples": ["123", "1234", "12345", "1000000"],
                "explanation": "Long numbers split into multiple tokens"
            },
            {
                "name": "Non-English text",
                "examples": ["hello", "こんにちは", "مرحبا", "Привет"],
                "explanation": "Non-English often uses more tokens per word"
            },
            {
                "name": "Code tokenization",
                "examples": ["def foo():", "function foo() {", "public void foo()"],
                "explanation": "Code tokens vary by language/style"
            },
            {
                "name": "Special characters",
                "examples": ["$100", "100%", "@user", "#hashtag"],
                "explanation": "Special chars often become separate tokens"
            },
        ]

        for gotcha in gotchas:
            print(f"\n{gotcha['name']}")
            print("-" * 40)
            print(f"  {gotcha['explanation']}")
            print()

            for example in gotcha['examples']:
                tokens = enc.encode(example)
                decoded = [enc.decode([t]) for t in tokens]
                print(f"    '{example}' → {len(tokens)} tokens: {decoded}")

    except ImportError:
        print("Install tiktoken: pip install tiktoken")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 0.2: TOKENIZATION AND EMBEDDINGS")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: BPE Tokenization")
    print("=" * 70)
    explain_bpe()

    print("\n" + "=" * 70)
    print("PART 2: WordPiece Tokenization")
    print("=" * 70)
    explain_wordpiece()

    print("\n" + "=" * 70)
    print("PART 3: Hands-On with tiktoken")
    print("=" * 70)
    tokenize_with_tiktoken()

    print("\n" + "=" * 70)
    print("PART 4: HuggingFace Tokenizers")
    print("=" * 70)
    tokenize_with_transformers()

    print("\n" + "=" * 70)
    print("PART 5: Cost Estimation")
    print("=" * 70)
    estimate_costs()

    print("\n" + "=" * 70)
    print("PART 6: Context Window Planning")
    print("=" * 70)
    context_window_planning()

    print("\n" + "=" * 70)
    print("PART 7: Embeddings")
    print("=" * 70)
    embedding_example()

    print("\n" + "=" * 70)
    print("PART 8: Tokenization Gotchas")
    print("=" * 70)
    tokenization_gotchas()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. Tokenization converts text to numbers that models understand
    2. BPE (GPT) and WordPiece (BERT) are the main algorithms
    3. Token count determines API costs - always estimate before scaling
    4. Context windows limit total input + output - plan accordingly
    5. Non-English text and code often use more tokens
    6. Embeddings capture semantic meaning for similarity search
    7. Choose embedding models based on quality vs speed tradeoffs

    NEXT: Module 0.3 - Fine-tuning Basics (LoRA, QLoRA, PEFT)
    """)
