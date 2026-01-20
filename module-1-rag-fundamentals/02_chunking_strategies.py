"""
Module 1.2: Chunking Strategies
===============================

Learn different ways to split documents for RAG and when to use each.

Learning Objectives:
- Understand why chunking matters
- Compare different chunking strategies
- Learn to choose the right strategy for your use case

Run: python 02_chunking_strategies.py
"""

from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
    MarkdownTextSplitter,
    PythonCodeTextSplitter,
)

# =============================================================================
# Sample Documents for Testing
# =============================================================================

LONG_DOCUMENT = """
# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed.

## Supervised Learning

Supervised learning is the most common type of machine learning. In supervised learning, you train the model using labeled data. The model learns to map inputs to outputs based on example input-output pairs.

### Classification
Classification is used when the output is a category. Examples include:
- Email spam detection (spam vs not spam)
- Image recognition (cat vs dog)
- Sentiment analysis (positive vs negative)

### Regression
Regression is used when the output is a continuous value. Examples include:
- House price prediction
- Stock price forecasting
- Temperature prediction

## Unsupervised Learning

Unsupervised learning finds patterns in unlabeled data. The model tries to find hidden structure without any guidance.

### Clustering
Clustering groups similar data points together. Common algorithms include:
- K-Means clustering
- Hierarchical clustering
- DBSCAN

### Dimensionality Reduction
Reduces the number of features while preserving important information:
- PCA (Principal Component Analysis)
- t-SNE
- UMAP

## Deep Learning

Deep learning uses neural networks with multiple layers. These networks can learn complex patterns and representations.

### Neural Network Architecture
A neural network consists of:
1. Input layer - receives the data
2. Hidden layers - processes the data
3. Output layer - produces the result

Each layer contains neurons that apply weights, biases, and activation functions.

## Conclusion

Machine learning is a powerful tool for building intelligent systems. The choice of algorithm depends on your data and problem type.
"""

CODE_DOCUMENT = '''
"""
Example: Building a Simple Neural Network
"""

import torch
import torch.nn as nn
import torch.optim as optim

class SimpleNN(nn.Module):
    """A simple feedforward neural network."""

    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNN, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        return x


def train_model(model, data_loader, epochs=10):
    """Train the neural network."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):
        for batch_x, batch_y in data_loader:
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")


def evaluate_model(model, test_loader):
    """Evaluate model accuracy."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            outputs = model(batch_x)
            _, predicted = torch.max(outputs.data, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy:.2f}%")
    return accuracy
'''


# =============================================================================
# Chunking Strategies
# =============================================================================

def demo_character_splitter():
    """
    Strategy 1: Character Text Splitter
    - Splits by number of characters
    - Simplest approach
    - Problem: Can split mid-word or mid-sentence
    """
    print("\n" + "="*60)
    print("1. CHARACTER TEXT SPLITTER")
    print("="*60)

    splitter = CharacterTextSplitter(
        separator="\n",      # Try to split at newlines first
        chunk_size=200,
        chunk_overlap=20,
    )

    chunks = splitter.split_text(LONG_DOCUMENT)

    print(f"\nChunk count: {len(chunks)}")
    print(f"Chunk sizes: {[len(c) for c in chunks[:5]]}...")
    print("\nSample chunks:")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk[:200] + "..." if len(chunk) > 200 else chunk)

    return chunks


def demo_recursive_splitter():
    """
    Strategy 2: Recursive Character Splitter (RECOMMENDED)
    - Tries multiple separators in order
    - Maintains semantic boundaries better
    - Default choice for most use cases
    """
    print("\n" + "="*60)
    print("2. RECURSIVE CHARACTER SPLITTER (Recommended)")
    print("="*60)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=[
            "\n\n",   # First try paragraph breaks
            "\n",     # Then line breaks
            ". ",     # Then sentences
            ", ",     # Then clauses
            " ",      # Then words
            ""        # Finally characters
        ]
    )

    chunks = splitter.split_text(LONG_DOCUMENT)

    print(f"\nChunk count: {len(chunks)}")
    print(f"Chunk sizes: {[len(c) for c in chunks[:5]]}...")
    print("\nSample chunks:")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk)

    return chunks


def demo_token_splitter():
    """
    Strategy 3: Token Text Splitter
    - Splits by tokens (what LLMs actually see)
    - Important for staying within context limits
    - More accurate than character counting
    """
    print("\n" + "="*60)
    print("3. TOKEN TEXT SPLITTER")
    print("="*60)

    try:
        import tiktoken
        splitter = TokenTextSplitter(
            chunk_size=100,       # 100 tokens per chunk
            chunk_overlap=20,     # 20 token overlap
        )

        chunks = splitter.split_text(LONG_DOCUMENT)

        print(f"\nChunk count: {len(chunks)}")
        print("\nSample chunks:")
        for i, chunk in enumerate(chunks[:3], 1):
            print(f"\n--- Chunk {i} ---")
            print(chunk[:300] + "..." if len(chunk) > 300 else chunk)

        return chunks
    except ImportError:
        print("Note: Install tiktoken for token-based splitting")
        print("pip install tiktoken")
        return []


def demo_markdown_splitter():
    """
    Strategy 4: Markdown Splitter
    - Respects markdown structure
    - Great for documentation
    - Preserves headers and sections
    """
    print("\n" + "="*60)
    print("4. MARKDOWN SPLITTER")
    print("="*60)

    splitter = MarkdownTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )

    chunks = splitter.split_text(LONG_DOCUMENT)

    print(f"\nChunk count: {len(chunks)}")
    print("\nSample chunks:")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk)

    return chunks


def demo_code_splitter():
    """
    Strategy 5: Code Splitter
    - Respects code structure
    - Keeps functions/classes together
    - Language-aware splitting
    """
    print("\n" + "="*60)
    print("5. PYTHON CODE SPLITTER")
    print("="*60)

    splitter = PythonCodeTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )

    chunks = splitter.split_text(CODE_DOCUMENT)

    print(f"\nChunk count: {len(chunks)}")
    print("\nSample chunks:")
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ({len(chunk)} chars) ---")
        print(chunk)

    return chunks


# =============================================================================
# Chunking Comparison
# =============================================================================

def compare_chunking_strategies():
    """
    Compare all strategies side by side.
    """
    print("\n" + "="*60)
    print("CHUNKING STRATEGY COMPARISON")
    print("="*60)

    strategies = [
        ("Character", CharacterTextSplitter(chunk_size=300, chunk_overlap=50)),
        ("Recursive", RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)),
        ("Markdown", MarkdownTextSplitter(chunk_size=300, chunk_overlap=50)),
    ]

    print("\n{:<15} {:<12} {:<15} {:<15}".format(
        "Strategy", "Chunks", "Avg Size", "Size Range"
    ))
    print("-" * 60)

    for name, splitter in strategies:
        chunks = splitter.split_text(LONG_DOCUMENT)
        sizes = [len(c) for c in chunks]

        print("{:<15} {:<12} {:<15} {:<15}".format(
            name,
            len(chunks),
            f"{sum(sizes)/len(sizes):.0f} chars",
            f"{min(sizes)}-{max(sizes)}"
        ))


# =============================================================================
# Best Practices
# =============================================================================

def print_best_practices():
    """
    Print chunking best practices.
    """
    best_practices = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    CHUNKING BEST PRACTICES                       ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  CHUNK SIZE GUIDELINES:                                          ║
    ║  ├─ Small (100-200 chars): Precise retrieval, Q&A               ║
    ║  ├─ Medium (300-500 chars): General purpose (RECOMMENDED)        ║
    ║  └─ Large (500-1000 chars): Summarization, context-heavy         ║
    ║                                                                  ║
    ║  OVERLAP GUIDELINES:                                             ║
    ║  ├─ 10-20%: Enough to maintain context                          ║
    ║  └─ More overlap = more redundancy but better context            ║
    ║                                                                  ║
    ║  STRATEGY SELECTION:                                             ║
    ║  ├─ General text → RecursiveCharacterTextSplitter               ║
    ║  ├─ Markdown/docs → MarkdownTextSplitter                        ║
    ║  ├─ Code → Language-specific splitter                           ║
    ║  ├─ Token limits → TokenTextSplitter                            ║
    ║  └─ Custom structure → Build your own splitter                   ║
    ║                                                                  ║
    ║  COMMON MISTAKES:                                                ║
    ║  ✗ Chunks too small → Lost context, poor answers                ║
    ║  ✗ Chunks too large → Irrelevant content retrieved              ║
    ║  ✗ No overlap → Information at boundaries lost                   ║
    ║  ✗ Wrong splitter → Breaks semantic units                       ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(best_practices)


# =============================================================================
# Exercise
# =============================================================================

def exercise():
    """
    Hands-on exercise for students.
    """
    print("\n" + "="*60)
    print("EXERCISE: Find the Best Chunking Strategy")
    print("="*60)

    exercise_text = """
    YOUR TASK:
    ----------
    1. Create a document about a topic you care about (500+ words)
    2. Try different chunking strategies
    3. For each strategy, ask: "Can I find the answer to specific questions?"

    EXPERIMENT:
    -----------
    Try these chunk sizes with RecursiveCharacterTextSplitter:
    - chunk_size=100, chunk_overlap=20
    - chunk_size=300, chunk_overlap=50
    - chunk_size=500, chunk_overlap=100

    QUESTIONS TO CONSIDER:
    ----------------------
    1. Which chunk size retrieves the most relevant context?
    2. Are any chunks cutting off important information?
    3. Is there too much irrelevant content in chunks?

    CODE TEMPLATE:
    --------------
    ```python
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,     # EXPERIMENT: Try 100, 300, 500
        chunk_overlap=50,   # EXPERIMENT: Try 10%, 20%
    )

    your_document = '''
    Your content here...
    '''

    chunks = splitter.split_text(your_document)

    # Analyze the chunks
    for i, chunk in enumerate(chunks):
        print(f"Chunk {i+1} ({len(chunk)} chars):")
        print(chunk)
        print("---")
    ```
    """
    print(exercise_text)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("MODULE 1.2: CHUNKING STRATEGIES")
    print("="*60)

    # Demo each strategy
    demo_character_splitter()
    demo_recursive_splitter()
    demo_token_splitter()
    demo_markdown_splitter()
    demo_code_splitter()

    # Compare strategies
    compare_chunking_strategies()

    # Best practices
    print_best_practices()

    # Exercise
    exercise()

    print("\n" + "="*60)
    print("MODULE 1.2 COMPLETE!")
    print("="*60)
    print("\nKey Takeaway: Use RecursiveCharacterTextSplitter for most cases.")
    print("Adjust chunk_size based on your retrieval needs.")
    print("\nNext: Run 03_embedding_models.py to learn about embeddings.")
