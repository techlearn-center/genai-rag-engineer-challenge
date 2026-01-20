"""
Module 0.3: Fine-tuning Basics - LoRA, QLoRA, and PEFT
======================================================

This module covers when and how to fine-tune LLMs, including modern
parameter-efficient methods that make fine-tuning accessible.

Learning Objectives:
- Understand when to fine-tune vs use RAG vs prompt engineering
- Learn LoRA, QLoRA, and PEFT techniques
- Understand the trade-offs of different approaches
- Know how to prepare data for fine-tuning

Prerequisites:
- Understanding of transformers (Module 0.1)
- pip install transformers peft bitsandbytes datasets
"""

from typing import List, Dict, Optional
import json

# =============================================================================
# PART 1: WHEN TO FINE-TUNE
# =============================================================================

"""
FINE-TUNING VS RAG VS PROMPT ENGINEERING
========================================

Three ways to customize LLM behavior:

┌─────────────────────────────────────────────────────────────────────────────┐
│                    CUSTOMIZATION APPROACHES                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  PROMPT ENGINEERING                                                          │
│  ─────────────────                                                          │
│  • Change instructions/examples in the prompt                               │
│  • No training required                                                     │
│  • Limited by context window                                                │
│  • Best for: Quick iteration, simple customization                          │
│                                                                              │
│  RAG (Retrieval-Augmented Generation)                                       │
│  ─────────────────────────────────────                                      │
│  • Retrieve relevant info at inference time                                 │
│  • No training required                                                     │
│  • Knowledge can be updated instantly                                       │
│  • Best for: Dynamic knowledge, citations needed, factual Q&A              │
│                                                                              │
│  FINE-TUNING                                                                 │
│  ───────────                                                                │
│  • Train model weights on your data                                         │
│  • Requires training infrastructure                                         │
│  • Knowledge is "baked in"                                                  │
│  • Best for: Style/format, domain terminology, specialized tasks           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""

def decision_framework():
    """
    Framework for choosing between fine-tuning, RAG, and prompting.
    """

    print("DECISION FRAMEWORK: Fine-tuning vs RAG vs Prompting")
    print("=" * 60)

    decisions = [
        {
            "question": "Does knowledge change frequently?",
            "yes": "→ Use RAG (easy to update)",
            "no": "→ Consider fine-tuning or prompting"
        },
        {
            "question": "Do you need citations/sources?",
            "yes": "→ Use RAG (natural citation)",
            "no": "→ Any approach works"
        },
        {
            "question": "Is it about writing STYLE/FORMAT?",
            "yes": "→ Fine-tuning is best",
            "no": "→ RAG or prompting may suffice"
        },
        {
            "question": "Do you have labeled training data?",
            "yes": "→ Fine-tuning is viable",
            "no": "→ Use RAG or few-shot prompting"
        },
        {
            "question": "Is latency critical (<100ms)?",
            "yes": "→ Fine-tuning (no retrieval step)",
            "no": "→ RAG is fine"
        },
        {
            "question": "Budget for GPU/training?",
            "yes": "→ Fine-tuning is an option",
            "no": "→ Use RAG or prompting"
        },
    ]

    for i, decision in enumerate(decisions, 1):
        print(f"\n{i}. {decision['question']}")
        print(f"   YES {decision['yes']}")
        print(f"   NO  {decision['no']}")

    print("\n" + "=" * 60)
    print("COMMON COMBINATIONS:")
    print("  • RAG + Fine-tuned model: Best quality, most complex")
    print("  • RAG + Base model: Good for most use cases")
    print("  • Fine-tuning only: Good for style/format tasks")
    print("  • Prompting only: Quick prototyping")


def use_case_recommendations():
    """
    Specific recommendations for common use cases.
    """

    print("\nUSE CASE RECOMMENDATIONS")
    print("=" * 60)

    use_cases = [
        {
            "task": "Customer support chatbot",
            "recommendation": "RAG",
            "reason": "FAQ/docs change, need to cite sources, factual answers"
        },
        {
            "task": "Legal document drafting",
            "recommendation": "Fine-tuning + RAG",
            "reason": "Specific writing style + need to reference precedents"
        },
        {
            "task": "Code completion",
            "recommendation": "Fine-tuning",
            "reason": "Style consistency, domain-specific patterns"
        },
        {
            "task": "Medical Q&A",
            "recommendation": "RAG",
            "reason": "Need citations, knowledge updates, liability concerns"
        },
        {
            "task": "Email tone adjustment",
            "recommendation": "Prompting or Fine-tuning",
            "reason": "Style task, limited context needed"
        },
        {
            "task": "Internal knowledge search",
            "recommendation": "RAG",
            "reason": "Documents change, need sources, broad knowledge"
        },
        {
            "task": "Translation (specialized domain)",
            "recommendation": "Fine-tuning",
            "reason": "Domain terminology, consistent style"
        },
        {
            "task": "Sentiment analysis",
            "recommendation": "Fine-tuning",
            "reason": "Classification task, benefits from task-specific training"
        },
    ]

    for uc in use_cases:
        print(f"\n{uc['task']}")
        print(f"  Recommended: {uc['recommendation']}")
        print(f"  Reason: {uc['reason']}")


# =============================================================================
# PART 2: FULL FINE-TUNING VS PARAMETER-EFFICIENT METHODS
# =============================================================================

"""
FULL FINE-TUNING VS PEFT
========================

FULL FINE-TUNING
- Updates ALL model parameters
- Requires massive GPU memory (70B model ≈ 280GB GPU RAM for training)
- Creates a complete copy of the model
- Best quality but very expensive

PARAMETER-EFFICIENT FINE-TUNING (PEFT)
- Updates only a SMALL subset of parameters
- Much lower memory requirements
- Techniques: LoRA, QLoRA, Prefix Tuning, Adapters

┌─────────────────────────────────────────────────────────────────────────────┐
│                    MEMORY REQUIREMENTS COMPARISON                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Model Size      │ Full Fine-tune │ LoRA        │ QLoRA (4-bit)            │
│  ───────────────────────────────────────────────────────────────────────    │
│  7B parameters   │ ~56 GB         │ ~16 GB      │ ~6 GB                    │
│  13B parameters  │ ~104 GB        │ ~32 GB      │ ~12 GB                   │
│  70B parameters  │ ~560 GB        │ ~160 GB     │ ~48 GB                   │
│                                                                              │
│  Note: These are approximate values for training, not inference             │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""


# =============================================================================
# PART 3: LoRA (Low-Rank Adaptation)
# =============================================================================

"""
LoRA: LOW-RANK ADAPTATION
=========================

LoRA is the most popular PEFT method. Instead of updating all weights,
it adds small trainable "adapter" matrices to specific layers.

Key Insight: Weight updates during fine-tuning have low "intrinsic rank"
Meaning: You don't need to update all parameters to change behavior

How it works:
1. Freeze original model weights (W)
2. Add two small matrices A and B
3. New weight = W + BA (where B and A are much smaller than W)
4. Only train A and B

┌─────────────────────────────────────────────────────────────────────────────┐
│                              LoRA ARCHITECTURE                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   Original:    Input → [W] → Output                                         │
│                           (d × d matrix, millions of params)                 │
│                                                                              │
│   With LoRA:   Input → [W (frozen)] → Output                                │
│                    └→ [A] → [B] ────┘                                       │
│                       (d × r)  (r × d)                                       │
│                       r << d (e.g., r=8, d=4096)                            │
│                                                                              │
│   Example:                                                                   │
│   - Original W: 4096 × 4096 = 16.7M parameters                             │
│   - LoRA A: 4096 × 8 = 32K parameters                                      │
│   - LoRA B: 8 × 4096 = 32K parameters                                      │
│   - Total LoRA: 64K vs 16.7M = 0.4% of original!                           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘

LoRA Hyperparameters:
- r (rank): Size of adapter matrices (typically 8-64)
- alpha: Scaling factor (typically 16-32)
- target_modules: Which layers to apply LoRA to
"""

def lora_example():
    """
    Example of setting up LoRA with PEFT library.
    """

    print("\nLoRA CONFIGURATION EXAMPLE")
    print("=" * 60)

    lora_config = """
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model
model_name = "meta-llama/Llama-2-7b-hf"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Configure LoRA
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,  # For text generation
    r=8,                            # Rank of adaptation
    lora_alpha=32,                  # Scaling factor
    lora_dropout=0.1,               # Dropout for regularization
    target_modules=[                # Which layers to adapt
        "q_proj",                   # Query projection
        "v_proj",                   # Value projection
        "k_proj",                   # Key projection
        "o_proj",                   # Output projection
        # Can also add: "gate_proj", "up_proj", "down_proj"
    ],
    bias="none",                    # Don't train biases
)

# Apply LoRA to model
peft_model = get_peft_model(model, lora_config)

# Check trainable parameters
peft_model.print_trainable_parameters()
# Output: trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.062%
"""

    print(lora_config)

    print("\nLoRA BENEFITS:")
    print("  1. ~99% fewer trainable parameters")
    print("  2. Much faster training")
    print("  3. Small adapter files (~10-100 MB)")
    print("  4. Can swap adapters at inference time")
    print("  5. Original model preserved (no catastrophic forgetting)")


# =============================================================================
# PART 4: QLoRA (Quantized LoRA)
# =============================================================================

"""
QLoRA: QUANTIZED LoRA
=====================

QLoRA combines LoRA with quantization to further reduce memory:

1. Load base model in 4-bit precision (NF4 quantization)
2. Apply LoRA adapters
3. Train adapters in full precision, model stays quantized

This allows fine-tuning 65B models on a single 48GB GPU!

┌─────────────────────────────────────────────────────────────────────────────┐
│                         QLoRA vs LoRA vs Full                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Approach        │ Memory for 7B │ Training Speed │ Quality                 │
│  ────────────────────────────────────────────────────────────────────────   │
│  Full Fine-tune  │ ~56 GB        │ Baseline       │ Best                    │
│  LoRA (16-bit)   │ ~16 GB        │ ~2x faster     │ Very Good               │
│  QLoRA (4-bit)   │ ~6 GB         │ ~3x faster     │ Good (98%+ of full)     │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
"""

def qlora_example():
    """
    Example of setting up QLoRA.
    """

    print("\nQLoRA CONFIGURATION EXAMPLE")
    print("=" * 60)

    qlora_config = """
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch

# Quantization config for 4-bit loading
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                        # Load in 4-bit
    bnb_4bit_quant_type="nf4",               # NormalFloat4 quantization
    bnb_4bit_compute_dtype=torch.bfloat16,   # Compute in bfloat16
    bnb_4bit_use_double_quant=True,          # Double quantization
)

# Load model in 4-bit
model_name = "meta-llama/Llama-2-7b-hf"
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
)

# Prepare for k-bit training
model = prepare_model_for_kbit_training(model)

# LoRA config (same as before)
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

# Apply LoRA
model = get_peft_model(model, lora_config)

# Now train with ~6GB GPU memory instead of ~56GB!
"""

    print(qlora_config)

    print("\nQLoRA MEMORY SAVINGS:")
    print("  - 7B model: 56GB → 6GB (9x reduction)")
    print("  - 13B model: 104GB → 12GB (8.5x reduction)")
    print("  - 70B model: 560GB → 48GB (11x reduction)")
    print("\n  This makes fine-tuning accessible on consumer GPUs!")


# =============================================================================
# PART 5: PREPARING DATA FOR FINE-TUNING
# =============================================================================

def data_preparation():
    """
    How to prepare data for fine-tuning.
    """

    print("\nDATA PREPARATION FOR FINE-TUNING")
    print("=" * 60)

    print("""
DATA FORMAT
-----------

Fine-tuning data typically uses one of these formats:

1. INSTRUCTION FORMAT (most common for chat/instruction models)

{
    "instruction": "Summarize the following text",
    "input": "The quick brown fox jumps over the lazy dog...",
    "output": "A fox jumped over a dog."
}

2. CONVERSATIONAL FORMAT (for chat models)

{
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
        {"role": "assistant", "content": "The capital of France is Paris."}
    ]
}

3. COMPLETION FORMAT (for base models)

{
    "text": "Question: What is 2+2?\\nAnswer: 4"
}
""")

    # Example dataset creation
    print("\nEXAMPLE: Creating a fine-tuning dataset")
    print("-" * 40)

    examples = [
        {
            "instruction": "Convert this informal text to formal business English",
            "input": "hey, just wanted to check if u got my email about the meeting?",
            "output": "Dear colleague, I am writing to inquire whether you have received my previous correspondence regarding the upcoming meeting."
        },
        {
            "instruction": "Convert this informal text to formal business English",
            "input": "thx for the help yesterday, really appreciate it!",
            "output": "Thank you for your assistance yesterday. Your support is greatly appreciated."
        },
        {
            "instruction": "Convert this informal text to formal business English",
            "input": "cant make it to the meeting tmrw, something came up",
            "output": "I regret to inform you that I will be unable to attend tomorrow's meeting due to an unforeseen commitment."
        },
    ]

    print("Sample fine-tuning examples (informal → formal):\n")
    for i, ex in enumerate(examples, 1):
        print(f"Example {i}:")
        print(f"  Input:  {ex['input']}")
        print(f"  Output: {ex['output'][:60]}...")
        print()

    print("""
DATA QUALITY TIPS
-----------------

1. QUANTITY
   - Minimum: 100-500 examples for basic tasks
   - Better: 1,000-10,000 examples
   - Diminishing returns after ~50,000

2. QUALITY
   - Diverse examples covering edge cases
   - Consistent format and style
   - Human-verified outputs

3. BALANCE
   - Equal representation of categories
   - Include negative examples where appropriate

4. FORMAT CONSISTENCY
   - Same instruction format throughout
   - Consistent output structure
""")


# =============================================================================
# PART 6: TRAINING LOOP
# =============================================================================

def training_example():
    """
    Complete fine-tuning training loop.
    """

    print("\nCOMPLETE FINE-TUNING EXAMPLE")
    print("=" * 60)

    training_code = """
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import torch

# 1. Load model and tokenizer
model_name = "meta-llama/Llama-2-7b-hf"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="auto",
)

# 2. Apply LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_config)

# 3. Load and preprocess data
def format_instruction(example):
    text = f\"\"\"### Instruction:
{example['instruction']}

### Input:
{example['input']}

### Response:
{example['output']}\"\"\"
    return {"text": text}

dataset = load_dataset("json", data_files="training_data.json")
dataset = dataset.map(format_instruction)

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length",
    )

tokenized_dataset = dataset.map(tokenize, batched=True)

# 4. Training arguments
training_args = TrainingArguments(
    output_dir="./fine-tuned-model",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_steps=100,
    logging_steps=10,
    save_steps=500,
    fp16=True,  # Use mixed precision
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
)

# 5. Create trainer and train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

trainer.train()

# 6. Save the adapter
model.save_pretrained("./fine-tuned-model")
tokenizer.save_pretrained("./fine-tuned-model")

# The adapter is only ~10-50MB!
"""

    print(training_code)


# =============================================================================
# PART 7: INFERENCE WITH FINE-TUNED MODEL
# =============================================================================

def inference_example():
    """
    How to use a fine-tuned LoRA model for inference.
    """

    print("\nINFERENCE WITH FINE-TUNED MODEL")
    print("=" * 60)

    inference_code = """
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

# Load base model
base_model_name = "meta-llama/Llama-2-7b-hf"
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype=torch.float16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

# Load LoRA adapter on top
adapter_path = "./fine-tuned-model"
model = PeftModel.from_pretrained(base_model, adapter_path)

# For production: merge weights for faster inference
# model = model.merge_and_unload()

# Generate
prompt = \"\"\"### Instruction:
Convert this informal text to formal business English

### Input:
hey can we push the deadline back a few days?

### Response:
\"\"\"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    temperature=0.7,
    do_sample=True,
)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)

# Output: "I would like to respectfully request an extension of the deadline
#          by a few days, if possible."
"""

    print(inference_code)

    print("\nSWAPPING ADAPTERS AT RUNTIME:")
    print("-" * 40)

    adapter_swap = """
# You can have multiple adapters and swap them!
from peft import PeftModel

# Load base model once
base_model = AutoModelForCausalLM.from_pretrained(...)

# Load different adapters for different tasks
formal_adapter = PeftModel.from_pretrained(base_model, "./formal-adapter")
technical_adapter = PeftModel.from_pretrained(base_model, "./technical-adapter")
creative_adapter = PeftModel.from_pretrained(base_model, "./creative-adapter")

# Switch based on task
if task == "formal":
    model = formal_adapter
elif task == "technical":
    model = technical_adapter
else:
    model = creative_adapter

# Very efficient - base model loaded once, adapters are tiny!
"""
    print(adapter_swap)


# =============================================================================
# PART 8: FINE-TUNING SERVICES
# =============================================================================

def fine_tuning_services():
    """
    Overview of managed fine-tuning services.
    """

    print("\nMANAGED FINE-TUNING SERVICES")
    print("=" * 60)

    services = [
        {
            "name": "OpenAI Fine-tuning",
            "models": ["gpt-3.5-turbo", "gpt-4o-mini"],
            "pros": "Easy API, no GPU needed, hosted",
            "cons": "Limited customization, data sent to OpenAI",
            "cost": "Training: $8/1M tokens, Inference: 2x base price"
        },
        {
            "name": "AWS Bedrock Custom Models",
            "models": ["Titan", "Llama 2", "Cohere"],
            "pros": "AWS integration, data stays in your account",
            "cons": "More complex setup",
            "cost": "Varies by model"
        },
        {
            "name": "Google Vertex AI",
            "models": ["PaLM 2", "Gemini"],
            "pros": "GCP integration, good tooling",
            "cons": "GCP lock-in",
            "cost": "Per training hour + hosting"
        },
        {
            "name": "Azure OpenAI",
            "models": ["GPT-3.5-turbo", "GPT-4"],
            "pros": "Enterprise features, data stays in Azure",
            "cons": "Azure required",
            "cost": "Similar to OpenAI"
        },
        {
            "name": "Hugging Face AutoTrain",
            "models": ["Any HF model"],
            "pros": "Easy UI, many models, reasonable cost",
            "cons": "Less control than custom training",
            "cost": "$0.30-1.00/hour GPU"
        },
        {
            "name": "Self-hosted (RunPod, Lambda)",
            "models": ["Any open model"],
            "pros": "Full control, any model, cheapest at scale",
            "cons": "Requires ML expertise",
            "cost": "$0.50-2.00/hour GPU"
        },
    ]

    for service in services:
        print(f"\n{service['name']}")
        print("-" * 40)
        print(f"  Models: {', '.join(service['models'])}")
        print(f"  Pros: {service['pros']}")
        print(f"  Cons: {service['cons']}")
        print(f"  Cost: {service['cost']}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("MODULE 0.3: FINE-TUNING BASICS - LoRA, QLoRA, PEFT")
    print("=" * 70)

    print("\n" + "=" * 70)
    print("PART 1: Decision Framework")
    print("=" * 70)
    decision_framework()

    print("\n" + "=" * 70)
    print("PART 2: Use Case Recommendations")
    print("=" * 70)
    use_case_recommendations()

    print("\n" + "=" * 70)
    print("PART 3: LoRA Example")
    print("=" * 70)
    lora_example()

    print("\n" + "=" * 70)
    print("PART 4: QLoRA Example")
    print("=" * 70)
    qlora_example()

    print("\n" + "=" * 70)
    print("PART 5: Data Preparation")
    print("=" * 70)
    data_preparation()

    print("\n" + "=" * 70)
    print("PART 6: Training Example")
    print("=" * 70)
    training_example()

    print("\n" + "=" * 70)
    print("PART 7: Inference Example")
    print("=" * 70)
    inference_example()

    print("\n" + "=" * 70)
    print("PART 8: Fine-tuning Services")
    print("=" * 70)
    fine_tuning_services()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("""
    1. Choose approach based on use case:
       - RAG for dynamic knowledge, citations
       - Fine-tuning for style, format, terminology
       - Prompting for quick iteration

    2. LoRA reduces trainable parameters by 99%+
       - Only trains small adapter matrices
       - Can swap adapters at runtime
       - Preserves original model

    3. QLoRA adds 4-bit quantization
       - Fine-tune 7B models on 6GB GPUs
       - Fine-tune 70B models on 48GB GPUs
       - ~98% quality of full fine-tuning

    4. Data quality > quantity
       - 1,000 good examples beats 10,000 poor ones
       - Consistent format is crucial
       - Include diverse examples

    5. Consider managed services for simplicity
       - OpenAI, AWS, Google, Azure all offer fine-tuning
       - Self-hosted gives most control but requires expertise

    NEXT: Module 0.4 - Model Selection Guide
    """)
