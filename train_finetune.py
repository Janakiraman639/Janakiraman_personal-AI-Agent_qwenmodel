import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_PATH = PROJECT_ROOT / "data" / "personal_dataset.jsonl"

OUTPUT_DIR = PROJECT_ROOT / "models" / "qwen-janakiraman-retrained"

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================
# CHECK GPU
# ============================================================

print("=" * 70)
print("JANAKIRAMAN PERSONAL AI AGENT - RETRAINING")
print("=" * 70)

print("\nPyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# LOAD DATASET
# ============================================================

print("\nLoading dataset...")

rows = []

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

print("Dataset examples:", len(rows))


# ============================================================
# CONVERT CHAT DATA
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def format_example(example):

    messages = example["messages"]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    return {
        "text": text
    }


dataset = Dataset.from_list(rows)
dataset = dataset.map(format_example)

print("\nDataset prepared successfully.")


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_function(example):

    return tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
    )


tokenized_dataset = dataset.map(
    tokenize_function,
    batched=False,
    remove_columns=dataset.column_names,
)

print("Tokenization completed.")


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
)

model.config.use_cache = False


# ============================================================
# LORA CONFIGURATION
# ============================================================

print("\nApplying LoRA...")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
)

model = get_peft_model(
    model,
    lora_config,
)

model.print_trainable_parameters()


# ============================================================
# TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=10,

    per_device_train_batch_size=1,

    gradient_accumulation_steps=4,

    learning_rate=2e-4,

    logging_steps=1,

    save_strategy="epoch",

    save_total_limit=3,

    fp16=True,

    report_to="none",

    remove_unused_columns=False,
)


# ============================================================
# DATA COLLATOR
# ============================================================

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)


# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator,
)


# ============================================================
# TRAIN
# ============================================================

print("\nStarting training...")

trainer.train()


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\nSaving retrained adapter...")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "=" * 70)
print("RETRAINING COMPLETED")
print("=" * 70)

print("Model saved to:")
print(OUTPUT_DIR)