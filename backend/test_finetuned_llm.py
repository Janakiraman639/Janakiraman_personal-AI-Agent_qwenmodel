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
from peft import (
    LoraConfig,
    get_peft_model,
)


# ============================================================
# PROJECT PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

DATASET_PATH = PROJECT_ROOT / "data" / "personal_dataset.jsonl"

MODEL_DIR = PROJECT_ROOT / "models" / "qwen-janakiraman"

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================
# SETTINGS
# ============================================================

OUTPUT_DIR = MODEL_DIR / "final"

MAX_LENGTH = 512


# ============================================================
# START
# ============================================================

print("=" * 70)
print("Personal AI Agent - Fine-Tuning")
print("=" * 70)

print("Project root:", PROJECT_ROOT)
print("Dataset:", DATASET_PATH)
print("Output:", OUTPUT_DIR)
print("Base model:", BASE_MODEL)


# ============================================================
# GPU CHECK
# ============================================================

print("\nPyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available. "
        "Make sure your CUDA-enabled PyTorch environment is active."
    )

print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# DATASET CHECK
# ============================================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )


# ============================================================
# LOAD JSONL
# ============================================================

print("\nLoading dataset...")

records = []

with open(
    DATASET_PATH,
    "r",
    encoding="utf-8",
) as file:

    for line_number, line in enumerate(file, start=1):

        line = line.strip()

        if not line:
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on line {line_number}: {error}"
            )

        if "messages" not in record:
            raise ValueError(
                f"Missing 'messages' on line {line_number}"
            )

        records.append(record)


if not records:
    raise ValueError("Dataset is empty.")


print("Training examples:", len(records))


# ============================================================
# CONVERT TO DATASET
# ============================================================

dataset = Dataset.from_list(records)


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Tokenizer loaded.")


# ============================================================
# FORMAT CHAT DATA
# ============================================================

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


dataset = dataset.map(
    format_example
)


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_example(example):

    result = tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

    result["labels"] = result["input_ids"].copy()

    return result


tokenized_dataset = dataset.map(
    tokenize_example,
    remove_columns=dataset.column_names,
)


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("\nLoading base model...")

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
)

model.config.use_cache = False

print("Base model loaded.")


# ============================================================
# LoRA CONFIGURATION
# ============================================================

print("\nConfiguring LoRA...")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],

    bias="none",

    task_type="CAUSAL_LM",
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

    save_total_limit=2,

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

print("\n" + "=" * 70)
print("STARTING FINE-TUNING")
print("=" * 70)

trainer.train()


# ============================================================
# SAVE
# ============================================================

print("\nSaving final adapter...")

trainer.save_model(
    str(OUTPUT_DIR)
)

tokenizer.save_pretrained(
    str(OUTPUT_DIR)
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)

print("Final model:", OUTPUT_DIR)