from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ============================================================
# PATHS
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

ADAPTER_PATH = (
    PROJECT_ROOT
    / "models"
    / "qwen-janakiraman"
    / "final"
)


# ============================================================
# DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

dtype = torch.float16 if device == "cuda" else torch.float32


print("=" * 70)
print("JANAKIRAMAN PERSONAL AI - MODEL TEST")
print("=" * 70)

print("Device:", device)
print("Base model:", BASE_MODEL)
print("Adapter:", ADAPTER_PATH)


# ============================================================
# CHECK ADAPTER
# ============================================================

if not ADAPTER_PATH.exists():
    raise FileNotFoundError(
        f"Adapter not found: {ADAPTER_PATH}"
    )


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# ============================================================
# BASE MODEL
# ============================================================

print("Loading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=dtype,
)

base_model = base_model.to(device)


# ============================================================
# LOAD LORA ADAPTER
# ============================================================

print("Loading Janakiraman LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    str(ADAPTER_PATH),
)

model = model.to(device)
model.eval()


print("\nModel loaded successfully.")


# ============================================================
# QUESTIONS
# ============================================================

questions = [
    "Who is Janakiraman?",
    "Tell me about Janakiraman.",
    "What degree does Janakiraman have?",
    "What are Janakiraman's technical skills?",
    "What projects has Janakiraman worked on?",
]


# ============================================================
# GENERATE
# ============================================================

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:")
    print(question)

    messages = [
        {
            "role": "system",
            "content": (
                "You are Janakiraman's personal AI assistant. "
                "Answer questions about Janakiraman using the "
                "information learned from his personal dataset. "
                "Do not invent personal information."
            ),
        },
        {
            "role": "user",
            "content": question,
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[
        0
    ][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    ).strip()

    print("\nANSWER:")
    print(response)


print("\n" + "=" * 70)
print("TEST COMPLETED")
print("=" * 70)