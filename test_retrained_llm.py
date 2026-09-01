import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "qwen-janakiraman-retrained"
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================
# FIND CHECKPOINT OR FINAL ADAPTER
# ============================================================

checkpoints = [
    p for p in MODEL_DIR.glob("checkpoint-*")
    if p.is_dir()
]

if checkpoints:

    def checkpoint_number(path):
        try:
            return int(path.name.split("-")[-1])
        except ValueError:
            return -1

    ADAPTER_PATH = max(
        checkpoints,
        key=checkpoint_number
    )

else:
    ADAPTER_PATH = MODEL_DIR


# ============================================================
# START
# ============================================================

print("=" * 70)
print("JANAKIRAMAN RETRAINED LLM TEST")
print("=" * 70)

print("Adapter:", ADAPTER_PATH)

print("\nPyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available.")

print("GPU:", torch.cuda.get_device_name(0))


# ============================================================
# VERIFY ADAPTER
# ============================================================

if not (ADAPTER_PATH / "adapter_config.json").exists():
    raise FileNotFoundError(
        f"adapter_config.json not found in {ADAPTER_PATH}"
    )

if not (ADAPTER_PATH / "adapter_model.safetensors").exists():
    raise FileNotFoundError(
        f"adapter_model.safetensors not found in {ADAPTER_PATH}"
    )

print("\nAdapter verified.")


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_PATH
)

print("Tokenizer loaded.")


# ============================================================
# BASE MODEL
# ============================================================

print("\nLoading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.float16,
)

print("Base model loaded.")


# ============================================================
# LOAD LORA
# ============================================================

print("\nLoading Janakiraman adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model = model.to("cuda")
model.eval()

print("Adapter loaded.")
print("Device:", next(model.parameters()).device)


# ============================================================
# QUESTIONS
# ============================================================

questions = [
    "Who is Janakiraman?",
    "What did Janakiraman study?",
    "What are Janakiraman's technical skills?",
    "What are Janakiraman's AI interests?",
    "What is Janakiraman's major project?",
    "What is Janakiraman currently building?",
    "What is Janakiraman's career goal?",
]


# ============================================================
# TEST
# ============================================================

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:")
    print(question)

    messages = [
        {
            "role": "user",
            "content": question
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        text,
        return_tensors="pt"
    )

    inputs = {
        key: value.to("cuda")
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    input_length = inputs["input_ids"].shape[1]

    response = tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True
    )

    print("\nANSWER:")
    print(response)


print("\n" + "=" * 70)
print("RETRAINED MODEL TEST COMPLETED")
print("=" * 70)