from pathlib import Path

from fastapi import APIRouter
from pydantic import BaseModel, Field

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ============================================================
# ROUTER
# ============================================================

router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


# ============================================================
# REQUEST MODEL
# ============================================================

class ChatRequest(BaseModel):

    message: str

    # --------------------------------------------------------
    # Available models:
    #
    # "finetuned" -> Qwen + Janakiraman LoRA
    # "original"  -> Original Qwen without LoRA
    # --------------------------------------------------------

    model: str = Field(
        default="finetuned"
    )


# ============================================================
# RESPONSE MODEL
# ============================================================

class ChatResponse(BaseModel):

    response: str


# ============================================================
# PROJECT PATHS
# ============================================================

# Project structure:
#
# Personal-AI-Agent/
#
# ├── backend/
# │   ├── main.py
# │   └── routes/
# │       └── chat.py
# │
# ├── models/
# │   └── qwen-janakiraman-retrained/
# │       └── checkpoint-170/
# │           ├── adapter_config.json
# │           └── adapter_model.safetensors
# │
# ├── data/
# │   └── personal_dataset.jsonl
# │
# ├── frontend/
# │
# └── jon/
#
# ============================================================

BACKEND_DIR = Path(__file__).resolve().parent.parent

PROJECT_ROOT = BACKEND_DIR.parent


# ============================================================
# ORIGINAL BASE MODEL
# ============================================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ============================================================
# JANAKIRAMAN FINE-TUNED ADAPTER
# ============================================================

ADAPTER_PATH = (
    PROJECT_ROOT
    / "models"
    / "qwen-janakiraman-retrained"
    / "checkpoint-170"
)


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():

    DEVICE = "cuda"

    DTYPE = torch.float16

else:

    DEVICE = "cpu"

    DTYPE = torch.float32


# ============================================================
# STARTUP INFORMATION
# ============================================================

print()
print("=" * 70)
print("JANAKIRAMAN PERSONAL AI")
print("=" * 70)

print("Project root :", PROJECT_ROOT)

print("Base model   :", BASE_MODEL)

print("LoRA adapter :", ADAPTER_PATH)

print("Device       :", DEVICE)

if DEVICE == "cuda":

    print(
        "GPU          :",
        torch.cuda.get_device_name(0)
    )

print("=" * 70)


# ============================================================
# VERIFY ADAPTER
# ============================================================

if not ADAPTER_PATH.exists():

    print()
    print("WARNING:")
    print("Fine-tuned adapter was not found.")
    print()
    print("Expected:")
    print(ADAPTER_PATH)
    print()
    print("Original Qwen model will still be available.")
    print()


# ============================================================
# LOAD TOKENIZER
# ============================================================

print()
print("Loading Qwen tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL,
    trust_remote_code=True
)


if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token


print("Tokenizer loaded successfully.")


# ============================================================
# LOAD ORIGINAL QWEN MODEL
# ============================================================

print()
print("Loading ORIGINAL Qwen2.5-0.5B-Instruct...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=DTYPE,
    trust_remote_code=True
)


base_model = base_model.to(DEVICE)

base_model.eval()


print("Original Qwen model loaded successfully.")


# ============================================================
# LOAD JANAKIRAMAN LORA
# ============================================================

finetuned_model = None


if ADAPTER_PATH.exists():

    adapter_config = ADAPTER_PATH / "adapter_config.json"

    if adapter_config.exists():

        print()
        print("Loading Janakiraman LoRA adapter...")

        finetuned_model = PeftModel.from_pretrained(
            base_model,
            str(ADAPTER_PATH)
        )

        finetuned_model = finetuned_model.to(DEVICE)

        finetuned_model.eval()

        print(
            "Janakiraman Fine-Tuned model loaded successfully."
        )

    else:

        print()
        print("WARNING:")
        print(
            "adapter_config.json was not found."
        )

        print(
            "Fine-tuned model will not be available."
        )

else:

    print(
        "Fine-tuned model is not available."
    )


# ============================================================
# MODEL STATUS
# ============================================================

print()
print("=" * 70)
print("AVAILABLE MODELS")
print("=" * 70)

print(
    "1. Original Qwen2.5-0.5B-Instruct"
)

if finetuned_model is not None:

    print(
        "2. Janakiraman Fine-Tuned Qwen + LoRA"
    )

else:

    print(
        "2. Janakiraman Fine-Tuned Qwen + LoRA -> NOT AVAILABLE"
    )

print("=" * 70)

print()
print("MODEL SYSTEM READY")
print()


# ============================================================
# ORIGINAL MODEL SYSTEM PROMPT
# ============================================================

ORIGINAL_SYSTEM_PROMPT = (

    "You are the original Qwen2.5-0.5B-Instruct "
    "language model. "

    "Answer the user's questions normally using "
    "your pretrained knowledge. "

    "You are a general-purpose AI assistant. "

    "Do not pretend to have special personal knowledge "
    "about Janakiraman unless the user provides it "
    "in the conversation."

)


# ============================================================
# FINE-TUNED MODEL SYSTEM PROMPT
# ============================================================

FINETUNED_SYSTEM_PROMPT = (

    "You are Janakiraman's Personal AI Agent. "

    "Answer questions about Janakiraman using "
    "the knowledge learned during fine-tuning. "

    "Focus on Janakiraman's education, skills, "
    "projects, interests, background, and other "
    "information learned during training. "

    "Be accurate, concise, natural, and direct. "

    "Do not invent information about Janakiraman. "

    "If the requested information is not available "
    "from your learned knowledge, say that the "
    "information is not available."

)


# ============================================================
# GENERATION SETTINGS
# ============================================================

MAX_INPUT_LENGTH = 512

MAX_NEW_TOKENS = 150

REPETITION_PENALTY = 1.05


# ============================================================
# GENERATE RESPONSE
# ============================================================

def generate_response(
    question: str,
    selected_model: str
) -> str:

    """
    Generate a response using either:

    ORIGINAL:

        Qwen2.5-0.5B-Instruct
        WITHOUT LoRA

    FINETUNED:

        Qwen2.5-0.5B-Instruct
        +
        Janakiraman LoRA adapter
    """


    # ========================================================
    # NORMALIZE MODEL NAME
    # ========================================================

    selected_model = (
        selected_model
        .lower()
        .strip()
    )


    # ========================================================
    # VALID MODEL CHECK
    # ========================================================

    if selected_model not in [
        "original",
        "finetuned"
    ]:

        selected_model = "finetuned"


    # ========================================================
    # CHECK FINE-TUNED MODEL
    # ========================================================

    if selected_model == "finetuned":

        if finetuned_model is None:

            raise RuntimeError(
                "Janakiraman fine-tuned model is not available. "
                "Check the checkpoint-170 folder."
            )


    # ========================================================
    # SELECT MODEL
    # ========================================================

    if selected_model == "original":

        active_model = finetuned_model

        system_prompt = ORIGINAL_SYSTEM_PROMPT

    else:

        active_model = finetuned_model

        system_prompt = FINETUNED_SYSTEM_PROMPT


    # ========================================================
    # CHAT MESSAGES
    # ========================================================

    messages = [

        {
            "role": "system",
            "content": system_prompt
        },

        {
            "role": "user",
            "content": question
        }

    ]


    # ========================================================
    # APPLY QWEN CHAT TEMPLATE
    # ========================================================

    prompt = tokenizer.apply_chat_template(

        messages,

        tokenize=False,

        add_generation_prompt=True

    )


    # ========================================================
    # TOKENIZE
    # ========================================================

    inputs = tokenizer(

        prompt,

        return_tensors="pt",

        truncation=True,

        max_length=MAX_INPUT_LENGTH

    )


    # ========================================================
    # MOVE INPUT TO GPU / CPU
    # ========================================================

    inputs = {

        key: value.to(DEVICE)

        for key, value in inputs.items()

    }


    # ========================================================
    # GENERATION
    # ========================================================

    with torch.inference_mode():

        # ----------------------------------------------------
        # ORIGINAL QWEN
        # ----------------------------------------------------

        if selected_model == "original":

            print(
                "Using ORIGINAL Qwen2.5-0.5B-Instruct"
            )


            # ------------------------------------------------
            # IMPORTANT
            #
            # Disable LoRA.
            #
            # This means:
            #
            # Original Qwen
            #      +
            #      NO Janakiraman LoRA
            # ------------------------------------------------

            with active_model.disable_adapter():

                outputs = active_model.generate(

                    **inputs,

                    max_new_tokens=MAX_NEW_TOKENS,

                    do_sample=False,

                    repetition_penalty=REPETITION_PENALTY,

                    pad_token_id=tokenizer.pad_token_id,

                    eos_token_id=tokenizer.eos_token_id,

                    use_cache=True

                )


        # ----------------------------------------------------
        # FINE-TUNED QWEN
        # ----------------------------------------------------

        else:

            print(
                "Using JANAKIRAMAN Fine-Tuned Qwen + LoRA"
            )


            outputs = active_model.generate(

                **inputs,

                max_new_tokens=MAX_NEW_TOKENS,

                do_sample=False,

                repetition_penalty=REPETITION_PENALTY,

                pad_token_id=tokenizer.pad_token_id,

                eos_token_id=tokenizer.eos_token_id,

                use_cache=True

            )


    # ========================================================
    # REMOVE INPUT TOKENS
    # ========================================================

    input_length = inputs[
        "input_ids"
    ].shape[1]


    generated_tokens = outputs[0][
        input_length:
    ]


    # ========================================================
    # DECODE RESPONSE
    # ========================================================

    response = tokenizer.decode(

        generated_tokens,

        skip_special_tokens=True

    ).strip()


    # ========================================================
    # EMPTY RESPONSE
    # ========================================================

    if not response:

        response = (
            "I could not generate a response."
        )


    return response


# ============================================================
# CHAT ENDPOINT
# ============================================================

@router.post(
    "/",
    response_model=ChatResponse
)
async def chat(
    request: ChatRequest
):

    # ========================================================
    # CLEAN USER MESSAGE
    # ========================================================

    user_message = request.message.strip()


    # ========================================================
    # EMPTY MESSAGE
    # ========================================================

    if not user_message:

        return ChatResponse(

            response="Please enter a question."

        )


    # ========================================================
    # GET SELECTED MODEL
    # ========================================================

    selected_model = (
        request.model
        .lower()
        .strip()
    )


    # ========================================================
    # VALIDATE SELECTED MODEL
    # ========================================================

    if selected_model not in [

        "original",
        "finetuned"

    ]:

        selected_model = "finetuned"


    # ========================================================
    # LOG REQUEST
    # ========================================================

    print()
    print("-" * 70)

    print(
        "User question :",
        user_message
    )

    print(
        "Selected model:",
        selected_model
    )


    if selected_model == "original":

        print(
            "Answer source : ORIGINAL Qwen2.5-0.5B-Instruct"
        )

    else:

        print(
            "Answer source : JANAKIRAMAN Fine-Tuned Qwen + LoRA"
        )


    # ========================================================
    # GENERATE
    # ========================================================

    try:

        response = generate_response(

            question=user_message,

            selected_model=selected_model

        )


    except Exception as error:

        print()
        print(
            "Model generation error:",
            repr(error)
        )

        return ChatResponse(

            response=(
                "Sorry, I could not generate "
                "a response right now."
            )

        )


    # ========================================================
    # LOG RESPONSE
    # ========================================================

    print(
        "Model response:",
        response
    )

    print("-" * 70)


    # ========================================================
    # RETURN RESPONSE
    # ========================================================

    return ChatResponse(

        response=response

    )