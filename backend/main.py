from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from routes.chat import router as chat_router


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Janakiraman Personal AI Agent API",
    description=(
        "Personal AI Agent powered by Qwen2.5-0.5B-Instruct "
        "with optional Janakiraman LoRA fine-tuning"
    ),
    version="2.0.0",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],

    allow_credentials=True,

    allow_methods=[
        "*"
    ],

    allow_headers=[
        "*"
    ],
)


# ============================================================
# CHAT ROUTER
# ============================================================

app.include_router(
    chat_router,
    prefix="/api",
)


# ============================================================
# ROOT
# ============================================================

@app.get("/")
async def root():

    return {
        "status": "online",

        "message": (
            "Janakiraman Personal AI Agent backend is running"
        ),

        "models": {
            "fine_tuned": (
                "Qwen2.5-0.5B-Instruct + Janakiraman LoRA"
            ),

            "base": (
                "Qwen2.5-0.5B-Instruct"
            ),
        },
    }


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "service": "Janakiraman Personal AI Agent",
    }


# ============================================================
# AVAILABLE MODELS
# ============================================================

@app.get("/api/models")
async def get_models():

    return {
        "models": [
            {
                "id": "fine_tuned",
                "name": "Janakiraman AI",
                "description": (
                    "Qwen2.5-0.5B-Instruct fine-tuned "
                    "with Janakiraman's personal knowledge"
                ),
                "type": "fine_tuned",
            },

            {
                "id": "base",
                "name": "Qwen 2.5",
                "description": (
                    "Original Qwen2.5-0.5B-Instruct "
                    "base model"
                ),
                "type": "base",
            },
        ]
    }


# ============================================================
# API INFORMATION
# ============================================================

@app.get("/api")
async def api_info():

    return {
        "name": "Janakiraman Personal AI Agent",
        "version": "2.0.0",

        "available_models": [
            "fine_tuned",
            "base",
        ],

        "chat_endpoint": "/api/chat/",
        "models_endpoint": "/api/models",
        "health_endpoint": "/health",
    }