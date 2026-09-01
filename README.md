# 🤖 Personal AI From Scratch — Janakiraman Personal AI Agent

A personal AI project that explores the complete journey from neural-network fundamentals to building a personalized Large Language Model (LLM) assistant.

The project uses the **original Qwen/Qwen2.5-0.5B-Instruct model as the base model** and fine-tunes it using a custom personal dataset to create the **Janakiraman Fine-Tuned Model**, which is used as the core model for the personal AI agent.

---

## 🧠 Model Overview

This project uses an existing pre-trained Qwen model and customizes it through fine-tuning.

### Original Model

**Qwen/Qwen2.5-0.5B-Instruct**

This is the original pre-trained instruction-following model used as the foundation for the project.

### Fine-Tuned Model

**Janakiraman Fine-Tuned Model**

The original Qwen model was fine-tuned using a custom personal dataset containing information and question-answer examples related to Janakiraman.

```text
Original Qwen Model
Qwen/Qwen2.5-0.5B-Instruct
              │
              │
              ▼
       Custom Personal Dataset
              │
              │
              ▼
        LoRA / PEFT
         Fine-Tuning
              │
              ▼
 Janakiraman Fine-Tuned Model
              │
              ▼
     Personal AI Agent
```

The **Janakiraman Fine-Tuned Model is not a model trained completely from scratch**. It is a personalized version of the original Qwen model created through parameter-efficient fine-tuning.

---

# 🎯 Fine-Tuning Process

The original Qwen model is fine-tuned using **LoRA (Low-Rank Adaptation)** with **PEFT (Parameter-Efficient Fine-Tuning)**.

The process is:

```text
Qwen/Qwen2.5-0.5B-Instruct
              ↓
      Personal Dataset
              ↓
       Data Preparation
              ↓
        Tokenization
              ↓
       LoRA / PEFT
              ↓
         Fine-Tuning
              ↓
Janakiraman Fine-Tuned Model
              ↓
       Personal AI Agent
```

### Fine-Tuning Configuration

| Parameter               | Value                        |
| ----------------------- | ---------------------------- |
| Base Model              | Qwen/Qwen2.5-0.5B-Instruct   |
| Fine-Tuning Method      | LoRA                         |
| Framework               | PEFT                         |
| Deep Learning Framework | PyTorch                      |
| Epochs                  | 8                            |
| Batch Size              | 2                            |
| Gradient Accumulation   | 4                            |
| Learning Rate           | 2e-4                         |
| Maximum Sequence Length | 512                          |
| GPU                     | NVIDIA GeForce RTX 2050      |
| Fine-Tuned Model        | Janakiraman Fine-Tuned Model |

---

# 📊 Personal Dataset

The fine-tuning dataset is stored in:

```text
data/personal_dataset.jsonl
```

The dataset contains custom question-and-answer examples designed to teach the model personal information and preferred responses.

Example:

```json
{
  "instruction": "Who is Janakiraman?",
  "response": "Janakiraman is a B.Tech graduate in Artificial Intelligence and Data Science."
}
```

The dataset is used only for fine-tuning the original Qwen model.

---



# 🖥️ Screenshots

The following screenshots demonstrate the **Janakiraman Personal AI Agent and QWEN Model **, including the frontend interface and model interaction.

## Personal AI Agent — Chat Interface

## AI Response
## Janakiraman Fine tuning model response
<img width="1902" height="906" alt="Screenshot 2026-09-01 154856" src="https://github.com/user-attachments/assets/fc5b779e-956e-4b30-88d3-8893606217d2" />
## original Qwen model response
<img width="1722" height="906" alt="Screenshot 2026-09-01 154955" src="https://github.com/user-attachments/assets/a62996f5-cb0e-4017-9c7d-87b37f700adf" />


# 🏗️ System Architecture


                    ┌──────────────────────────┐
                    │        User              │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │     React Frontend       │
                    │   Personal AI Chat UI    │
                    └────────────┬─────────────┘
                                 │
                                 │ HTTP Request
                                 ▼
                    ┌──────────────────────────┐
                    │      FastAPI Backend     │
                    │       Chat API           │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │ Janakiraman Fine-Tuned   │
                    │          Model           │
                    │                          │
                    │ Qwen 0.5B + LoRA/PEFT    │
                    └────────────┬─────────────┘
                                 │
                                 ▼
                    ┌──────────────────────────┐
                    │    Personalized Answer   │
                    └──────────────────────────┘
```

---

# 🚀 How to Run

## 1. Clone the Repository

```bash
git clone https://github.com/Janakiraman639/personal-ai-from-scratch.git
cd personal-ai-from-scratch
```

## 2. Create Virtual Environment

```bash
python -m venv jon
```

Activate it on Windows:

```powershell
.\jon\Scripts\Activate.ps1
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Check GPU

```bash
python test_gpu.py
```

## 5. Fine-Tune the Model

```bash
python train_finetune.py
```

This uses the original **Qwen/Qwen2.5-0.5B-Instruct** model and the personal dataset to create the **Janakiraman Fine-Tuned Model**.

## 6. Test the Fine-Tuned Model

```bash
python test_finetuned_llm.py
```

## 7. Start the Backend

```bash
uvicorn main:app --reload
```

Backend:

```text
http://127.0.0.1:8000
```

Swagger API documentation:

```text
http://127.0.0.1:8000/docs
```

## 8. Start the Frontend

```bash
cd 19_frontend
npm install
npm run dev
```

Frontend:

```text
http://localhost:5173
```

---

# 🛠️ Technology Stack

### AI / LLM

* Qwen/Qwen2.5-0.5B-Instruct
* Hugging Face Transformers
* PyTorch
* PEFT
* LoRA

### Backend

* Python
* FastAPI
* Uvicorn

### Frontend

* React
* Vite
* JavaScript
* Axios

### Development

* Git
* GitHub
* VS Code
* CUDA
* NVIDIA GPU

---

# 🌟 Key Achievement

The main objective of this project is to demonstrate how a **general-purpose pre-trained LLM can be customized into a personal AI assistant**.

```text
        ORIGINAL MODEL
              │
              ▼
 Qwen/Qwen2.5-0.5B-Instruct
              │
              │ Fine-Tuning
              │ + Personal Dataset
              │ + LoRA / PEFT
              ▼
 JANAKIRAMAN FINE-TUNED MODEL
              │
              ▼
      PERSONAL AI AGENT
```

This project combines **AI fundamentals, LLM fine-tuning, backend API development, and frontend application development** into one complete personal AI system.

---

# 🔮 Future Scope

* RAG-based personal knowledge retrieval
* Vector database integration
* Long-term conversation memory
* Voice input and voice output
* Document understanding
* Multimodal capabilities
* AI agent tool calling
* Model quantization
* Cloud deployment
* Mobile application
* Continuous model improvement
* Model evaluation and benchmarking

---

# 👨‍💻 Author

**Janakiraman A**

B.Tech — Artificial Intelligence and Data Science

GitHub: **Janakiraman639**

---

# ⭐ GitHub Showcase

This repository contains the complete development journey of the project, from **AI fundamentals and neural networks to LLM fine-tuning and a working Personal AI Agent**.

The project demonstrates the process of taking an **original Qwen model**, fine-tuning it with a custom personal dataset, and integrating the resulting **Janakiraman Fine-Tuned Model** into a full-stack AI application.
