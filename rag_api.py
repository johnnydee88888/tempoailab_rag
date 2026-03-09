from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import requests

app = FastAPI()

# ==============================
# CONFIG
# ==============================
COLLECTION_NAME = "rag_v1_768"
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:7b"

# ==============================
# INIT
# ==============================
client = QdrantClient(path="./storage")
embed_model = SentenceTransformer("BAAI/bge-base-en-v1.5")

# ==============================
# REQUEST MODEL
# ==============================
class QueryRequest(BaseModel):
    question: str

# ==============================
# RAG ENDPOINT
# ==============================
@app.post("/ask")
def ask_question(req: QueryRequest):

    # 1️⃣ Embed user question
    query_vector = embed_model.encode(
    "query: " + req.question
    ).tolist()

    # 2️⃣ Search top 5
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=5
    )

    # 3️⃣ Gabungkan context
    context_texts = [r.payload["text"] for r in results]

    print("RETRIEVED CHUNKS:")
    for c in context_texts:
        print(c[:200])

    context = "\n\n".join(context_texts)

    # 4️⃣ Prompt untuk LLM
    prompt = f"""
Gunakan konteks berikut untuk menjawab pertanyaan.

Konteks:
{context}

Pertanyaan:
{req.question}

Jawaban:
"""

    # 5️⃣ Kirim ke Ollama
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        }
    )

    answer = response.json()["response"]

    return {"answer": answer}

import uvicorn

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)