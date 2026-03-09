from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import requests

COLLECTION_NAME = "rag_v1_768"

client = QdrantClient(path="./storage")

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

question = input("Question: ")

vector = model.encode("query: " + question).tolist()

results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=vector,
    limit=5
)

context = "\n\n---\n\n".join([p.payload["text"] for p in results.points])

prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

Answer:
"""

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "qwen2.5:7b",
        "prompt": prompt,
        "stream": False
    }
)

print("\nAnswer:\n")
print(response.json()["response"])