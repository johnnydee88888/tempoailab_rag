from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

client = QdrantClient(path="./storage")

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

query = "example question"

vector = model.encode("query: " + query).tolist()

results = client.search(
    collection_name="rag_v1_768",
    query =vector,
    limit=3
)

for r in results:
    print(r.payload["text"])