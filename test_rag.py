from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "rag_v1_768"

client = QdrantClient(path="./storage")

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

query = "isi pertanyaan yang berhubungan dengan dokumen"

vector = model.encode("query: " + query).tolist()

results = client.query_points(
    collection_name=COLLECTION_NAME,
    query=vector,
    limit=3
)

for point in results.points:
    print("\nScore:", point.score)
    print(point.payload["text"])