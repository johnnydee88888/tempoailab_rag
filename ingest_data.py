import os
import uuid
import pandas as pd
from docx import Document
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer
import tiktoken

# ==============================

# CONFIG

# ==============================

COLLECTION_NAME = "rag_v1_768"
DATA_FOLDER = "data"

CHUNK_SIZE = 400
OVERLAP = 80

BATCH_SIZE = 64

# ==============================

# INIT

# ==============================

client = QdrantClient(path="./storage")
model = SentenceTransformer("BAAI/bge-base-en-v1.5")
encoding = tiktoken.get_encoding("cl100k_base")

print("Embedding model dimension:", model.get_sentence_embedding_dimension())
# ==============================

# CHUNK FUNCTION

# ==============================

def chunk_text(text, chunk_size=400, overlap=80):

    tokens = encoding.encode(text)  
    chunks = []  

    start = 0  

    while start < len(tokens):  

        end = start + chunk_size  
        chunk = tokens[start:end]  

        chunks.append(encoding.decode(chunk))  

        start += chunk_size - overlap  

    return chunks  

# ==============================

# FILE READERS

# ==============================

def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def read_excel(path):
    xls = pd.ExcelFile(path)  
    full_text = ""  

    for sheet in xls.sheet_names:  

        df = pd.read_excel(xls, sheet_name=sheet)  

        sheet_text = df.astype(str).apply(lambda x: " ".join(x), axis=1).str.cat(sep="\n")  

        full_text += f"\n\nSheet: {sheet}\n{sheet_text}"  

    return full_text  

def read_docx(path):
    doc = Document(path)  

    return "\n".join([p.text for p in doc.paragraphs])  

def read_pdf(path):
    reader = PdfReader(path)  

    return "\n".join([page.extract_text() or "" for page in reader.pages])  

def read_csv(path):
    df = pd.read_csv(path)  

    return df.astype(str).apply(lambda x: " ".join(x), axis=1).str.cat(sep="\n")  

# ==============================

# FILE PARSER

# ==============================

def read_file(path):
    if path.endswith(".txt"):  
        return read_txt(path)  
    elif path.endswith(".xlsx"):  
        return read_excel(path)  
    elif path.endswith(".csv"):  
        return read_csv(path)  
    elif path.endswith(".docx"):  
        return read_docx(path)  
    elif path.endswith(".pdf"):  
        return read_pdf(path)  

    return None  

# ==============================

# INGEST FUNCTION

# ==============================

def ingest():
    total_files = 0  
    total_chunks = 0  

    for root, dirs, files in os.walk(DATA_FOLDER):  

        for filename in files:  

            file_path = os.path.join(root, filename)  
            text = read_file(file_path)  

            if not text or len(text.strip()) == 0:  
                continue  

            print(f"\nProcessing {filename}")  

            chunks = chunk_text(text, CHUNK_SIZE, OVERLAP)  

            print(f"Chunks created: {len(chunks)}")  
            total_files += 1  
            total_chunks += len(chunks)  

            batch = []  

            for i, chunk in enumerate(chunks):  

                vector = model.encode("passage: " + chunk).tolist()  

                batch.append(  

                PointStruct(  
                    id=str(uuid.uuid4()),  
                    vector=vector,  
                    payload={  
                        "text": chunk,  
                        "source_file": filename,  
                        "chunk_id": i,  
                        "folder": root  
                    }  
                )  

            )  

            if len(batch) >= BATCH_SIZE:  

                client.upsert(  
                    collection_name=COLLECTION_NAME,  
                    points=batch  
                )  

                batch = []  

            if batch:  

                client.upsert(  
                    collection_name=COLLECTION_NAME,  
                    points=batch  
             )  

        

    print("\n==========================")  
    print("INGEST COMPLETE")  
    print("Files processed:", total_files)  
    print("Total chunks:", total_chunks)  
    print("==========================")  

if __name__ == "__main__":
    ingest()

