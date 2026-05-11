import os
import fitz  # pymupdf — the import name is different from the package name
import chromadb
import uuid
from sentence_transformers import SentenceTransformer


def extract_text(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text

# Chunk with chunk size of 500 and 100 words of overlap (20%) 
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at a sentence boundary instead of mid-word
        if end < len(text):
            last_period = chunk.rfind(".")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)
            if break_point > chunk_size * 0.3:
                chunk = chunk[:break_point + 1]
                end = start + break_point + 1

        chunk = chunk.strip()
        if len(chunk) > 30:  
            chunks.append(chunk)

        start = end - overlap

    return chunks


def ingest_folder(folder_path: str):
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
        name="notes",
        metadata={"hnsw:space": "cosine"},  # use cosine similarity
    )

    model = SentenceTransformer("all-MiniLM-L6-v2")  # download from HuggingFace

    pdf_files = [f for f in os.listdir(folder_path) if f.endswith(".pdf")]
    print(f"Found {len(pdf_files)} PDFs\n")

    total_chunks = 0

    for filename in sorted(pdf_files):
        filepath = os.path.join(folder_path, filename)

        # Extract
        text = extract_text(filepath)
        if not text.strip():
            print(f"  Skipping {filename} — no text extracted")
            continue

        # Chunk
        chunks = chunk_text(text)
        print(f"  {filename}: {len(chunks)} chunks")

        # Embed + Store
        vector = model.encode(chunks)
        collection.add(
            documents=chunks,  
            embeddings=vector,
            metadatas=[{"source": filename, "chunk_index": i} for i in range(len(chunks))],
            ids=[str(uuid.uuid4()) for _ in chunks],
        )
        
        # ChromaDB does both, so dont have to manually import embedding model 
        # collection.add(
        #     documents=chunks,
        #     metadatas=[{"source": filename, "chunk_index": i} for i in range(len(chunks))],
        #     ids=[str(uuid.uuid4()) for _ in chunks],
        # )

        total_chunks += len(chunks)

    print(f"\nDone. {total_chunks} chunks from {len(pdf_files)} files.")
    print(f"Collection now has {collection.count()} total chunks.")


if __name__ == "__main__":
    ingest_folder("./notes")