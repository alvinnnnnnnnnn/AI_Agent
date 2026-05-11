from ddgs import DDGS
import uuid
import chromadb

def web_search(query: str) -> str:
    results = DDGS().text(query, max_results=3)
    output = []
    for r in results:
        output.append(f"Title: {r['title']}\nURL: {r['href']}\nSnippet: {r['body']}\n")
    return "\n---\n".join(output) if output else "No results found."

WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information. Use this when you need up-to-date facts, recent news, or anything not in your training data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query — keep it specific, 3-8 words"
                }
            },
            "required": ["query"]
        }
    }
}

def search_notes(query: str) -> str:
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_collection("notes")

    results = collection.query(
        query_texts=[query],
        n_results=3,
    )

    if not results["documents"] or not results["documents"][0]:
        return "No relevant notes found."

    chunks = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        source = meta.get("source", "unknown")
        chunks.append(f"[Source: {source}]\n{doc}")

    return "\n\n---\n\n".join(chunks)

SEARCH_NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "description": "Search your personal course notes for information about databases, SQL, normalization, triggers, ER models, and relational algebra. Use this when the question is about database concepts or SQL.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What you're looking for — describe the concept"
                }
            },
            "required": ["query"]
        }
    }
}

TOOL_SCHEMAS = [WEB_SEARCH_SCHEMA, SEARCH_NOTES_SCHEMA]

TOOL_FUNCTIONS = {
    "web_search": web_search,
    "search_notes": search_notes,
}

def save_session(query: str, answer: str):
    """Save a completed research session to memory."""
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(
        name="memory",
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        documents=[f"Question: {query}\nAnswer: {answer}"],
        metadatas=[{"query": query, "type": "session"}],
        ids=[str(uuid.uuid4())],
    )


def recall_sessions(query: str) -> str:
    """Search past sessions for relevant previous research."""
    client = chromadb.PersistentClient(path="./chroma_db")

    try:
        collection = client.get_collection("memory")
    except:
        return ""

    if collection.count() == 0:
        return ""

    results = collection.query(
        query_texts=[query],
        n_results=2,
    )

    if not results["documents"] or not results["documents"][0]:
        return ""

    past = []
    for doc in results["documents"][0]:
        past.append(doc)

    return "\n\nRelevant past research:\n" + "\n---\n".join(past)