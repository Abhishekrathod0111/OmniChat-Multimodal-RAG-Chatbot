from app.rag.embedder import embed_text, cosine_similarity

# In-memory vector store — list of {text, embedding}
_store: list[dict] = []

def add_chunks(chunks: list[str]):
    for chunk in chunks:
        embedding = embed_text(chunk)
        _store.append({ "text": chunk, "embedding": embedding })

def retrieve(query: str, top_k: int = 4) -> tuple[list[str], float]:
    if not _store:
        return [], 0.0
    query_embedding = embed_text(query)
    scored = [
        {
            "text": item["text"],
            "score": cosine_similarity(query_embedding, item["embedding"])
        }
        for item in _store
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[:top_k]
    top_score = top[0]["score"] if top else 0.0
    return [item["text"] for item in top], top_score

def clear_store():
    _store.clear()

def store_size() -> int:
    return len(_store)