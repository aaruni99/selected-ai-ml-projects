from pathlib import Path
import argparse
from typing import TypedDict

import chromadb
from langgraph.graph import END, StateGraph
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
DB_DIR = BASE / "chroma_db"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

class RAGState(TypedDict):
    question: str
    passages: list[dict]
    answer: str

def build_index():
    encoder = SentenceTransformer(MODEL_NAME)
    chunks, metadata = [], []
    for path in sorted(DATA_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for start in range(0, len(text), 600):
            chunk = text[start:start + 700].strip()
            if chunk:
                chunks.append(chunk)
                metadata.append({"source": path.name, "offset": start})
    if not chunks:
        raise RuntimeError(f"No .txt documents found in {DATA_DIR}")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection("knowledge")
    except Exception:
        pass
    collection = client.create_collection("knowledge")
    vectors = encoder.encode(chunks, normalize_embeddings=True).tolist()
    collection.add(ids=[f"chunk-{i}" for i in range(len(chunks))],
                   documents=chunks, metadatas=metadata, embeddings=vectors)
    return encoder, collection

def retrieve(state: RAGState):
    encoder, collection = build_index()
    query = encoder.encode([state["question"]], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=query, n_results=min(3, collection.count()))
    passages = [{"text": d, "source": m["source"], "distance": float(dist)}
                for d, m, dist in zip(result["documents"][0], result["metadatas"][0],
                                      result["distances"][0])]
    return {**state, "passages": passages}

def answer(state: RAGState):
    if not state["passages"]:
        response = "No relevant passages found. Add .txt files under data/."
    else:
        response = "\n\n".join(
            f"[{p['source']}] {p['text']}" for p in state["passages"]
        )
    return {**state, "answer": response}

def make_app():
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("answer", answer)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "answer")
    workflow.add_edge("answer", END)
    return workflow.compile()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local RAG retrieval demo")
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    result = make_app().invoke({"question": args.question, "passages": [], "answer": ""})
    print(result["answer"])
