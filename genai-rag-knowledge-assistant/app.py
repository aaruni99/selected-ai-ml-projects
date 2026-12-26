from pathlib import Path
import argparse
import chromadb
from sentence_transformers import SentenceTransformer
from langgraph.graph import END, StateGraph

BASE = Path(__file__).parent
MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def retrieve(state):
    encoder = SentenceTransformer(MODEL)
    docs, metas = [], []
    for file in (BASE / "data").glob("*.txt"):
        text = file.read_text(encoding="utf-8")
        for start in range(0, len(text), 600):
            chunk = text[start:start + 700].strip()
            if chunk:
                docs.append(chunk)
                metas.append({"source": file.name, "offset": start})
    if not docs:
        return {**state, "passages": []}
    client = chromadb.PersistentClient(path=str(BASE / "chroma_db"))
    collection = client.get_or_create_collection("knowledge")
    if collection.count():
        collection.delete(where={})
    collection.add(ids=[str(i) for i in range(len(docs))], documents=docs,
                   metadatas=metas, embeddings=encoder.encode(docs, normalize_embeddings=True).tolist())
    query = encoder.encode([state["question"]], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=query, n_results=min(3, len(docs)))
    passages = [{"text": d, "source": m["source"]} for d, m in zip(result["documents"][0], result["metadatas"][0])]
    return {**state, "passages": passages}

def answer(state):
    text = "\n\n".join(f"[{p['source']}] {p['text']}" for p in state["passages"])
    return {**state, "answer": text or "No matching passages. Add text files under data/."}

graph = StateGraph(dict)
graph.add_node("retrieve", retrieve)
graph.add_node("answer", answer)
graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "answer")
graph.add_edge("answer", END)
app = graph.compile()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    print(app.invoke({"question": args.question, "passages": []})["answer"])
