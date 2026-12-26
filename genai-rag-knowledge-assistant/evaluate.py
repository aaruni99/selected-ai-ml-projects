from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from app import build_index

CASES = [
    ("How do precision and recall apply to fraud detection?", "fraud_detection.txt"),
    ("What is TF-IDF used for in healthcare text?", "healthcare_nlp.txt"),
    ("What do bootstrap intervals and SHAP explain?", "model_explainability.txt"),
    ("What does average precision summarize?", "fraud_detection.txt"),
]

def main():
    encoder, collection = build_index()
    reciprocal_ranks, recalls, rows = [], [], []
    for question, relevant_source in CASES:
        vector = encoder.encode([question], normalize_embeddings=True).tolist()
        result = collection.query(query_embeddings=vector, n_results=min(3, collection.count()))
        sources = [meta["source"] for meta in result["metadatas"][0]]
        ranks = [i + 1 for i, source in enumerate(sources) if source == relevant_source]
        rank = min(ranks) if ranks else None
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        recalls.append(1.0 if rank else 0.0)
        rows.append({"question": question, "expected_source": relevant_source,
                     "retrieved_sources": sources, "rank": rank})
    metrics = {"evaluation_set_size": len(CASES), "k": 3,
        "recall_at_3": sum(recalls) / len(recalls),
        "mean_reciprocal_rank": sum(reciprocal_ranks) / len(reciprocal_ranks),
        "cases": rows,
        "caveat": "Tiny hand-authored demo benchmark; not representative of a real corpus."}
    out = Path("results"); out.mkdir(exist_ok=True)
    (out / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = [f"Q{i+1}" for i in range(len(rows))]
    ranks = [r["rank"] if r["rank"] is not None else 4 for r in rows]
    ax.bar(labels, ranks)
    ax.set(xticks=range(len(labels)), ylabel="Rank of expected source (4 = not in top 3)",
           title="RAG retrieval evaluation (top 3)")
    ax.set_ylim(0, 4); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(out / "retrieval_ranks.png", dpi=160)
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
