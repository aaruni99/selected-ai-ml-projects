# Executed retrieval evaluation

**GitHub Actions run:** [Run #12](https://github.com/aaruni99/selected-ai-ml-projects/actions/runs/51964812117)  
**Environment:** GitHub-hosted Ubuntu runner, Python 3.11  
**Embedding model:** sentence-transformers/all-MiniLM-L6-v2  
**Vector store:** ChromaDB  
**Evaluation set:** Four hand-authored question / expected-source pairs; top-k = 3.

| Metric | Observed value |
|---|---:|
| Recall@3 | 1.000 |
| Mean Reciprocal Rank | 1.000 |
| Queries evaluated | 4 |
| Expected source rank | 1 for all 4 queries |

All four expected source files appeared at rank 1 in this small test set.

**Critical limitation:** Four questions over a tiny hand-authored corpus are only a smoke benchmark. These values should not be interpreted as general RAG retrieval quality. A credible evaluation requires a larger held-out query set, multiple relevant documents per query, hard negatives, and tests on the intended corpus.

The workflow artifact contains retrieval_metrics.json and retrieval_ranks.png. The application currently retrieves and cites passages; it does not call a generative LLM.
