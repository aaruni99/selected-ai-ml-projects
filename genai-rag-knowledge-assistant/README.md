# GenAI RAG Knowledge Assistant

A local Retrieval-Augmented Generation retrieval demo using Sentence Transformers, ChromaDB and a LangGraph workflow.

## Run
```bash
pip install -r requirements.txt
python app.py --question "What is average precision?"
python evaluate.py
```
The first run downloads the embedding model. Add your own UTF-8 .txt documents under data/ to change the corpus.

See the [executed results report](https://github.com/aaruni99/selected-ai-ml-projects/blob/main/genai-rag-knowledge-assistant/RESULTS.md) for retrieval metrics and the small-benchmark caveat.

## Evaluation and artifacts
evaluate.py runs four hand-authored query/relevant-source pairs and writes:
- results/retrieval_metrics.json — Recall@3, Mean Reciprocal Rank (MRR), and per-query retrieval ranks
- results/retrieval_ranks.png — chart of the expected source rank for each query

This is a tiny smoke benchmark, not a representative retrieval benchmark. The app returns retrieved passages with source filenames; it does not currently call a generative LLM. Therefore, describe it as a RAG retrieval pipeline/prototype, not a fully generative assistant.

## Architecture
Document loading and chunking → Hugging Face embeddings → Chroma vector store → similarity retrieval → LangGraph answer/context node.

## Next evaluation steps
Build a larger held-out question set, label all relevant passages, compare chunk sizes and embedding models, and evaluate citation accuracy and answer faithfulness after integrating a generator.
