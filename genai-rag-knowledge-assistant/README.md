# GenAI RAG Knowledge Assistant

Local Retrieval-Augmented Generation demo using sentence-transformer embeddings, ChromaDB vector search, and a LangGraph retrieval/answer workflow.

## Run
```bash
pip install -r requirements.txt
python app.py --question "What is RAG?"
```
The first run downloads the embedding model. Add .txt files to data/. The demo returns retrieved source passages as context; it does not call an external LLM. Evaluate retrieval with Recall@k and MRR before using a custom corpus. This is a learning prototype, not a production system.