"""
Offline evaluation for the financial RAG system.

Two layers:
  - retrieval.py : ranking metrics (Recall@k, MRR, nDCG@k, Hit@k) comparing
                   BM25 vs hybrid vs hybrid+reranker. No API key required.
  - agent.py     : answer-level grading (citation rate, keyword accuracy,
                   abstention / hallucination-resistance, optional LLM judge).
                   Requires a Gemini API key to generate answers.

Run via the `finrag-eval` console script (see `run.py`).
"""
