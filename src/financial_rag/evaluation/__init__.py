"""
Offline evaluation for the financial RAG system.

"Evaluation" here means measuring quality offline with a fixed set of questions,
so changes to the system can be compared with numbers instead of guesses.

Two layers:
  - retrieval.py : ranking metrics (scores for how good the search result list is -
                   Recall@k, MRR, nDCG@k, Hit@k) comparing BM25 vs hybrid vs
                   hybrid+reranker. No API key required.
  - agent.py     : answer-level grading (citation rate, keyword accuracy, and
                   abstention / hallucination-resistance - i.e. does it correctly
                   refuse to answer when it shouldn't - plus an optional LLM judge).
                   Requires a Gemini API key to generate answers.

Run via the `finrag-eval` console script (see `run.py`).
"""
