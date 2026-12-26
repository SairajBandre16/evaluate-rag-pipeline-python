# Evaluate a RAG Pipeline in Python: Recall@k and LLM Judge

Evaluate a RAG pipeline in Python with no framework: recall@k and MRR for retrieval, a local LLM judge for answers, and a test of how often that judge is right.

Full walkthrough, explanations and test results: [Evaluate a RAG Pipeline in Python: Recall@k and LLM Judge](https://ctrlautomate.dev/blog/evaluate-rag-pipeline-python)

## Files

- `eval_answers.py`
- `eval_retrieval.py`
- `judge_vs_human.py`
- `rag.py`
- `testset.py`

`rag.py` comes from [rag-python-from-scratch](https://ctrlautomate.dev/blog/rag-python-from-scratch) and is copied here unchanged so the scripts run.

## Install

```bash
pip install -r requirements.txt
```

## Tested with

Python 3.14.6, Python 3.11.18, Ollama 0.40.24, ollama-python 0.6.5, pydantic 2.14.4, Qwen3 4B Instruct 2507, Qwen3 1.7B, Linux (tested 2026-12-19).

## Notes

- Read the post before running anything: it explains the settings, limits and safe defaults.
- Secrets come from environment variables. Never commit a `.env` file.

More code from the blog: [ctrlautomate-code](https://github.com/SairajBandre16/ctrlautomate-code). Blog: [Ctrl+Automate](https://ctrlautomate.dev).

## License

MIT
