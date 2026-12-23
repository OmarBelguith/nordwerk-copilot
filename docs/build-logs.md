# Build logs

This repo is built in public. Each feature lands with a post, real numbers,
and the failures included.

| Date | Post | What landed in the repo |
|---|---|---|
| 17 Dec 2026 | Launch: building an enterprise LLM system in public | — |
| 18 Dec 2026 | Build log #1: 74 cases, 94.6%, 0 RBAC leaks | Retrieval, RBAC before search, tools, escalation, evals (`app/`, `evals/`) |
| 22 Dec 2026 | How do you test Arabic AI? | Arabic eval cases (`evals/cases.py`) |
| 12 Jan 2027 | Build log #2: embeddings lost to character n-grams | Retrieval comparison (`app/semantic.py`, `evals/compare_retrieval.py`) |
| 14 Jan 2027 | Dialect: formal Arabic 93%, dialect 62% | 16 dialect/code-switching cases (`evals/dialect_cases.py`) |
| 19 Jan 2027 | Access control before search | RBAC design (`docs/architecture.md`) |
| 21 Jan 2027 | A good copilot knows when to shut up | Escalation rules (`app/copilot.py`) |
| 26 Jan 2027 | Things I got wrong | This file, README lessons |
| Not posted yet | Build log #3: hybrid search, hit@1 47/47, dialect set 13/16 | Local multilingual embeddings in Qdrant, RRF hybrid (`app/vector.py`, `evals/compare_v2.py`) |

Next: pretrained multilingual embeddings vs character n-grams, dialect
handling, second build. Measure first, claim second.
