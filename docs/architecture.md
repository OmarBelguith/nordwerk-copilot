# Architecture notes

```
User (EN / AR / FR, with a role)
  │
  ├─ intent routing ──► tools: order status · create ticket
  │                     sensitive: password reset ──► pending human approval
  │                     angry / wants human ──► escalate with context
  │
  └─ retrieval (TF-IDF v1)
       1. role filter FIRST — forbidden docs never scored
       2. normalise: accents, Arabic diacritics, ة/ه, إ/ا, prefix stripping
       3. cross-lingual keyword expansion (AR/FR -> EN)
       4. same-language boost for Arabic queries
       │
       ├─ confidence >= 0.18 ──► extract best sentence + cite [doc-id]
       └─ confidence <  0.18 ──► escalate to human, question attached
```

## Decisions and why

- **RBAC before retrieval, not after generation.** Post-filtering answers
  leaks through paraphrase and through "I can't tell you that" patterns that
  confirm a document exists. If the doc was never retrieved, it can't leak.
  Eval: 0 leaks in 7 attempts, including asking in Arabic.
- **Extractive answers in v1.** The cited sentence is either right or visibly
  wrong. An LLM layer comes after groundedness can be measured.
- **Escalation is a feature with a metric** (90% correct on the eval set),
  not an error path. The one miss is documented in the README.
- **Sensitive actions need a human.** Password reset creates an approval
  request. The copilot has no path to execute it.
- **PII redaction before logging**, so eval/failure logs are safe to share.

## Production plug-in points

| v1 (local, €0) | Production |
|---|---|
| TF-IDF `search(query, role)` | Multilingual embeddings, Postgres + pgvector, same interface |
| Keyword cross-lingual map | Embedding model handles it; map deleted |
| Extractive cited sentence | LLM rewrite constrained to retrieved docs + groundedness check |
| Stdlib HTTP server | FastAPI, auth via company SSO, role from IdP claims |
| In-memory tickets/approvals | Real ticketing + approval workflow |
| Hand-written 74-case eval set | 100+ cases, grown from production failure logs |

## Scoping notes (how I'd run this with a customer)

Week 1: shadow the support team, collect the 50 most-asked questions and
the documents that answer them, agree what must never be answered by a bot.
Ship the boring baseline behind a flag to one team. Week 2: evals from real
questions, embeddings if retrieval is the bottleneck (measure first), rollout
plan with an owner inside the team and a weekly unanswered-questions review.
