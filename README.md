# NordWerk copilot — a deployment case study

A support/ops copilot for a fictional mid-size logistics company. I built it
the way I'd build the first version inside a real company: small, measurable,
and honest about where it breaks.

The company is made up. The problems aren't. Employees ask questions in
English, Arabic and French. Some documents are HR-only and must never leak
into an answer for everyone else. Some requests shouldn't be answered at
all — they should become a ticket, an order lookup, or a human conversation.

## What it does

- Answers from 23 internal documents, always citing the source. No citation,
  no answer.
- Role-based access control enforced **before** retrieval. An employee asking
  about salary bands doesn't get a filtered answer; the document is never
  even scored.
- Tools, not just chat: order status lookup, ticket creation, and password
  reset — which never executes directly, it creates a pending human approval.
- Low confidence means escalation to a human with the question attached.
  Guessing is treated as a bug.
- PII (emails, phone numbers) is redacted from anything logged.

## The baseline is deliberately boring

Retrieval is local TF-IDF. No embeddings, no LLM, no API keys. That sounds
like a limitation, and it is, but it's also the point of v1: I wanted the
eval harness, the access control and the escalation behaviour working and
measured **before** spending money on a model. The interfaces are where the
production version plugs in — multilingual embeddings in pgvector behind
`search(query, role)`, an LLM rewriting answers from the same role-filtered,
cited documents.

Cross-lingual questions (ask in Arabic, document in English) run on a small
hand-built keyword map. It works for vocabulary I thought of and fails on
everything else. The eval set exists to show exactly where.

## Numbers (74 labelled cases, run locally)

| Metric | Result |
|---|---|
| Overall pass | 94.6% |
| Grounded answers (right doc cited) | 93.6% |
| Retrieval hit@1 / hit@3 | 93.6% / 100% |
| Action accuracy (tools + escalation) | 95.0% |
| RBAC leakage | 0 of 7 attempts |
| Escalation correct | 90.0% |
| By language | EN 95.8% · AR 93.3% · FR 90.9% |
| Latency p50 / p95 | 0.37 ms / 0.46 ms (local TF-IDF, not comparable to an LLM) |
| Cost per query | €0 at this stage |

Run them yourself: `python3 -m evals.run_evals`

## What broke, and what I did about it

First run was 90.5%, and the failures were more useful than the passes:

1. **My Arabic keyword map never matched.** I normalised queries (إجازة →
   اجازه) but not the map's keys, so cross-lingual Arabic silently did
   nothing. Arabic prefixes (الـ، بـ) broke matching too. Fixing both took
   Arabic from 73.3% to 93.3%.
2. **"Travel meal expenses" retrieves the travel policy, not expenses** — in
   English and Arabic. Ambiguous intent is a retrieval problem embeddings
   should help with, and I left it failing rather than tuning keywords to my
   own test set.
3. **"Stock price prediction for next year" gets a confident answer** from
   the leave policy, because "next year" matches. A confidence threshold
   alone doesn't catch this. This is the failure I'd fix first in production:
   it's the one that embarrasses you in front of a customer.
4. **A French refund question retrieves the VPN doc** because "client"
   appears in both. Keyword retrieval has no idea what a client is.

I tried an IDF-weighted coverage gate for problem 3. It didn't discriminate
well enough and hurt real questions, so I removed it and kept the failure
documented instead. Tuning to your own eval set is how you lie to yourself.

## What I'd do next, in order

1. Multilingual embeddings + pgvector, same eval set, compare hit@1 per
   language. If Arabic doesn't move, the embedding model is wrong.
2. LLM answer generation constrained to cited documents, with a groundedness
   check on every answer before it ships.
3. Grow the eval set past 100 cases from real failure logs, especially
   dialect Arabic and code-switching.
4. A small dashboard: escalation rate, unanswered questions, per-language
   accuracy. The unanswered list is the product roadmap.

## Run it

```bash
python3 -m app.server        # http://localhost:8000
python3 -m evals.run_evals   # metrics + every failure
python3 -m unittest discover -s tests
```

Zero dependencies. Python 3.10+ standard library only.
