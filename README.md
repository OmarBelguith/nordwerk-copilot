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

## Build log #2: I tried "embeddings" locally. The boring option won.

Next step was supposed to be embeddings. Before downloading a pretrained
model, I implemented the two semantic methods you can run locally for free
on your own corpus — character n-gram TF-IDF and LSA (truncated SVD of the
term-doc matrix, stdlib only) — behind the same `search(query, role)`
interface, and ran the same 74 cases with the same confidence threshold.
Run it yourself: `python3 -m evals.compare_retrieval`

| Index | Overall | hit@1 | Dialect set* | EN / AR / FR pass |
|---|---|---|---|---|
| TF-IDF (baseline) | 94.6% | 93.6% | 9/16 | 95.8 / 93.3 / 90.9 |
| Char n-gram TF-IDF | **95.9%** | **97.9%** | **10/16** | 97.9 / 93.3 / 90.9 |
| Word+char TF-IDF | 95.9% | 97.9% | 9/16 | 97.9 / 93.3 / 90.9 |
| Hybrid TF-IDF+char | 94.6% | 95.7% | 10/16 | 95.8 / 93.3 / 90.9 |
| LSA k=10 | 83.8% | 80.9% | 8/16 | 89.6 / **66.7** / 81.8 |
| LSA k=15 | 87.8% | 87.2% | 7/16 | 91.7 / 80.0 / 81.8 |
| LSA k=10, no keyword map | 82.4% | 78.7% | 5/16 | 89.6 / 66.7 / 81.8 |

*16 new dialect/code-switching Arabic cases (`evals/dialect_cases.py`),
kept separate from the original 74 so the numbers stay comparable.
RBAC leakage stayed 0 for every index — access control is upstream of
retrieval, so swapping the index can't break it. That was the design bet,
and it held.

What I learned:

- **LSA on 23 documents is not embeddings, it's compression.** It throws
  away the rare terms that tell one policy from another. Arabic collapsed
  hardest (hit@1 4/9): with only three Arabic docs, the latent dimensions
  merge them, so sick-leave beats annual-leave for every leave question.
  Worse, its scores are inflated — "stock price prediction" scores 0.96,
  so the confidence threshold that protects the baseline is meaningless.
  And without the keyword map, Arabic questions about English-only docs
  score exactly 0. LSA can't invent cross-lingual knowledge it never saw.
  A pretrained multilingual model is a different thing entirely; that's
  still the next comparison, and now I know what it has to beat.
- **Character n-grams are morphology, not semantics, and they won anyway.**
  They fixed the English travel-expenses case and the French refund case,
  and the stock-price question dropped below the escalation threshold
  (0.28 → 0.15), so it escalates instead of answering from the leave
  policy. They did not fix the Arabic travel-expenses case — nobody did —
  and they introduced a new failure: "book me a flight to Paris" now
  scores high enough to answer from the travel policy. Every fix moves
  the failure somewhere else. The eval set is how you find out where.
- **Dialect is the real gap.** Best index gets 10/16. Egyptian salary
  wording, Tunisian laptop and work-from-home phrasing fail everywhere.
  No retrieval trick fixes vocabulary the corpus and keyword map don't
  contain; that needs dialect-aware expansion or a model that actually
  knows Arabic dialects, measured on cases like these.


## Build log #3: a real multilingual model in a vector DB, still EUR 0

Build log 2 ended with "a pretrained multilingual model is the next
comparison". Here it is. The models are free and run locally on CPU
(fastembed, ONNX), and the vectors live in Qdrant. The role is a filter
**inside** the vector query, so HR-only documents are still never scored.
Run it yourself: `pip install "qdrant-client[fastembed]" && python3 -m evals.compare_v2`

| Index | hit@1 | EN / AR / FR hit@1 | Dialect* | Pass, leave-one-out threshold | p50 search |
|---|---|---|---|---|---|
| TF-IDF (v1 baseline) | 93.6% | 30/31 · 8/9 · 6/7 | 9/16 | 93.2% | 0.3 ms |
| Char n-gram TF-IDF (build log 2) | 97.9% | 31/31 · 8/9 · 7/7 | 10/16 | 94.6% | 0.3 ms |
| MiniLM multilingual, dense | 87.2% | 28/31 · 8/9 · 5/7 | 8/16 | 87.8% | 0.4 ms |
| e5-large multilingual, dense | 95.7% | 31/31 · 8/9 · 6/7 | 10/16 | 97.3% | 0.6 ms |
| e5-large + keyword map | 100% | 31/31 · 9/9 · 7/7 | 11/16 | 100% | 0.8 ms |
| **Hybrid: char n-gram + e5-large, RRF** | **100%** | 31/31 · 9/9 · 7/7 | **13/16** | **100%** | 1.0 ms |

Which questions each column covers:

- **hit@1**: the 47 of the 74 cases that should be answered from a document
  (the rest are tools, escalations and access-control probes). Is the right
  document ranked first? No threshold is involved.
- **Dialect**: a separate set of 16 dialect and code-switching questions
  (`evals/dialect_cases.py`), never used for any choice below. This is the
  closest thing to a held-out number here.
- **Pass**: all 74 cases (answers, tools, escalations, access control), with
  each index's escalation threshold picked leave-one-out on the other 73.

What was and wasn't tuned: RRF has no fitted weights. It uses the standard
constant k=60 and the top 10 from each side, set before the first run. I ran
these six variants once and changed nothing afterwards. Picking the best of six on the
same 74 cases is still a selection on the test set, so trust the dialect
column more than the 100%.

Latency is search only, with the query embedding cached after first use; a
cold query embedding on CPU takes tens of milliseconds.

What I learned:

- **The model matters more than "embeddings vs keywords".** The small
  MiniLM model lost to plain TF-IDF. e5-large beat it. "We added embeddings"
  says nothing until you name the model and show the per-language numbers.
- **Hybrid won, the way the theory says it should.** Character n-grams catch
  exact terms and word forms, and the dense model catches meaning across
  languages. Fused by rank, they fixed all four known failures from build
  log 1. Dialect went from 9/16 to 13/16. The remaining misses are Tunisian
  and Egyptian phrasings ("مرتبي هيتصرف", "نخدم من الدار").
- **Thresholds don't transfer, so pick them fairly.** At the v1 threshold
  (0.18), every dense index answers everything, because cosine scores sit
  around 0.75–0.9. I picked each index's threshold leave-one-out: each case is
  scored with the threshold that does best on the other 73. "Stock price
  prediction" now scores 0.77 with e5-large, below the chosen 0.78, so it
  escalates.
- **Caveat:** 100% hit@1 on the 47 answerable cases means the set is now too
  easy for this index, not that retrieval is solved. The next step is more and harder cases,
  especially dialect, before any new model.

## What I'd do next, in order

1. ~~A pretrained multilingual embedding model, compared per language~~
   Done in build log 3: hybrid RRF, hit@1 47/47, separate dialect set 13/16. Next is a
   harder eval set (more dialect, near-duplicate policies) and a separate
   threshold-calibration set.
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
python3 -m evals.compare_retrieval  # build log #2 comparison
pip install "qdrant-client[fastembed]" && python3 -m evals.compare_v2   # build log #3
python3 -m unittest discover -s tests
```

v1 has zero dependencies (Python 3.10+ standard library). v2 (`app/vector.py`) adds
`qdrant-client[fastembed]` and a one-time model download; there is still no API key or per-query cost.
