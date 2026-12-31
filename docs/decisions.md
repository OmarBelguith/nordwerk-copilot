# Design decisions, and what I'd say if challenged

`architecture.md` says what the system does. This file says why, what I
rejected, what it costs, and what would make me change my mind.

## 1. Access control before retrieval
- **Chose:** the role filter runs before scoring. In v2 it's a filter inside the Qdrant query, so a forbidden document is never a candidate (`app/retrieval.py`, `app/vector.py`).
- **Rejected:** filtering the answer after generation. It leaks through paraphrase, and "I can't share that" confirms the document exists.
- **Trade-off:** each document's roles must be right at ingest. A wrongly tagged document is invisible or exposed, and no later layer catches it.
- **Proof:** 0 leaks in 7 attempts for every index tried, including asking in Arabic and French.
- **Change if:** permissions vary per paragraph. Then the roles go on chunks, not on documents.

## 2. Extractive answers before an LLM
- **Chose:** answer with the best sentence from the cited document.
- **Rejected:** LLM generation in v1. Groundedness couldn't be measured yet, and a fluent wrong answer is worse than a visibly wrong sentence.
- **Trade-off:** the answers read stiffly and can't combine two documents.
- **Change if:** users need multi-document answers. Then add an LLM rewrite limited to the retrieved documents, plus a groundedness check on every answer.

## 3. Escalation is a feature with a metric
- **Chose:** below a confidence threshold, hand the question to a person. Escalation is scored like any answer (90% correct in v1).
- **Rejected:** always answering. "Stock price prediction" answered from the leave policy was the failure that would embarrass us in front of a customer.
- **Trade-off:** a threshold is a blunt tool. Each retrieval method needs its own (0.18 for TF-IDF, about 0.78 for e5 cosine).

## 4. How thresholds are picked
- **Chose:** leave-one-out. Each case is judged with the threshold that does best on the other 73 (`evals/compare_v2.py`).
- **Rejected:** reusing 0.18 across methods (every dense index then answers everything) and tuning on all 74 (no case would be unseen).
- **Change if:** the eval set grows. Then use a separate calibration set.

## 5. Retrieval: hybrid, and the model matters more than the word "embeddings"
- **Chose:** reciprocal rank fusion of char n-grams and e5-large, with no fitted weights (standard k=60, top 10 from each side). Result: hit@1 47/47, dialect 13/16.
- **Rejected:** LSA on our own corpus (on 23 documents it compresses away the words that matter) and MiniLM alone (it lost to TF-IDF, 87.2%).
- **Trade-off:** a 470 MB model download, and a query embedding takes tens of milliseconds on CPU. I picked the best of six variants on the same set, so the dialect number is the honest one.
- **Change if:** a harder eval set shows the hybrid's 47/47 was a ceiling effect.

## 6. Local and free, on purpose
- **Chose:** no API keys, so v1 is stdlib only and v2 uses a local ONNX model and Qdrant in local mode.
- **Why:** a customer with HR documents asks where data goes before anything else. "Nowhere" ends that conversation.
- **Trade-off:** no frontier-model quality, and the hardware is the customer's problem.
- **Change if:** the customer accepts a vendor with a data processing agreement and the eval shows a quality gap worth paying for.

## 7. Keyword intent routing for tools
- **Chose:** regex and phrase lists for order status, tickets, password reset and "human please". Password reset only ever creates an approval request.
- **Rejected:** letting a model choose tools. With four actions, routing in code is testable and can't be talked into a reset.
- **Trade-off:** it misses phrasings nobody thought of. Those fall through to retrieval and escalation, never to an action.
- **Change if:** there are more than about ten actions, or the misses show up in the logs. Then use model routing behind the same approval gate.

## 8. Evals as the spec
- **Chose:** 74 labelled cases in three languages, plus 16 dialect cases kept separate. Every failure is listed in the README, not just the score.
- **Rejected:** tuning keywords to fix known failures. "Travel meal expenses" stayed failing until a method fixed it without special-casing.
- **Trade-off:** I wrote the cases and the system, so the set shares my blind spots. Next: cases from real users' logs.
