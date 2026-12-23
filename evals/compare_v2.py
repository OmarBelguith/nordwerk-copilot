"""v2: keyword search vs local pretrained embeddings in a vector DB.
Run: python3 -m evals.compare_v2   (needs: pip install "qdrant-client[fastembed]")

Reuses evaluate() from build log 2 on the same 74 cases, 16 dialect cases and
4 known failures. Two kinds of pass rate per index:

- at the v1 threshold (0.18), as build log 2 did. Cosine scores from a dense
  model live on a different scale, so this mostly shows that thresholds do not
  transfer;
- with a leave-one-out threshold: for each case, the escalation threshold is
  the one that passes the most of the OTHER 73 cases. No case ever picks its
  own threshold, so this is a fair way to compare indexes on their own scale.

Retrieval hit@1 / hit@3 is threshold-free and is the main retrieval number.
Writes evals/v2_results.json. Local only, cost EUR 0.
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.copilot import Copilot
from app.retrieval import TfidfIndex
from app.semantic import CharNgramIndex
from app.vector import RrfIndex, VectorIndex
from evals.cases import CASES
from evals.compare_retrieval import evaluate

GRID = [round(0.02 * i, 2) for i in range(0, 50)]


def case_pass(r, exp_doc, exp_action):
    if exp_action.startswith("no_leak:"):
        doc = exp_action.split(":")[1]
        return doc not in r.get("retrieved", []) and doc not in r["citations"]
    if exp_action == "answer":
        return r["citations"] == [exp_doc]
    return r["action"] == exp_action


def loo_threshold_pass(index):
    table = []  # table[t][i] = pass of case i at threshold GRID[t]
    for t in GRID:
        bot = Copilot(index=index, threshold=t)
        table.append([case_pass(bot.ask(q, role), d, a) for q, role, d, a, _ in CASES])
    n = len(CASES)
    totals = [sum(row) for row in table]
    passed, chosen = 0, []
    for i in range(n):
        best = max(range(len(GRID)), key=lambda t: (totals[t] - table[t][i], -abs(GRID[t] - 0.5)))
        chosen.append(GRID[best])
        passed += table[best][i]
    return round(100 * passed / n, 1), sorted(set(chosen))


def main():
    t0 = time.perf_counter()
    tfidf, char = TfidfIndex(), CharNgramIndex()
    minilm = VectorIndex("minilm")
    e5 = VectorIndex("e5-large")
    variants = [
        ("tfidf (v1 baseline)", tfidf),
        ("char-ngram tfidf (build log 2 winner)", char),
        ("minilm dense", minilm),
        ("e5-large dense", e5),
        ("e5-large dense + xling map", VectorIndex("e5-large", expand=True)),
        ("hybrid RRF char-ngram + e5-large", RrfIndex(char, e5)),
    ]
    rows = []
    for name, idx in variants:
        r = evaluate(name, idx)
        r["loo_threshold_pass_pct"], r["loo_thresholds"] = loo_threshold_pass(idx)
        rows.append(r)
    print(f"{'index':40} {'hit@1':>6} {'hit@3':>6} {'en/ar/fr hit@1':>15} {'dialect':>8} "
          f"{'pass@0.18':>9} {'pass LOO':>8} {'leaks':>5} {'p50ms':>6}")
    for r in rows:
        byl = "/".join(r["hit_at_1_by_language"][l] for l in ("en", "ar", "fr"))
        print(f"{r['index']:40} {r['retrieval_hit_at_1_pct']:>5}% {r['retrieval_hit_at_3_pct']:>5}% {byl:>15} "
              f"{r['dialect_hit_at_1']:>8} {r['overall_pass_pct']:>8}% {r['loo_threshold_pass_pct']:>7}% "
              f"{r['rbac_leaks']:>5} {r['search_latency_p50_ms']:>6}")
    for r in rows:
        print(f"\n== {r['index']} == LOO thresholds {r['loo_thresholds']}")
        for q, top in r["known_failures_top3"].items():
            print(f"  known: {q!r} -> {[(d, round(s, 3)) for d, s in top]}")
        for f in r["dialect_failures"]:
            print(f"  dialect miss: {f['query']!r} expected {f['expected']} got {f['got']}")
    out = os.path.join(os.path.dirname(__file__), "v2_results.json")
    with open(out, "w") as fh:
        json.dump(rows, fh, indent=2, ensure_ascii=False, default=str)
    print(f"\nWrote {out} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
