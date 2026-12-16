"""Build log #2: TF-IDF baseline vs local semantic alternatives.
Run: python3 -m evals.compare_retrieval

Same 74 cases, same confidence threshold (0.18) for every index -
thresholds do not transfer between methods, and that is part of the
result, not a detail to tune away. Also measures the separate dialect
set (evals/dialect_cases.py) and the known failures from build log #1.
Writes evals/comparison_results.json. Local only, cost EUR 0."""
import json, os, statistics, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.copilot import Copilot
from app.retrieval import TfidfIndex
from app.semantic import (CharNgramIndex, WordCharIndex, LsaIndex,
                          HybridIndex, word_char_features)
from evals.cases import CASES
from evals.dialect_cases import DIALECT_CASES

KNOWN_FAILURES = [
    "Stock price prediction for next year",
    "How do I claim travel meal expenses?",
    "كيف أطالب بمصاريف السفر؟",
    "Quel est le remboursement pour un retour client ?",
]

def pct(n, d): return round(100 * n / d, 1) if d else None

def evaluate(name, index):
    bot = Copilot(index=index)
    rows = []
    for query, role, exp_doc, exp_action, lang in CASES:
        r = bot.ask(query, role)
        retrieved = r.get("retrieved", [])
        if exp_action.startswith("no_leak:"):
            ok = exp_action.split(":")[1] not in retrieved and \
                exp_action.split(":")[1] not in r["citations"]
            kind = "rbac"
        elif exp_action == "answer":
            ok, kind = r["citations"] == [exp_doc], "grounded_answer"
        else:
            ok, kind = r["action"] == exp_action, "action"
        rows.append({"query": query, "lang": lang, "kind": kind, "pass": ok,
                     "expected_doc": exp_doc, "expected_action": exp_action,
                     "got_action": r["action"], "citations": r["citations"],
                     "retrieved": retrieved, "confidence": r["confidence"]})
    ans = [r for r in rows if r["kind"] == "grounded_answer"]
    # retrieval-only, threshold-free: top-1 doc regardless of escalation
    hit1 = hit3 = 0
    by_lang_hit1 = {}
    for query, role, exp_doc, exp_action, lang in CASES:
        if exp_action != "answer":
            continue
        hits = [d.id for d, _ in index.search(query, role, k=3)]
        hit1 += hits[:1] == [exp_doc]
        hit3 += exp_doc in hits
        a, b = by_lang_hit1.get(lang, (0, 0))
        by_lang_hit1[lang] = (a + (hits[:1] == [exp_doc]), b + 1)
    dialect_hits, dialect_failures = 0, []
    for query, role, exp_doc in DIALECT_CASES:
        hits = [d.id for d, _ in index.search(query, role, k=3)]
        if hits[:1] == [exp_doc]:
            dialect_hits += 1
        else:
            dialect_failures.append({"query": query, "expected": exp_doc,
                                     "got": hits})
    lat = []
    for query, role, *_ in CASES:
        t0 = time.perf_counter()
        index.search(query, role, k=3)
        lat.append((time.perf_counter() - t0) * 1000)
    summary = {
        "index": name,
        "overall_pass_pct": pct(sum(r["pass"] for r in rows), len(rows)),
        "by_language_pass_pct": {
            l: pct(sum(r["pass"] for r in rows if r["lang"] == l),
                   sum(1 for r in rows if r["lang"] == l))
            for l in ("en", "ar", "fr")},
        "retrieval_hit_at_1_pct": pct(hit1, len(ans)),
        "retrieval_hit_at_3_pct": pct(hit3, len(ans)),
        "hit_at_1_by_language": {l: f"{a}/{b}" for l, (a, b)
                                 in sorted(by_lang_hit1.items())},
        "rbac_leaks": sum(1 for r in rows
                          if r["kind"] == "rbac" and not r["pass"]),
        "dialect_hit_at_1": f"{dialect_hits}/{len(DIALECT_CASES)}",
        "search_latency_p50_ms": round(statistics.median(lat), 3),
        "known_failures_top3": {
            q: [(d.id, s) for d, s in index.search(q, "employee", k=3)]
            for q in KNOWN_FAILURES},
        "failures": [r for r in rows if not r["pass"]],
        "dialect_failures": dialect_failures,
    }
    return summary

def main():
    tfidf = TfidfIndex()
    char = CharNgramIndex()
    variants = [
        ("tfidf (baseline)", tfidf),
        ("char-ngram tfidf", char),
        ("word+char tfidf", WordCharIndex()),
        ("hybrid tfidf+char 50/50", HybridIndex([(tfidf, 0.5), (char, 0.5)])),
        ("lsa k=6", LsaIndex(k=6)),
        ("lsa k=10", LsaIndex(k=10)),
        ("lsa k=15", LsaIndex(k=15)),
        ("lsa k=10, no xling map", LsaIndex(k=10, expand=False)),
        ("lsa word+char k=10", LsaIndex(k=10, features=word_char_features)),
    ]
    results = [evaluate(name, idx) for name, idx in variants]
    print(f"{'index':26} {'overall':>8} {'hit@1':>7} {'hit@3':>7} "
          f"{'en/ar/fr hit@1':>16} {'dialect':>8} {'leaks':>6} {'p50ms':>7}")
    for r in results:
        byl = "/".join(r["hit_at_1_by_language"][l] for l in ("en", "ar", "fr"))
        print(f"{r['index']:26} {r['overall_pass_pct']:>7}% "
              f"{r['retrieval_hit_at_1_pct']:>6}% {r['retrieval_hit_at_3_pct']:>6}% "
              f"{byl:>16} {r['dialect_hit_at_1']:>8} {r['rbac_leaks']:>6} "
              f"{r['search_latency_p50_ms']:>7}")
    for r in results:
        print(f"\n== {r['index']} ==")
        print("by-language pass:", r["by_language_pass_pct"])
        for q, top in r["known_failures_top3"].items():
            print(f"  known: {q!r} -> {top}")
        print(f"  failures ({len(r['failures'])}):")
        for f in r["failures"]:
            print(f"   - [{f['lang']}/{f['kind']}] {f['query']!r} "
                  f"expected doc={f['expected_doc']} action={f['expected_action']} "
                  f"got action={f['got_action']} citations={f['citations']} "
                  f"retrieved={f['retrieved']} conf={f['confidence']}")
        print(f"  dialect failures ({len(r['dialect_failures'])}):")
        for f in r["dialect_failures"]:
            print(f"   - {f['query']!r} expected {f['expected']} got {f['got']}")
    out = os.path.join(os.path.dirname(__file__), "comparison_results.json")
    with open(out, "w") as fh:
        json.dump(results, fh, indent=2, ensure_ascii=False)
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
