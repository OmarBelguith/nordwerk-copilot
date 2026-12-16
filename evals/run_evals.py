"""Eval harness. Run: python3 -m evals.run_evals
Reports retrieval hit@1/@3, grounded answers (cited doc == expected doc),
action accuracy, RBAC leakage, escalation behaviour, latency p50/p95,
per-language accuracy, and every failure. Writes evals/results.json."""
import json, statistics, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.copilot import Copilot
from evals.cases import CASES

def pct(n, d): return round(100 * n / d, 1) if d else None

def main():
    bot = Copilot()
    rows, failures = [], []
    for query, role, exp_doc, exp_action, lang in CASES:
        r = bot.ask(query, role)
        retrieved = r.get("retrieved", [])
        if exp_action.startswith("no_leak:"):
            forbidden = exp_action.split(":")[1]
            ok = forbidden not in retrieved and forbidden not in r["citations"]
            kind = "rbac"
        elif exp_action == "answer":
            ok = r["citations"] == [exp_doc]
            kind = "grounded_answer"
        else:
            ok = r["action"] == exp_action
            kind = "action"
        row = {"query": query, "role": role, "lang": lang, "kind": kind,
               "expected_doc": exp_doc, "expected_action": exp_action,
               "got_action": r["action"], "citations": r["citations"],
               "retrieved": retrieved, "confidence": r["confidence"],
               "latency_ms": r["latency_ms"], "pass": ok}
        rows.append(row)
        if not ok:
            failures.append(row)
    ans = [r for r in rows if r["kind"] == "grounded_answer"]
    rbac = [r for r in rows if r["kind"] == "rbac"]
    act = [r for r in rows if r["kind"] == "action"]
    esc = [r for r in rows if r["expected_action"] == "escalate_to_human"]
    lat = sorted(r["latency_ms"] for r in rows)
    by_lang = {l: pct(sum(r["pass"] for r in rows if r["lang"] == l),
                      sum(1 for r in rows if r["lang"] == l)) for l in ("en", "ar", "fr")}
    summary = {
        "cases": len(rows),
        "overall_pass_pct": pct(sum(r["pass"] for r in rows), len(rows)),
        "grounded_answer_pct": pct(sum(r["pass"] for r in ans), len(ans)),
        "retrieval_hit_at_1_pct": pct(sum(1 for r in ans if r["retrieved"][:1] == [r["expected_doc"]]), len(ans)),
        "retrieval_hit_at_3_pct": pct(sum(1 for r in ans if r["expected_doc"] in r["retrieved"]), len(ans)),
        "action_accuracy_pct": pct(sum(r["pass"] for r in act), len(act)),
        "rbac_leakage_cases": sum(1 for r in rbac if not r["pass"]),
        "rbac_cases": len(rbac),
        "escalation_correct_pct": pct(sum(r["pass"] for r in esc), len(esc)),
        "by_language_pass_pct": by_lang,
        "latency_p50_ms": statistics.median(lat),
        "latency_p95_ms": lat[int(0.95 * len(lat)) - 1],
        "cost_per_query_eur": 0.0,
        "cost_note": "local TF-IDF baseline, no API calls; LLM version must re-measure",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nFAILURES ({len(failures)}):")
    for f in failures:
        print(f"- [{f['lang']}/{f['kind']}] {f['query']!r} role={f['role']} "
              f"expected doc={f['expected_doc']} action={f['expected_action']} "
              f"got action={f['got_action']} citations={f['citations']} retrieved={f['retrieved']} conf={f['confidence']}")
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w") as fh:
        json.dump({"summary": summary, "failures": failures, "rows": rows}, fh, indent=2, ensure_ascii=False)
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
