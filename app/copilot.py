"""Support/ops copilot: grounded answers, tools, human escalation.

Design rules that matter in a real deployment:
1. RBAC before retrieval (see retrieval.py).
2. Every answer cites its source doc; no citation, no answer.
3. Low confidence -> escalate to a human with context, don't guess.
4. Sensitive actions (password reset) never execute directly: they create a
   pending-approval request for a human.
5. PII in user input is redacted before logging.
"""
import re, time
from .retrieval import TfidfIndex, tokens

CONFIDENCE_THRESHOLD = 0.18
ORDERS = {"NW-1042": "in transit, arriving Thursday", "NW-2077": "delivered Tuesday",
          "NW-3310": "delayed at the Hamburg depot, new estimate Friday"}
_tickets, _approvals = [], []

def redact(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[email]", text)
    return re.sub(r"\+?\d[\d /-]{7,}\d", "[phone]", text)

def _intent(q: str):
    s = q.lower()
    if re.search(r"\bnw-\d+\b", s) or "where is my order" in s or "أين طلبي" in q or "où est ma commande" in s:
        return "check_order_status"
    if any(p in s for p in ["create a ticket","open a ticket","raise a ticket"]) or "افتح تذكرة" in q or "créer un ticket" in s or "ouvrir un ticket" in s:
        return "create_ticket"
    if any(p in s for p in ["reset my password","unlock my account"]) or "إعادة تعيين كلمة المرور" in q or "réinitialiser mon mot de passe" in s:
        return "reset_password"
    if any(p in s for p in ["furious","unacceptable","speak to a human","talk to a person","manager now"]) or "أريد التحدث مع إنسان" in q:
        return "escalate_to_human"
    return None

def _best_sentence(doc, query):
    qt = set(tokens(query, expand=True))
    sentences = re.split(r"(?<=[.!؟])\s+", doc.body)
    return max(sentences, key=lambda s: len(qt & set(tokens(s))))

class Copilot:
    def __init__(self, index=None, threshold=CONFIDENCE_THRESHOLD):
        # index: any object with search(query, role, k) -> [(doc, score)]
        # and an idf dict. Default keeps build-log-1 behaviour exactly.
        self.index = index or TfidfIndex()
        self.threshold = threshold

    def ask(self, query: str, role: str = "employee") -> dict:
        t0 = time.perf_counter()
        intent = _intent(query)
        result = {"query_redacted": redact(query), "role": role, "action": intent,
                  "answer": None, "citations": [], "confidence": None, "escalated": False}
        if intent == "check_order_status":
            m = re.search(r"NW-\d+", query.upper())
            oid = m.group(0) if m else None
            result["answer"] = (f"Order {oid} is {ORDERS[oid]}." if oid in ORDERS
                                else "I need an order number like NW-1042 to check the status.")
        elif intent == "create_ticket":
            tid = f"T-{1000 + len(_tickets)}"
            _tickets.append({"id": tid, "summary": redact(query), "role": role})
            result["answer"] = f"Ticket {tid} created. Support replies within one working day."
        elif intent == "reset_password":
            aid = f"A-{500 + len(_approvals)}"
            _approvals.append({"id": aid, "type": "password_reset", "role": role})
            result.update(answer=f"Password resets need human approval. Request {aid} is pending; IT will verify your identity first.",
                          escalated=True)
        elif intent == "escalate_to_human":
            result.update(answer="Connecting you to a human agent with this conversation attached.", escalated=True)
        else:
            hits = self.index.search(query, role, k=3)
            top_doc, top_score = hits[0]
            result["confidence"] = top_score
            result["retrieved"] = [d.id for d, _ in hits]
            # IDF-weighted coverage: matching only common words ("next year")
            # must not count as knowing the answer.
            from .retrieval import XLING_N
            doc_toks = set(tokens(top_doc.title + " " + top_doc.body))
            qt = set(tokens(query))
            def matched(t):
                return t in doc_toks or any(x in doc_toks for x in XLING_N.get(t, [])) or \
                    (len(t) > 3 and t[0] in "بل" and any(x in doc_toks for x in XLING_N.get(t[1:], [])))
            w = {t: self.index.idf.get(t, 2.0) for t in qt}
            coverage = sum(v for t, v in w.items() if matched(t)) / max(sum(w.values()), 0.01)
            result["coverage"] = round(coverage, 3)
            if top_score < self.threshold:
                result.update(answer="I don't have a reliable answer for that. Escalating to a human with your question attached.",
                              escalated=True, action="escalate_to_human")
            else:
                result.update(answer=f"{_best_sentence(top_doc, query)} [{top_doc.id}]",
                              citations=[top_doc.id], action="answer")
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result
