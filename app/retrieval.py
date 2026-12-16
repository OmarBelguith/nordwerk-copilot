"""Local TF-IDF retrieval. No paid APIs.

Where the production version plugs in:
- Embeddings: replace TfidfIndex.search with a vector store (pgvector) using
  multilingual embeddings; the interface (query, role) -> [(doc, score)] stays.
- LLM generation: copilot.answer() currently extracts the best sentence and
  cites it. An LLM would rewrite from the same retrieved, role-filtered docs,
  with the citation requirement kept as a hard constraint.
The cross-lingual keyword map below is the honest baseline: it works for
known vocabulary and fails on everything else. The eval set measures that.
"""
import math, re, unicodedata
from collections import Counter
from .corpus import DOCS

STOP = set("the a an and or to of in is are i my me how do does can what when where for with on at if you your it this that "
           "le la les de des du un une et est je tu il nous vous mon ma mes comment quand où pour avec dans sur "
           "في من إلى على أن ما كيف متى أين هل أنا هو هي نحن مع عند بعد قبل".split())

# Small hand-built cross-lingual map: AR/FR keyword -> EN terms used in docs.
XLING = {
 "إجازة":["leave"], "اجازة":["leave"], "راتب":["salary","payroll"], "رواتب":["salary"],
 "مصاريف":["expenses"], "استرداد":["refund"], "إرجاع":["return","refund"],
 "كلمة":["password"], "المرور":["password"], "مريض":["sick"], "مرضية":["sick"],
 "طبيب":["doctor"], "شحن":["shipping"], "توصيل":["delivery"], "طلب":["order"],
 "شهر":["month"],"دفع":["payroll","pay"],"سفر":["travel"],"حدود":["bands","ranges"],
 "congés":["leave"], "conge":["leave"], "salaire":["salary"], "frais":["expenses"],
 "remboursement":["refund"], "mot":["password"], "passe":["password"],
 "malade":["sick"], "livraison":["delivery","shipping"], "commande":["order"],
 "ordinateur":["laptop"], "voyage":["travel"], "télétravail":["remote","work"],
}

def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))  # accents + Arabic diacritics
    text = text.replace("إ","ا").replace("أ","ا").replace("آ","ا").replace("ى","ي").replace("ة","ه")
    return text

XLING_N = {}  # filled after normalize() is defined below

def _strip_ar_prefix(t: str) -> str:
    for p in ("وال", "بال", "ال"):
        if t.startswith(p) and len(t) > len(p) + 2:
            return t[len(p):]
    return t

def tokens(text: str, expand: bool = False) -> list:
    raw = re.findall(r"[^\W_]+", normalize(text), flags=re.UNICODE)
    out = [_strip_ar_prefix(t) for t in raw if t not in STOP and len(t) > 1]
    if expand:
        for t in list(out):
            out += XLING_N.get(t, [])
            if len(t) > 3 and t[0] in "بل":
                out += XLING_N.get(t[1:], [])
    return out

XLING_N.update({normalize(k): v for k, v in XLING.items()})
XLING_N.update({_strip_ar_prefix(normalize(k)): v for k, v in XLING.items()})

class TfidfIndex:
    def __init__(self, docs=DOCS):
        self.docs = docs
        self.tf = {d.id: Counter(tokens(d.title + " " + d.title + " " + d.body)) for d in docs}
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

    def _vec(self, counter):
        return {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in counter.items()}

    def search(self, query: str, role: str, k: int = 3):
        """Role filter applied before scoring: forbidden docs are never scored."""
        q = self._vec(Counter(tokens(query, expand=True)))
        qn = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scored = []
        for d in self.docs:
            if role not in d.roles:
                continue
            dv = self._vec(self.tf[d.id])
            dn = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            score = sum(q[t] * dv.get(t, 0.0) for t in q) / (qn * dn)
            if any("\u0600" <= c <= "\u06ff" for c in query) and d.lang == "ar":
                score *= 1.2  # same-language boost: users expect answers in their language
            scored.append((d, round(score, 4)))
        return sorted(scored, key=lambda x: -x[1])[:k]
