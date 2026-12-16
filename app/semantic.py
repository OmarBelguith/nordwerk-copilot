"""Local semantic-retrieval alternatives. No paid APIs, stdlib only.

Build log #2 question: does "embeddings" beat the TF-IDF baseline here?
Two genuinely local methods, same interface as TfidfIndex
(search(query, role, k) -> [(doc, score)], RBAC before scoring):

1. CharNgramIndex / WordCharIndex - TF-IDF over character 3-5 grams
   (word-boundary padded). This is morphology, not semantics: it matches
   "remboursement"/"refund"-style partial overlaps and Arabic word forms
   that whole-token matching misses. It cannot know synonyms.
2. LsaIndex - latent semantic analysis: truncated SVD of the term-doc
   matrix (k dimensions), query folded in. This is what "embeddings
   trained on your own corpus" actually means at this scale. With 23
   documents it mostly compresses away the rare terms that discriminate
   one policy from another - the eval numbers in
   evals/compare_retrieval.py show exactly that. It is NOT a pretrained
   multilingual embedding model; that is the next comparison, and it
   needs a model download decision (size/licence), not code.

Both keep the hand-built cross-lingual keyword map (XLING) as query
expansion, same as the baseline, so the comparison isolates the
retrieval method. LsaIndex(expand=False) shows what happens without it:
Arabic questions about English-only docs score exactly 0, because no
Arabic term ever co-occurs with an English one in this corpus. LSA
cannot invent cross-lingual knowledge it never saw.
"""
import math
from collections import Counter
from .corpus import DOCS
from .retrieval import tokens, XLING_N


def _expand_text(query: str) -> str:
    """Append XLING English terms so feature extraction sees them too."""
    extra = []
    for t in tokens(query):
        extra += XLING_N.get(t, [])
        if len(t) > 3 and t[0] in "بل":
            extra += XLING_N.get(t[1:], [])
    return query + " " + " ".join(extra)


def char_features(text: str) -> list:
    out = []
    for t in tokens(text):
        s = f"#{t}#"
        for n in (3, 4, 5):
            for i in range(len(s) - n + 1):
                out.append("c:" + s[i:i + n])
    return out


def word_features(text: str) -> list:
    return tokens(text)


def word_char_features(text: str) -> list:
    return tokens(text) + char_features(text)


class _SparseIndex:
    """TF-IDF cosine over arbitrary features; RBAC before scoring."""
    features = staticmethod(word_features)

    def __init__(self, docs=DOCS, expand: bool = True):
        self.docs = docs
        self.expand = expand
        self.tf = {d.id: Counter(self.features(d.title + " " + d.title + " " + d.body))
                   for d in docs}
        df = Counter()
        for c in self.tf.values():
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self._doc_vec = {d.id: self._vec(self.tf[d.id]) for d in docs}
        self._doc_norm = {i: math.sqrt(sum(v * v for v in vec.values())) or 1.0
                          for i, vec in self._doc_vec.items()}

    def _vec(self, counter):
        return {t: (1 + math.log(c)) * self.idf.get(t, 1.0)
                for t, c in counter.items()}

    def search(self, query: str, role: str, k: int = 3):
        text = _expand_text(query) if self.expand else query
        q = self._vec(Counter(self.features(text)))
        qn = math.sqrt(sum(v * v for v in q.values())) or 1.0
        scored = []
        for d in self.docs:
            if role not in d.roles:
                continue
            dv = self._doc_vec[d.id]
            score = sum(q[t] * dv.get(t, 0.0) for t in q) / (qn * self._doc_norm[d.id])
            if any("\u0600" <= c <= "\u06ff" for c in query) and d.lang == "ar":
                score *= 1.2  # same-language boost, identical to baseline
            scored.append((d, round(score, 4)))
        return sorted(scored, key=lambda x: -x[1])[:k]


class CharNgramIndex(_SparseIndex):
    features = staticmethod(char_features)


class WordCharIndex(_SparseIndex):
    features = staticmethod(word_char_features)


def _jacobi_eigh(matrix, sweeps=100, tol=1e-12):
    """Eigendecomposition of a small symmetric matrix, stdlib only.
    Returns (eigenvalues, eigenvectors-as-columns) unsorted."""
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < tol:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for i in range(n):
                    aip, aiq = a[i][p], a[i][q]
                    a[i][p] = c * aip - s * aiq
                    a[i][q] = s * aip + c * aiq
                for i in range(n):
                    api, aqi = a[p][i], a[q][i]
                    a[p][i] = c * api - s * aqi
                    a[q][i] = s * api + c * aqi
                for i in range(n):
                    vip, viq = v[i][p], v[i][q]
                    v[i][p] = c * vip - s * viq
                    v[i][q] = s * vip + c * viq
    return [a[i][i] for i in range(n)], v


class LsaIndex:
    """Truncated-SVD (latent semantic) retrieval over word TF-IDF.

    Doc coordinates: Sigma * V^T. Query fold-in: q^T U Sigma^-1.
    Scores are cosines in the latent space - note they run far higher
    than TF-IDF cosines (everything looks similar in 10 dimensions),
    so a confidence threshold tuned for TF-IDF does not transfer.
    """

    def __init__(self, docs=DOCS, k: int = 10, expand: bool = True,
                 features=word_features):
        self.docs = docs
        self.k = k
        self.expand = expand
        self.features = features
        counters = [Counter(features(d.title + " " + d.title + " " + d.body))
                    for d in docs]
        df = Counter()
        for c in counters:
            df.update(c.keys())
        self.vocab = sorted(df)
        vi = {t: i for i, t in enumerate(self.vocab)}
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (df[t] + 1)) + 1 for t in self.vocab}
        # A: terms x docs, TF-IDF weighted (same weighting as baseline)
        A = [[0.0] * n for _ in self.vocab]
        for j, c in enumerate(counters):
            for t, cnt in c.items():
                A[vi[t]][j] = (1 + math.log(cnt)) * self.idf[t]
        # Eigendecompose A^T A (docs x docs, small) -> V and Sigma^2
        ata = [[sum(A[t][i] * A[t][j] for t in range(len(self.vocab)))
                for j in range(n)] for i in range(n)]
        evals, evecs = _jacobi_eigh(ata)
        order = sorted(range(n), key=lambda i: -evals[i])[:k]
        self.sigma = [math.sqrt(max(evals[i], 0.0)) or 1e-9 for i in order]
        # V_k: docs x k ; doc coords = Sigma * V^T per doc
        self._doc_vec = []
        for j in range(n):
            self._doc_vec.append([self.sigma[m] * evecs[j][order[m]]
                                  for m in range(k)])
        # U_k = A V_k Sigma^-1 : terms x k, for query fold-in
        self._U = []
        for t in range(len(self.vocab)):
            row = []
            for m in range(k):
                row.append(sum(A[t][j] * evecs[j][order[m]] for j in range(n))
                           / self.sigma[m])
            self._U.append(row)
        self._vi = vi

    def search(self, query: str, role: str, k: int = 3):
        text = _expand_text(query) if self.expand else query
        c = Counter(self.features(text))
        q = [0.0] * len(self.vocab)
        for t, cnt in c.items():
            if t in self._vi:
                q[self._vi[t]] = (1 + math.log(cnt)) * self.idf[t]
        qv = [sum(q[t] * self._U[t][m] for t in range(len(q)) if q[t])
              / self.sigma[m] for m in range(self.k)]
        qn = math.sqrt(sum(v * v for v in qv)) or 1.0
        scored = []
        for j, d in enumerate(self.docs):
            if role not in d.roles:
                continue
            dv = self._doc_vec[j]
            dn = math.sqrt(sum(v * v for v in dv)) or 1.0
            score = sum(a * b for a, b in zip(qv, dv)) / (qn * dn) \
                if any(qv) else 0.0
            if any("\u0600" <= ch <= "\u06ff" for ch in query) and d.lang == "ar":
                score *= 1.2
            scored.append((d, round(score, 4)))
        return sorted(scored, key=lambda x: -x[1])[:k]


class HybridIndex:
    """Weighted score fusion of indexes sharing the search interface."""

    def __init__(self, parts):
        self.parts = parts  # [(index, weight), ...]
        self.idf = parts[0][0].idf

    def search(self, query: str, role: str, k: int = 3):
        scores = {}
        for idx, w in self.parts:
            for d, s in idx.search(query, role, k=len(idx.docs)):
                scores[d] = scores.get(d, 0.0) + w * s
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [(d, round(s, 4)) for d, s in ranked]
