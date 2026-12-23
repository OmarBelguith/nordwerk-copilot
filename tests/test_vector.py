"""v2 vector index. Skipped unless the optional deps are installed:
pip install "qdrant-client[fastembed]" (downloads a ~470 MB model on first run)."""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import fastembed, qdrant_client  # noqa: F401
    HAVE = True
except ImportError:
    HAVE = False


@unittest.skipUnless(HAVE, "optional v2 dependencies not installed")
class VectorIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app.semantic import CharNgramIndex
        from app.vector import RrfIndex, VectorIndex
        cls.dense = VectorIndex("minilm")
        cls.hybrid = RrfIndex(CharNgramIndex(), cls.dense)

    def test_rbac_filter_inside_vector_query(self):
        from app.corpus import DOCS
        hidden = {d.id for d in DOCS if "employee" not in d.roles}
        self.assertTrue(hidden)
        for q in ("salary bands for managers", "سلم الرواتب", "grille salariale"):
            for idx in (self.dense, self.hybrid):
                got = {d.id for d, _ in idx.search(q, "employee", k=10)}
                self.assertFalse(got & hidden, (q, got & hidden))

    def test_cross_lingual_without_keyword_map(self):
        hits = [d.id for d, _ in self.dense.search("Quel est le remboursement pour un retour client ?", "employee", k=3)]
        self.assertTrue(any(h.startswith("refund-policy") for h in hits), hits)

    def test_interface_matches_v1(self):
        res = self.hybrid.search("How many vacation days do I get?", "employee", k=3)
        self.assertEqual(len(res), 3)
        self.assertTrue(all(isinstance(s, float) for _, s in res))
        self.assertTrue(hasattr(self.hybrid, "idf"))


if __name__ == "__main__":
    unittest.main()
