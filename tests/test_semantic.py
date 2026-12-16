import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.copilot import Copilot
from app.semantic import CharNgramIndex, WordCharIndex, LsaIndex, HybridIndex
from app.retrieval import TfidfIndex

INDEXES = [CharNgramIndex, WordCharIndex, lambda: LsaIndex(k=10),
           lambda: HybridIndex([(TfidfIndex(), 0.5), (CharNgramIndex(), 0.5)])]

class TestSemanticIndexes(unittest.TestCase):
    def test_same_interface_and_rbac_before_scoring(self):
        for make in INDEXES:
            idx = make()
            hits = idx.search("What are the salary bands for band 4?",
                              "employee", k=5)
            self.assertNotIn("salary-bands", [d.id for d, _ in hits])
            hits_ar = idx.search("ما هي حدود الرواتب؟", "employee", k=5)
            self.assertNotIn("salary-bands", [d.id for d, _ in hits_ar])

    def test_char_ngram_fixes_french_refund(self):
        # Baseline retrieved vpn-setup here ("client" matched both docs).
        top = CharNgramIndex().search(
            "Quel est le remboursement pour un retour client ?", "employee")[0]
        self.assertEqual(top[0].id, "refund-policy")

    def test_char_ngram_stock_question_below_threshold(self):
        # Baseline scored 0.276 and answered from the leave policy.
        bot = Copilot(index=CharNgramIndex())
        r = bot.ask("Stock price prediction for next year", "employee")
        self.assertTrue(r["escalated"])

    def test_lsa_without_xling_cannot_cross_languages(self):
        # No Arabic term co-occurs with English in the corpus, so an
        # Arabic question about an English-only doc scores exactly 0.
        idx = LsaIndex(k=10, expand=False)
        hits = idx.search("كيف أطالب بمصاريف السفر؟", "employee", k=23)
        self.assertEqual(dict((d.id, s) for d, s in hits)["expenses"], 0.0)

    def test_lsa_scores_are_inflated_vs_tfidf(self):
        # Documented behaviour: latent-space cosines run near 1 even for
        # out-of-scope questions, so thresholds do not transfer.
        top = LsaIndex(k=10).search("Stock price prediction for next year",
                                    "employee")[0]
        self.assertGreater(top[1], 0.9)

if __name__ == "__main__":
    unittest.main()
