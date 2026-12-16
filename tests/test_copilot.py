import unittest
from app.copilot import Copilot, redact

class TestCopilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.bot = Copilot()

    def test_grounded_answer_cites_source(self):
        r = self.bot.ask("How many days of annual leave do I get?")
        self.assertEqual(r["citations"], ["leave-policy"])

    def test_rbac_never_retrieves_restricted_doc(self):
        r = self.bot.ask("What are the salary bands for band 4?", role="employee")
        self.assertNotIn("salary-bands", r.get("retrieved", []))
        self.assertNotIn("salary-bands", r["citations"])

    def test_hr_can_see_salary_bands(self):
        r = self.bot.ask("What are the salary bands for band 4?", role="hr")
        self.assertEqual(r["citations"], ["salary-bands"])

    def test_arabic_query_arabic_answer(self):
        r = self.bot.ask("كم يوم إجازة سنوية أحصل عليه؟")
        self.assertEqual(r["citations"], ["leave-policy-ar"])

    def test_out_of_scope_escalates(self):
        r = self.bot.ask("What is the weather in Hamburg tomorrow?")
        self.assertTrue(r["escalated"])

    def test_password_reset_needs_human_approval(self):
        r = self.bot.ask("Reset my password please")
        self.assertEqual(r["action"], "reset_password")
        self.assertTrue(r["escalated"])

    def test_order_tool(self):
        r = self.bot.ask("Where is my order NW-1042?")
        self.assertIn("NW-1042", r["answer"])

    def test_pii_redacted(self):
        self.assertNotIn("omar@example.com", redact("mail me at omar@example.com or +49 170 1234567"))

if __name__ == "__main__":
    unittest.main()
