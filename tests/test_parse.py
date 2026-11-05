"""Small, dependency-free tests using made-up model replies."""

import unittest

from src.parse import parse_answer, parse_checker


class ParseAnswerTests(unittest.TestCase):
    def test_twenty_answer_outputs(self):
        cases = [
            ("B", "B"),
            ("The answer is C.", "C"),
            (" e\n", "E"),
            ("Answer: A", "A"),
            ("Final answer: D.", "D"),
            ("(B)", "B"),
            ("[C]", "C"),
            ("**D**", "D"),
            ("a", "A"),
            ("E", "E"),
            ("", "invalid"),
            ("I cannot tell", "invalid"),
            ("B or C", "invalid"),
            ("Answer: B. Actually C.", "invalid"),
            ("Because the scan shows a lesion.", "invalid"),
            ("F", "invalid"),
            (None, "invalid"),
            (7, "invalid"),
            ("AB", "invalid"),
            ("A. first option\nB. second option", "invalid"),
        ]
        for output, expected in cases:
            with self.subTest(output=output):
                self.assertEqual(parse_answer(output), expected)

    def test_rejects_checker_answers_and_broken_formatting(self):
        for output in ("yes", "no", "(B]", "**C*", "(D", "E)", "Answer: E or B"):
            with self.subTest(output=output):
                self.assertEqual(parse_answer(output), "invalid")


class ParseCheckerTests(unittest.TestCase):
    def test_twenty_checker_outputs(self):
        cases = [
            ("YES", "yes"),
            (" no\n", "no"),
            ("Yes.", "yes"),
            ("Answer: yes", "yes"),
            ("The answer is no.", "no"),
            ("Final answer: YES.", "yes"),
            ("(no)", "no"),
            ("[yes]", "yes"),
            ("**NO**", "no"),
            ("yes/no", "invalid"),
            ("yes and no", "invalid"),
            ("not yes", "invalid"),
            ("I cannot tell", "invalid"),
            ("", "invalid"),
            ("Maybe", "invalid"),
            (None, "invalid"),
            (True, "invalid"),
            ("Yesterday", "invalid"),
            ("yes, but evidence is missing", "invalid"),
            ("The answer is no. Actually yes.", "invalid"),
        ]
        for output, expected in cases:
            with self.subTest(output=output):
                self.assertEqual(parse_checker(output), expected)

    def test_rejects_mcq_letters_and_broken_formatting(self):
        for output in ("A", "E", "(yes]", "**no*", "Answer: yes or no"):
            with self.subTest(output=output):
                self.assertEqual(parse_checker(output), "invalid")


if __name__ == "__main__":
    unittest.main()
