import json
import unittest
from pathlib import Path
from unittest.mock import patch

from hermes_cli.review_loop.sc_review import SC_REQUIRED_FIELDS, parse_sc_reply


class ReplyTests(unittest.TestCase):
    def test_real_reply(self):
        raw = (Path(__file__).parents[1] / "fixtures/sc_review/attempt-002.stdout").read_text(encoding="utf-8")
        with self.assertRaisesRegex(json.JSONDecodeError, "Invalid"):
            json.loads(raw)
        parsed = parse_sc_reply(raw)
        if not isinstance(parsed, dict):
            self.fail("Expected the incident reply to parse to a dictionary")
        self.assertEqual(parsed["verdict"], "approved_with_minor_notes")
        self.assertTrue(set(SC_REQUIRED_FIELDS).issubset(parsed))
        self.assertEqual(len(parsed["advisory_issues"]), 3)
        self.assertIn(r"(?:\S*python3\s+)?\S*deploy-vault-currency\.(?:py|sh)",
                      parsed["advisory_issues"][0]["finding"])

    def test_backslashes_in_same_repair(self):
        raw = r'{"escaped":"\\S","bad":"\S","odd":"\\\s","path":"C:\\files\\x"}'
        self.assertEqual(parse_sc_reply(raw), {
            "escaped": r"\S", "bad": r"\S", "odd": r"\\s", "path": r"C:\files\x",
        })

    def test_valid_escapes_in_same_repair(self):
        raw = r'{"text":"\u00e9\n\uD83D\uDE00","more":"\"\\\/\b\f\r\t","bad":"\."}'
        self.assertEqual(parse_sc_reply(raw), {
            "text": "\xe9\n\U0001f600", "more": '"\\/\b\f\r\t', "bad": r"\.",
        })

    def test_strict_first(self):
        raw = r'{"verdict":"approved","pattern":"\\S","score":9,"other":null}'
        expected = json.loads(raw)
        with patch.object(json, "loads", wraps=json.loads) as loads:
            self.assertEqual(parse_sc_reply("prefix " + raw + " suffix"), expected)
            loads.assert_called_once_with(raw)
        self.assertIs(parse_sc_reply(expected), expected)

    def test_broken_unicode(self):
        self.assertEqual(parse_sc_reply(r'{"short":"\u12","invalid":"\u0xx9"}'),
                         {"short": r"\u12", "invalid": r"\u0xx9"})

    def test_no_invented_fields(self):
        self.assertEqual(parse_sc_reply(r'{"note":"\s"}'), {"note": r"\s"})

    def test_garbage(self):
        for raw in (None, "", "not JSON", "{", "}{", r'{"s":"\S"', r'{"s":\S}', '{"x":1,}'):
            with self.subTest(raw=raw):
                self.assertIsNone(parse_sc_reply(raw))

    def test_only_one_retry(self):
        with patch.object(json, "loads", wraps=json.loads) as loads:
            self.assertIsNone(parse_sc_reply(r'{"note":"\s",}'))
            self.assertEqual(loads.call_count, 2)
            self.assertEqual(loads.call_args.args[0], r'{"note":"\\s",}')
