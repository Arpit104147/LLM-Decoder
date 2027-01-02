"""Phase 13 verification: JSON-Schema->GBNF compiler, GBNF parser, GrammarMatcher & exact Mirostat v2."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import grammar_core as gmc


class TestPhase13GrammarMirostat(unittest.TestCase):
    def test_json_schema_to_gbnf_and_parse(self):
        schema = {
            "type": "object",
            "required": ["name", "age", "role"],
            "properties": {
                "name": {"type": "string"},
                "age": {"type": "integer"},
                "role": {"enum": ["admin", "user"]},
                "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
            },
        }
        gbnf = gmc.json_schema_to_gbnf(schema)
        rules = gmc.parse_gbnf(gbnf)
        self.assertIn("root", rules)
        self.assertIn("string", rules)
        self.assertIn("integer", rules)
        self.assertIn("admin", gbnf)

        # Matcher validation
        vocab = ['{"name":"a","age":1,"role":"admin"}', "BAD_TEXT", "</s>"]
        m = gmc.GrammarMatcher(vocab, eos_ids={2}, json_schema=schema)
        mask0 = m.allowed_token_mask()
        self.assertTrue(mask0[0])
        self.assertFalse(mask0[1])  # BAD_TEXT strictly masked!
        m.advance(0)
        mask1 = m.allowed_token_mask()
        self.assertTrue(mask1[2])  # EOS allowed once schema valid
        self.assertFalse(mask1[1])

    def test_mirostat_v2_exact_mu_update(self):
        # Deterministic peaked distribution: token 0 has ~99% prob (very low surprise -> mu increases!)
        logits_low = np.array([10.0, 0.0, 0.0, 0.0])
        tok0, mu1 = gmc.mirostat_v2_step(logits_low, tau=5.0, eta=0.1, mu=10.0, rng=np.random.default_rng(0))
        self.assertEqual(tok0, 0)
        self.assertGreater(mu1, 10.0)  # surprise ~ 0 < tau=5 -> mu rises by ~0.5

        # Uniform 1024-way distribution: surprise = 10 > tau=3 -> mu decreases!
        logits_hi = np.zeros(1024)
        _, mu2 = gmc.mirostat_v2_step(logits_hi, tau=3.0, eta=0.2, mu=12.0, rng=np.random.default_rng(0))
        self.assertAlmostEqual(mu2, 12.0 - 0.2 * (10.0 - 3.0), places=5)


if __name__ == "__main__":
    unittest.main()
