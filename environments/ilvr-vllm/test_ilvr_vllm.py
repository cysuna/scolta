"""CPU contracts for dynamic singleton control and independently packed requests."""

import unittest

import torch

from ilvr_control import (
    END,
    LIMIT,
    PAD,
    START,
    forced,
    greedy_logits,
    layout,
    span_steps,
)


class Controls(unittest.TestCase):
    def test_prefix_reapplies_after_each_end(self):
        prefix = [21, 22, 23]
        self.assertEqual(forced([], prefix), START)
        self.assertEqual(forced([START, END], prefix), 21)
        self.assertEqual(forced([START, END, 21, 22], prefix), 23)
        self.assertIsNone(forced([START, END, *prefix], prefix))
        self.assertEqual(forced([START, END, *prefix, START, PAD, END], prefix), 21)

    def test_spans_and_reentry(self):
        for n in range(LIMIT + 1):
            self.assertEqual(span_steps([START] + [PAD] * n), n)
            self.assertIsNone(span_steps([START] + [PAD] * n + [END]))
        self.assertEqual(span_steps([START, PAD, START, PAD]), 1)
        self.assertIsNone(span_steps([START, PAD, END, PAD]))

    def test_early_exit_reentry_eos_and_cap(self):
        cases = [
            (END, 0, END),
            (START, 8, START),
            (END, 8, END),
            (151645, 0, PAD),
            (53, 1, PAD),
            (53, 7, PAD),
            (53, 8, END),
            (151645, None, 151645),
        ]
        logits = torch.zeros((len(cases), END + 1), dtype=torch.bfloat16)
        choices = []
        for idx, (winner, n, _) in enumerate(cases):
            logits[idx, winner] = 2
            choices.append((idx, None, n, []))
        actual = greedy_logits(logits, choices).argmax(-1).tolist()
        self.assertEqual(actual, [c[2] for c in cases])

    def test_penalty_precedes_control_and_counts_repeats_once(self):
        logits = torch.full((3, END + 1), -4.0)
        logits[:, END] = 1.03
        logits[:, 54] = 1.0
        logits[:, 17] = -2.0
        decisions = [
            (0, None, 0, [END, END]),
            (1, None, 0, []),
            (2, None, None, [17, 17, 54, 54]),
        ]
        out = greedy_logits(logits, decisions)
        self.assertEqual(out.argmax(-1).tolist(), [PAD, END, END])
        self.assertAlmostEqual(out[2, 17].item(), -2.1, places=5)
        self.assertAlmostEqual(out[2, 54].item(), 1.0 / 1.05, places=5)

    def test_offsets_with_reordered_requests_and_chunked_prefill(self):
        pm = [4, 9]
        requests = [
            ("a", pm, [START, END]),
            ("b", pm, [START, PAD]),
            ("c", [3, 4, 5], []),
            ("d", pm, [START]),
        ]
        work = layout(requests, [3, 3, 0, 2], [1, 1, 2, 1], [21, 22])
        self.assertEqual(work.latent, [("b", 1, 3, 0)])
        self.assertEqual(work.capture, [("b", 1, 4), ("d", 4, 3)])
        self.assertEqual(work.discard, ["a", "d"])
        self.assertEqual([c[0] for c in work.choices], [0, 1, 3])
        self.assertEqual(work.choices[0][1], 21)
        final = layout([("c", [3, 4, 5], [])], [2], [1], [21, 22])
        self.assertEqual(final.choices, [(0, START, None, [])])

    def test_refuses_replayed_decode(self):
        with self.assertRaisesRegex(RuntimeError, "replay"):
            layout([("b", [4, 9], [START, PAD])], [0], [2], [21])


if __name__ == "__main__":
    unittest.main()
