import unittest
import torch

from latent_transition.hosts.native.monet.vllm.schedule import layout
from ivtlr_weights import parent_hook


class TestIVT(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        torch.set_num_threads(1)

    def test_parent_on_all_rows(self):
        x = torch.randn(12, 8)
        out = torch.randn(12, 10)
        banks = [(torch.randn(3, 8), torch.randn(n, 3)) for n in (4, 3, 3)]
        actual, bias = parent_hook(banks)(None, (x,), (out, None))
        expected = torch.cat([x @ a.T @ b.T for a, b in banks], -1) * 2 + out
        torch.testing.assert_close(actual, expected)
        self.assertIsNone(bias)

    def test_scheduler(self):
        w = layout(
            ["late", "first", "answer", "prompt"],
            [24, 10, 29, 0],
            [1, 1, 1, 6],
            [17, 10, 19, 6],
        )
        self.assertEqual(w.latent, [("late", 0, 7), ("first", 1, 0)])
        self.assertEqual(w.force_pad, [1, 3])
        self.assertEqual(w.force_end, [0])
        with self.assertRaises(RuntimeError):
            layout(["a"], [10], [2], [10])
