from types import SimpleNamespace as NS

import unittest

from lvr_schedule import request_layout, remaining_before_decode


def req(i, prompt, output):
    return NS(
        req_id=i,
        prompt_token_ids=prompt,
        num_prompt_tokens=len(prompt),
        output_token_ids=output,
    )


class LvrTests(unittest.TestCase):
    def test_eight_after_consuming_sampled_start(self):
        # The token after the start and the first seven latent argmax tokens include arbitrary IDs.
        output = [4, 21, 2, 3, 4, 5, 21, 7, 8, 9, 17, 19]
        r = req("a", [13], output)
        capture = []
        slots = []
        for pos in range(1 + len(output)):
            work = request_layout([r], [(pos, 1)], 21)
            capture.extend((pos, rid) for rid, row in work.capture)
            slots.extend((pos, step) for rid, row, step in work.latent)
            assert not work.force_pad and not work.force_end
        assert slots == list(zip(range(3, 11), range(8)))
        assert capture == [(p, "a") for p in range(2, 10)]

    def test_chunked_prefill_and_packed_reordering(self):
        a = req("a", [1, 2, 21], [2, 9, 15])
        b = req("b", [21, 3, 4, 8, 1], [])
        assert not request_layout([a, b], [(0, 2), (0, 3)], 21).capture
        assert request_layout([a, b], [(2, 1), (3, 2)], 21).capture == [("a", 0)]
        mixed = request_layout([b, a], [(3, 2), (3, 1)], 21)
        assert mixed.latent == [("a", 2, 0)] and mixed.capture == [("a", 2)]
        with self.assertRaisesRegex(RuntimeError, "sequential"):
            request_layout([a], [(2, 2)], 21)

    def test_prompt_internal_start_does_not_trigger_and_generated_reentry(self):
        r = req("x", [21, 1], [5, 21] + [3] * 8 + [21, 6])
        assert not request_layout([r], [(0, 2)], 21).capture
        assert remaining_before_decode(1, r.output_token_ids[:10], 21) == 0
        assert remaining_before_decode(1, r.output_token_ids[:11], 21) == 8

    def test_scheduler_ignores_eos_and_max_length_until_quota_expires(self):
        from lvr_scheduler import LVRScheduler
        from vllm.v1.request import RequestStatus

        class R:
            prompt_token_ids = [1]
            eos_token_id = 2
            sampling_params = NS(ignore_eos=False, stop_token_ids=[2])
            max_tokens = 32
            pooling_params = None

            def __init__(self, output):
                self.output_token_ids = list(output)

            @property
            def num_output_tokens(self):
                return len(self.output_token_ids)

            @property
            def num_tokens(self):
                return len(self.prompt_token_ids) + self.num_output_tokens

            def append_output_token_ids(self, i):
                self.output_token_ids.append(i)

        sched = NS(
            vllm_config=NS(model_config=NS(hf_config=NS(lvr_start_id=21))),
            max_model_len=1024,
        )
        step = LVRScheduler._update_request_with_output
        ordinary = R([])
        assert step(sched, ordinary, []) == ([], False)
        assert step(sched, ordinary, [2]) == ([2], True)
        r = R([7] * 30 + [21])
        assert step(sched, r, [2]) == ([2], False) and len(r.output_token_ids) == 32
        for i in range(7):
            assert step(sched, r, [2]) == ([2], False)
        assert step(sched, r, [12]) == ([12], True)
        assert r.status == RequestStatus.FINISHED_LENGTH_CAPPED


if __name__ == "__main__":
    unittest.main()
