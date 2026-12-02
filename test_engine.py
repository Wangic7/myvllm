import unittest
from types import SimpleNamespace

import torch

from block_manager import BlockManager
from engine import Engine


class FakeRunner:
    def __init__(self):
        self.blocks = BlockManager(num_blocks=3, block_size=2)
        self.model = SimpleNamespace(device="cpu")
        self.calls = []

    def forward_batch(self, input_ids, rows):
        self.calls.append((input_ids.tolist(), rows))
        logits = torch.zeros((len(rows), 1, 16))
        for row_index, token_id in enumerate(input_ids[:, -1].tolist()):
            logits[row_index, 0, token_id + 1] = 1.0
        return logits


class EngineTests(unittest.TestCase):
    def test_new_request_joins_while_another_is_generating(self):
        runner = FakeRunner()
        engine = Engine(runner, max_running=2)

        engine.submit("A", [1, 2], max_new_tokens=3)
        self.assertEqual(engine.step(), [])
        self.assertEqual(runner.calls[-1], ([[1, 2]], [("A", 0)]))

        engine.submit("B", [8], max_new_tokens=2)
        self.assertEqual(engine.step(), [])

        finished = engine.step()
        self.assertEqual(runner.calls[-1], ([[4], [9]], [("A", 3), ("B", 1)]))
        actual = {request.request_id: request.output_ids for request in finished}
        self.assertEqual(actual, {"A": [3, 4, 5], "B": [9, 10]})
        self.assertEqual(engine.step(), [])

    def test_oversized_request_can_be_resubmitted_at_capacity(self):
        runner = FakeRunner()
        engine = Engine(runner)

        with self.assertRaisesRegex(
            ValueError, r"needs 7 KV token slots\. The pool has 6\."
        ):
            engine.submit("A", [1, 2], max_new_tokens=6)

        self.assertEqual(engine.step(), [])
        self.assertEqual(runner.calls, [])

        engine.submit("A", [1, 2, 3, 4, 5, 6], max_new_tokens=1)
        finished = engine.step()
        self.assertEqual(
            {request.request_id: request.output_ids for request in finished},
            {"A": [7]},
        )

    def test_early_eos_releases_kv_for_a_waiting_request(self):
        runner = FakeRunner()
        engine = Engine(runner, max_running=2, eos_token_ids={3})
        prompt_b = [4, 5, 6, 7, 8, 9]
        engine.submit("A", [1, 2], max_new_tokens=5)
        engine.submit("B", prompt_b, max_new_tokens=1)

        finished = engine.step()
        self.assertEqual(runner.calls, [([[1, 2]], [("A", 0)])])
        self.assertEqual(
            {request.request_id: request.output_ids for request in finished},
            {"A": [3]},
        )

        finished = engine.step()
        self.assertEqual(runner.calls[-1], ([prompt_b], [("B", 0)]))
        self.assertEqual(
            {request.request_id: request.output_ids for request in finished},
            {"B": [10]},
        )
        self.assertEqual(engine.step(), [])
