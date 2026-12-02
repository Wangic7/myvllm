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
