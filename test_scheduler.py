import unittest

from block_manager import BlockManager
from scheduler import Scheduler


class SchedulerTests(unittest.TestCase):
    def test_new_request_joins_while_old_request_decodes(self):
        blocks = BlockManager(num_blocks=3, block_size=2)
        scheduler = Scheduler(blocks, max_running=2)

        scheduler.add_request("A", [11, 12], max_new_tokens=3)
        scheduler.add_request("B", [21, 22], max_new_tokens=1)
        self.assertEqual(scheduler.schedule(), {"A": (0, (11, 12)), "B": (0, (21, 22))})
        finished = scheduler.apply_outputs({"A": 101, "B": 201})
        self.assertEqual([request.request_id for request in finished], ["B"])

        scheduler.add_request("C", [31], max_new_tokens=2)
        self.assertEqual(scheduler.schedule(), {"A": (2, (101,)), "C": (0, (31,))})
        self.assertEqual(blocks.block_table("C"), (2,))
        finished = scheduler.apply_outputs({"A": 102, "C": 99}, eos_token_ids={99})
        self.assertEqual([request.request_id for request in finished], ["C"])

        self.assertEqual(scheduler.schedule(), {"A": (3, (102,))})
        finished = scheduler.apply_outputs({"A": 103})
        self.assertEqual(finished[0].output_ids, [101, 102, 103])
        self.assertEqual(scheduler.schedule(), {})

    def test_request_waits_until_blocks_are_free(self):
        blocks = BlockManager(num_blocks=2, block_size=2)
        scheduler = Scheduler(blocks, max_running=2)
        scheduler.add_request("A", [11, 12], max_new_tokens=2)
        scheduler.add_request("B", [21], max_new_tokens=1)

        self.assertEqual(scheduler.schedule(), {"A": (0, (11, 12))})
        scheduler.apply_outputs({"A": 101})
        self.assertEqual(scheduler.schedule(), {"A": (2, (101,))})
        scheduler.apply_outputs({"A": 102})
        self.assertEqual(scheduler.schedule(), {"B": (0, (21,))})

    def test_incomplete_outputs_leave_step_pending(self):
        scheduler = Scheduler(BlockManager(num_blocks=3, block_size=2), max_running=2)
        scheduler.add_request("A", [11, 12], max_new_tokens=2)
        scheduler.add_request("B", [21], max_new_tokens=1)
        scheduler.schedule()

        with self.assertRaises(ValueError):
            scheduler.apply_outputs({"A": 101})
        with self.assertRaises(RuntimeError):
            scheduler.schedule()

        scheduler.apply_outputs({"A": 101, "B": 201})
        self.assertEqual(scheduler.schedule(), {"A": (2, (101,))})

    def test_fixed_batch_waits_until_running_batch_finishes(self):
        blocks = BlockManager(num_blocks=3, block_size=2)
        scheduler = Scheduler(blocks, max_running=2, batch_policy="fixed")

        scheduler.add_request("A", [11, 12], max_new_tokens=3)
        scheduler.add_request("B", [21, 22], max_new_tokens=1)
        self.assertEqual(scheduler.schedule(), {"A": (0, (11, 12)), "B": (0, (21, 22))})
        scheduler.apply_outputs({"A": 101, "B": 201})

        scheduler.add_request("C", [31], max_new_tokens=1)
        self.assertEqual(scheduler.schedule(), {"A": (2, (101,))})
        scheduler.apply_outputs({"A": 102})
        self.assertEqual(scheduler.schedule(), {"A": (3, (102,))})
        scheduler.apply_outputs({"A": 103})

        self.assertEqual(scheduler.schedule(), {"C": (0, (31,))})
        self.assertEqual(blocks.block_table("C"), (2,))

    def test_chunked_prefill_waits_until_last_chunk_to_emit(self):
        blocks = BlockManager(num_blocks=3, block_size=2)
        scheduler = Scheduler(blocks, max_running=1, prefill_chunk_size=3)
        scheduler.add_request("A", [11, 12, 13, 14, 15], max_new_tokens=2)

        self.assertEqual(scheduler.schedule(), {"A": (0, (11, 12, 13))})
        self.assertTrue(scheduler.is_prefill("A"))
        self.assertFalse(scheduler.expects_token("A"))
        with self.assertRaises(ValueError):
            scheduler.apply_outputs({"A": 101})
        with self.assertRaises(RuntimeError):
            scheduler.schedule()
        self.assertEqual(scheduler.apply_outputs({}), [])

        self.assertEqual(scheduler.schedule(), {"A": (3, (14, 15))})
        self.assertTrue(scheduler.is_prefill("A"))
        self.assertTrue(scheduler.expects_token("A"))
        self.assertEqual(scheduler.apply_outputs({"A": 101}), [])

        self.assertEqual(scheduler.schedule(), {"A": (5, (101,))})
        self.assertFalse(scheduler.is_prefill("A"))
        finished = scheduler.apply_outputs({"A": 102})
        self.assertEqual(finished[0].output_ids, [101, 102])
        self.assertEqual(scheduler.schedule(), {})