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

    def test_decode_and_prefill_share_the_round_budget(self):
        blocks = BlockManager(num_blocks=5, block_size=2)
        scheduler = Scheduler(
            blocks, max_running=3, prefill_chunk_size=2, max_batch_tokens=4
        )
        scheduler.add_request("B", [21, 22, 23, 24], max_new_tokens=1)
        scheduler.add_request("A", [11, 12], max_new_tokens=2)

        self.assertEqual(
            scheduler.schedule(), {"B": (0, (21, 22)), "A": (0, (11, 12))}
        )
        self.assertEqual(scheduler.apply_outputs({"A": 101}), [])

        scheduler.add_request("C", [31, 32], max_new_tokens=1)
        plan = scheduler.schedule()
        self.assertEqual(list(plan), ["A", "B", "C"])
        self.assertEqual(
            plan, {"A": (2, (101,)), "B": (2, (23, 24)), "C": (0, (31,))}
        )
        self.assertFalse(scheduler.expects_token("C"))
        finished = scheduler.apply_outputs({"A": 102, "B": 201})
        self.assertEqual([request.request_id for request in finished], ["A", "B"])

        self.assertEqual(scheduler.schedule(), {"C": (1, (32,))})
        finished = scheduler.apply_outputs({"C": 301})
        self.assertEqual(finished[0].output_ids, [301])
        self.assertEqual(scheduler.schedule(), {})

    def test_early_eos_releases_reserved_blocks(self):
        blocks = BlockManager(num_blocks=2, block_size=2)
        scheduler = Scheduler(blocks, max_running=2)
        scheduler.add_request("A", [11, 12], max_new_tokens=3)
        scheduler.add_request("B", [21], max_new_tokens=1)
        scheduler.add_request("C", [31], max_new_tokens=1)

        self.assertEqual(scheduler.schedule(), {"A": (0, (11, 12))})
        self.assertEqual(len(blocks.block_table("A")), 2)

        finished = scheduler.apply_outputs({"A": 99}, eos_token_ids={99})
        self.assertEqual(finished[0].request_id, "A")

        self.assertEqual(
            scheduler.schedule(), {"B": (0, (21,)), "C": (0, (31,))}
        )
        scheduler.apply_outputs({"B": 201, "C": 301})
        self.assertEqual(scheduler.schedule(), {})

    def test_on_demand_kv_grows_at_block_boundary(self):
        blocks = BlockManager(num_blocks=2, block_size=2)
        scheduler = Scheduler(
            blocks, max_running=1, max_batch_tokens=2, reserve_full_kv=False
        )
        scheduler.add_request("A", [11, 12], max_new_tokens=3)

        self.assertEqual(scheduler.schedule(), {"A": (0, (11, 12))})
        self.assertEqual(blocks.block_table("A"), (0,))
        scheduler.apply_outputs({"A": 101})

        self.assertEqual(scheduler.schedule(), {"A": (2, (101,))})
        self.assertEqual(blocks.block_table("A"), (0, 1))
        scheduler.apply_outputs({"A": 102})

        self.assertEqual(scheduler.schedule(), {"A": (3, (102,))})
        self.assertEqual(blocks.block_table("A"), (0, 1))
        finished = scheduler.apply_outputs({"A": 103})
        self.assertEqual(finished[0].output_ids, [101, 102, 103])
        with self.assertRaises(KeyError):
            blocks.block_table("A")
    def test_on_demand_admission_keeps_room_for_max_kv(self):
        blocks = BlockManager(num_blocks=4, block_size=2)
        scheduler = Scheduler(blocks, max_running=3, reserve_full_kv=False)
        scheduler.add_request("A", [11, 12], max_new_tokens=2)
        scheduler.add_request("B", [21, 22], max_new_tokens=2)
        scheduler.add_request("C", [31], max_new_tokens=1)

        self.assertEqual(
            scheduler.schedule(), {"A": (0, (11, 12)), "B": (0, (21, 22))}
        )
        self.assertEqual(len(blocks.block_table("A")), 1)
        self.assertEqual(len(blocks.block_table("B")), 1)

        finished = scheduler.apply_outputs({"A": 99, "B": 201}, eos_token_ids={99})
        self.assertEqual([request.request_id for request in finished], ["A"])

        self.assertEqual(
            scheduler.schedule(), {"B": (2, (201,)), "C": (0, (31,))}
        )
        self.assertEqual(len(blocks.block_table("B")), 2)
        self.assertEqual(len(blocks.block_table("C")), 1)
        scheduler.apply_outputs({"B": 202, "C": 301})
        self.assertEqual(scheduler.schedule(), {})