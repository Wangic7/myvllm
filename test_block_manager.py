import unittest
from block_manager import BlockManager
class BlockManagerTests(unittest.TestCase):
    def test_cross_block_mapping(self):
        blocks = BlockManager(num_blocks=3,block_size=4)

        self.assertTrue(blocks.ensure_capacity("A",3))
        self.assertTrue(blocks.ensure_capacity("A",4))
        self.assertEqual(blocks.block_table("A"),(0,))

        self.assertTrue(blocks.ensure_capacity("B",4))
        self.assertTrue(blocks.ensure_capacity("A",5))
        self.assertEqual(blocks.block_table("A"),(0,2))
        self.assertEqual(blocks.slot_for("A",3),3)
        self.assertEqual(blocks.slot_for("A",4),8)

    def test_failed_growth_keeps_free_blocks(self):
        blocks = BlockManager(num_blocks=2, block_size=4)

        self.assertTrue(blocks.ensure_capacity("A",4))
        self.assertFalse(blocks.ensure_capacity("A",12))
        self.assertEqual(blocks.block_table("A"),(0,))

        self.assertTrue(blocks.ensure_capacity("B",4))
        self.assertEqual(blocks.block_table("B"),(1,))

    def test_released_block_can_be_reused(self):
        blocks = BlockManager(num_blocks=1,block_size=4)

        self.assertTrue(blocks.ensure_capacity("A",1))
        self.assertFalse(blocks.ensure_capacity("B",1))
        blocks.release("A")

        with self.assertRaises(KeyError):
            blocks.block_table("A")

        self.assertTrue(blocks.ensure_capacity("B",1))
        self.assertEqual(blocks.slot_for("B",0),0)