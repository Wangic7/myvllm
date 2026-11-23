import unittest

import torch

from block_manager import BlockManager
from paged_kv_cache import PagedKVCache


class PagedKVCacheTests(unittest.TestCase):
    def _check_cross_block(self, device):
        blocks = BlockManager(num_blocks=3, block_size=4)
        cache = PagedKVCache(blocks, num_kv_heads=2, head_dim=2, device=device)

        a_keys = torch.arange(20, dtype=torch.float32, device=device).reshape(5, 2, 2)
        a_values = a_keys + 100
        b_keys = torch.full((4, 2, 2), -1.0, dtype=torch.float32, device=device)
        b_values = b_keys - 100

        self.assertTrue(blocks.ensure_capacity("A", 4))
        cache.write("A", 0, a_keys[:4], a_values[:4])
        self.assertTrue(blocks.ensure_capacity("B", 4))
        cache.write("B", 0, b_keys, b_values)
        self.assertTrue(blocks.ensure_capacity("A", 5))
        cache.write("A", 4, a_keys[4:], a_values[4:])

        self.assertEqual(blocks.block_table("A"), (0, 2))
        torch.testing.assert_close(cache.keys[8], a_keys[4])
        keys, values = cache.read("A", 5)
        torch.testing.assert_close(keys, a_keys)
        torch.testing.assert_close(values, a_values)
        keys, values = cache.read("B", 4)
        torch.testing.assert_close(keys, b_keys)
        torch.testing.assert_close(values, b_values)

    def test_cross_block_on_cpu(self):
        self._check_cross_block("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cross_block_on_cuda(self):
        self._check_cross_block("cuda")

    def test_out_of_capacity_does_not_overwrite(self):
        blocks = BlockManager(num_blocks=1, block_size=4)
        cache = PagedKVCache(blocks, num_kv_heads=1, head_dim=1)
        self.assertTrue(blocks.ensure_capacity("A", 4))

        keys = torch.ones((4, 1, 1))
        cache.write("A", 0, keys, keys + 10)

        extra = torch.zeros((2, 1, 1))
        with self.assertRaises(IndexError):
            cache.write("A", 3, extra, extra)

        read_keys, read_values = cache.read("A", 4)
        torch.testing.assert_close(read_keys, keys)
        torch.testing.assert_close(read_values, keys + 10)