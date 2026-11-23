import unittest

import torch
from torch.nn import functional as F

from block_manager import BlockManager
from paged_attention import paged_attention
from paged_kv_cache import PagedKVCache


class PagedAttentionTests(unittest.TestCase):
    def _check_against_contiguous(self, device, dtype):
        blocks = BlockManager(num_blocks=3, block_size=4)
        cache = PagedKVCache(blocks, 2, 2, device=device, dtype=dtype)

        data = torch.arange(20, device=device, dtype=dtype).reshape(5, 2, 2)
        keys = data / 20
        values = data / 4
        query = torch.linspace(-1, 1, 40, device=device, dtype=dtype).reshape(5, 4, 2)

        self.assertTrue(blocks.ensure_capacity("A", 4))
        cache.write("A", 0, keys[:4], values[:4])
        self.assertTrue(blocks.ensure_capacity("B", 4))
        cache.write("B", 0, torch.zeros_like(keys[:4]), torch.full_like(values[:4], 99))
        self.assertTrue(blocks.ensure_capacity("A", 5))
        cache.write("A", 4, keys[4:], values[4:])
        self.assertEqual(blocks.block_table("A"), (0, 2))

        heads = [0, 0, 1, 1]
        reference = F.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0),
            keys[:, heads, :].transpose(0, 1).unsqueeze(0),
            values[:, heads, :].transpose(0, 1).unsqueeze(0),
            is_causal=True,
            dropout_p=0.0,
        ).squeeze(0).transpose(0, 1)

        for start, end in ((0, 5), (3, 5), (4, 5)):
            with self.subTest(start=start, end=end):
                result = paged_attention(query[start:end], cache, "A", query_start=start)
                torch.testing.assert_close(result, reference[start:end])

    def test_attention_on_cpu(self):
        self._check_against_contiguous("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_attention_on_cuda(self):
        self._check_against_contiguous("cuda", torch.float16)