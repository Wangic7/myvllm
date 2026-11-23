import torch

class PagedKVCache:
    def __init__(self, blocks, num_kv_heads, head_dim, device="cpu",dtype=torch.float32):
        if num_kv_heads <= 0 or head_dim <= 0:
            raise ValueError("num_kv_heads and head_dim must be positive")

        self.blocks = blocks
        num_slots = blocks.num_blocks * blocks.block_size
        shape = (num_slots, num_kv_heads, head_dim)
        self.keys = torch.empty(shape, device=device, dtype=dtype)
        self.values = torch.empty_like(self.keys)

    def _slot_indices(self, request_id,start_position, num_tokens):
        if start_position < 0 or num_tokens < 0:
            raise ValueError("start_position and num_tokens must be non-negative")
        slots = [
            self.blocks.slot_for(request_id, position)
            for position in range(start_position, start_position + num_tokens)
        ]
        return torch.tensor(slots, dtype=torch.long, device=self.keys.device)

    @torch.inference_mode()
    def write(self, request_id, start_position, keys, values):
        if (
            keys.ndim != 3
            or keys.shape != values.shape
            or keys.shape[1:] != self.keys.shape[1:]
        ):
            raise ValueError("expected matching [tokens, kv_heads, head_dim]tensors")

        for tensor in (keys, values):
            if tensor.device != self.keys.device or tensor.dtype != self.keys.dtype:
                raise ValueError("K and V must match the cache device and dtype")

        slots = self._slot_indices(request_id, start_position, keys.shape[0])
        self.keys.index_copy_(0,slots,keys)
        self.values.index_copy_(0,slots,values)

    def read(self, request_id, num_tokens):
        """Read a prefix of KV entries that the caller has already written."""
        slots = self._slot_indices(request_id,0,num_tokens)
        keys = self.keys.index_select(0,slots)
        values = self.values.index_select(0,slots)
        return keys,values