import torch
from transformers import AttentionInterface
from block_manager import BlockManager
from paged_attention import paged_attention
from paged_kv_cache import PagedKVCache

BACKEND_NAME = "myvllm_paged"

def qwen3_paged_attention(
    module, query, key, value, attention_mask, paged_runner, paged_rows, **kwargs
):
    if attention_mask is not None or kwargs.get("sliding_window") is not None:
        raise ValueError("expected unpadded full attention")

    cache = paged_runner.layer_caches[module.layer_idx]
    outputs = []
    for row, (request_id, start) in enumerate(paged_rows):
        cache.write(
            request_id, start, key[row].transpose(0, 1), value[row].transpose(0, 1)
        )
        output = paged_attention(query[row].transpose(0, 1), cache, request_id, start)
        outputs.append(output)

    return torch.stack(outputs, dim=0), None

class PagedQwen3Runner:
    def __init__(self,model,num_blocks,block_size):
        self.model = model
        self.request_id = "requset-0"
        self.num_tokens = 0
        self.blocks = BlockManager(num_blocks,block_size)
        config = model.config
        self.layer_caches = [
            PagedKVCache(
                self.blocks,
                config.num_key_value_heads,
                config.head_dim,
                device=model.device,
                dtype=model.dtype,
            )
            for _ in range(config.num_hidden_layers)
        ]

        AttentionInterface.register(BACKEND_NAME,qwen3_paged_attention)
        self.model.set_attn_implementation(BACKEND_NAME)

    def forward(self, input_ids):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("expected one non-empty request")

        start = self.num_tokens
        end = start + input_ids.shape[1]
        if not self.blocks.ensure_capacity(self.request_id, end):
            raise RuntimeError("paged KV cache has no room for this step")

        logits = self.forward_batch(input_ids, [(self.request_id, start)])
        self.num_tokens = end
        return logits

    @torch.inference_mode()
    def forward_batch(self, input_ids, rows):
        if input_ids.ndim != 2 or input_ids.numel() == 0 or len(rows) != input_ids.shape[0]:
            raise ValueError("expected one row descriptor per non-empty input sequence")

        request_ids = [request_id for request_id, _ in rows]
        if len(set(request_ids)) != len(rows):
            raise ValueError("a request may appear only once per batch")

        query_length = input_ids.shape[1]
        for request_id, start in rows:
            if start < 0:
                raise ValueError("start must be non-negative")
            self.blocks.slot_for(request_id, start + query_length - 1)

        starts = torch.tensor([start for _, start in rows], device=input_ids.device)
        offsets = torch.arange(query_length, device=input_ids.device)
        position_ids = starts[:, None] + offsets[None, :]

        output = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            use_cache=False,
            logits_to_keep=1,
            paged_runner=self,
            paged_rows=rows,
        )
        return output.logits