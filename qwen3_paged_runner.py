import torch
from transformers import AttentionInterface
from block_manager import BlockManager
from paged_attention import paged_attention
from paged_kv_cache import PagedKVCache

BACKEND_NAME = "myvllm_paged"

def qwen3_paged_attention(
        module, query, key, value, attention_mask, paged_runner, **kwargs
):
    if attention_mask is not None or kwargs.get("sliding_window") is not None:
        raise ValueError("expected unpadded full attention")

    cache = paged_runner.layer_caches[module.layer_idx]
    request_id = paged_runner.request_id
    start = paged_runner.num_tokens

    cache.write(request_id,start,key[0].transpose(0,1),value[0].transpose(0,1))
    output = paged_attention(query[0].transpose(0,1),cache,request_id,start)
    return output.unsqueeze(0),None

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

    @torch.inference_mode()
    def forward(self,input_ids):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("expected one non-empty request")

        start = self.num_tokens
        end = start + input_ids.shape[1]
        if not self.blocks.ensure_capacity(self.request_id,end):
            raise RuntimeError("paged KV cache has no room for this step")

        positions = torch.arange(start, end, device=input_ids.device)
        output = self.model(
            input_ids=input_ids,
            cache_position=positions,
            use_cache=False,
            logits_to_keep=1,
            paged_runner=self,
        )
        self.num_tokens = end
        return output.logits