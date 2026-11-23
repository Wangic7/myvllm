import torch
from torch.nn import functional as F

def paged_attention(query, cache, request_id, query_start):
    """Run single-request attention after K and V have been written."""
    if query_start < 0 or query.ndim != 3 or query.shape[0] == 0:
        raise ValueError("expected a non-empty query and a non-negative start")
    query_length, query_heads, head_dim = query.shape
    kv_heads = cache.keys.shape[1]
    if head_dim != cache.keys.shape[2] or query_heads == 0 or query_heads % kv_heads:
        raise ValueError("query head count and head dimension must match the cache")
    if query.device != cache.keys.device or query.dtype != cache.keys.dtype:
        raise ValueError("query must match the cache device and dtype")

    kv_length = query_start + query_length
    keys, values = cache.read(request_id,kv_length)

    repeats = query_heads // kv_heads
    if repeats > 1:
        keys = keys.repeat_interleave(repeats,dim=1)
        values = values.repeat_interleave(repeats,dim=1)

    key_positions = torch.arange(kv_length,device=query.device)
    query_positions = key_positions[query_start:]
    mask = key_positions[None,:] <= query_positions[:,None]

    q = query.transpose(0,1).unsqueeze(0)
    k = keys.transpose(0,1).unsqueeze(0)
    v = values.transpose(0,1).unsqueeze(0)
    output = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.0)
    return output.squeeze(0).transpose(0,1)