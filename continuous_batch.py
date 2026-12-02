import torch
from time import perf_counter


def run_scheduled_step(runner, scheduler, eos_token_ids=(),trace=False, *,on_event=None,on_token=None):
    plan = scheduler.schedule()
    if trace:
        scheduled_tokens = sum(len(token_ids) for _, token_ids in plan.values())
        print(f"Scheduled input tokens: {scheduled_tokens}")
        for request_id in plan:
            block_table = scheduler.blocks.block_table(request_id)
            print(f"KV blocks for {request_id}: {len(block_table)}")
    if not plan:
        return []
    if on_event is not None:
        admitted_at = perf_counter()
    batches = []
    decode = {}
    for request_id,(start,token_ids) in plan.items():
        if scheduler.is_prefill(request_id):
            if start == 0 and on_event is not None:
                on_event("admitted",request_id, admitted_at)
            batches.append({request_id:(start, token_ids)})
        else:
            decode[request_id] = (start,token_ids)

    if decode:
        batches.append(decode)

    outputs = {}
    for batch in batches:
        rows = [(request_id,start) for request_id,(start,_) in batch.items()]
        tokens = [token_ids for _,token_ids in batch.values()]
        input_ids = torch.tensor(tokens,dtype=torch.long,device=runner.model.device)
        if trace:
            print(f"forward: shape={tuple(input_ids.shape)},rows={rows}")

        logits = runner.forward_batch(input_ids, rows)
        request_id, _ = rows[0]
        if not scheduler.expects_token(request_id):
            continue
        next_ids = logits[:,-1,:].argmax(dim=-1).tolist()
        if on_event is not None or on_token is not None:
            token_at = perf_counter()
            if on_event is not None and scheduler.is_prefill(request_id):
                on_event("first_token",request_id,token_at)
            if on_token is not None:
                for output_request_id in batch:
                    on_token(output_request_id,token_at)
        outputs.update(zip(batch,next_ids))

    return scheduler.apply_outputs(outputs, eos_token_ids)