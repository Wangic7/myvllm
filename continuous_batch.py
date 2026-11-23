import torch
def run_scheduled_step(runner, scheduler, eos_token_ids=(),trace=False):
    plan = scheduler.schedule()
    if not plan:
        return []

    batches = []
    decode = {}
    for request_id,(start,token_ids) in plan.items():
        if start == 0:
            batches.append({request_id:(start,token_ids)})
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

        logits = runner.forward_batch(input_ids,rows)
        next_ids = logits[:,-1,:].argmax(dim=-1).tolist()
        outputs.update(zip(batch, next_ids))

    return scheduler.apply_outputs(outputs, eos_token_ids)