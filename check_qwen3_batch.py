import torch
import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL_ID, PROMPT, greedy_generate
from continuous_batch import run_scheduled_step
from qwen3_paged_runner import PagedQwen3Runner
from scheduler import Scheduler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("continuous", "fixed"), default="continuous")
    args = parser.parse_args()
    print(f"Policy: {args.policy}")
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="eager",
        local_files_only=True,
    ).to("cuda").eval()

    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    cases = {
        "A": (PROMPT, 6),
        "B": ("The largest planet in the solar system is", 2),
        "C": ("The opposite of hot is", 3),
    }
    prompts = {}
    expected = {}
    for request_id, (text, limit) in cases.items():
        ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
        prompts[request_id] = ids[0].tolist()
        output = greedy_generate(model, ids, limit, eos_ids, use_cache=True)
        expected[request_id] = output[0, ids.shape[1]:].tolist()

    runner = PagedQwen3Runner(model, num_blocks=8, block_size=4)
    scheduler = Scheduler(runner.blocks, max_running=2, batch_policy=args.policy)
    for request_id in ("A", "B"):
        scheduler.add_request(request_id, prompts[request_id], cases[request_id][1])

    actual = {}
    for step in range(sum(limit for _, limit in cases.values())):
        print(f"Round {step + 1}")

        if step == 2:
            scheduler.add_request("C", prompts["C"], cases["C"][1])
            print("Submitted C")

        for request in run_scheduled_step(runner, scheduler, eos_ids, trace=True):
            actual[request.request_id] = request.output_ids
            print(f"Finished {request.request_id}: {request.output_ids}")

        if len(actual) == len(cases):
            break

    print("Reference IDs:", expected)
    assert actual == expected, f"Batched outputs differ: {actual}"
    print("All three requests match their single-request reference.")


if __name__ == "__main__":
    main()