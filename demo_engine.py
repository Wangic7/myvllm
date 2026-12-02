import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL_ID, PROMPT, greedy_generate
from engine import Engine
from qwen3_paged_runner import PagedQwen3Runner


def main():
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="eager",
        use_safetensors=True,
        local_files_only=True,
    ).to("cuda").eval()

    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    cases = {
        "A": (PROMPT, 6),
        "B": ("The largest planet in the solar system is", 2),
    }
    prompts = {}
    expected = {}
    for request_id, (text, limit) in cases.items():
        input_ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
        prompts[request_id] = input_ids[0].tolist()
        reference = greedy_generate(model, input_ids, limit, eos_ids, use_cache=True)
        expected[request_id] = reference[0, input_ids.shape[1]:].tolist()

    runner = PagedQwen3Runner(model, num_blocks=8, block_size=4)
    engine = Engine(runner, max_running=2, eos_token_ids=eos_ids)

    engine.submit("A", prompts["A"], max_new_tokens=cases["A"][1])
    print("Round 1 (A submitted)")
    if engine.step(trace=True):
        raise RuntimeError("A finished before B could join the demo")

    engine.submit("B", prompts["B"], max_new_tokens=cases["B"][1])
    print("Submitted B after A's first token.")

    actual = {}
    max_rounds = sum(limit for _, limit in cases.values())
    for round_no in range(2, max_rounds + 1):
        print(f"Round {round_no}")
        for request in engine.step(trace=True):
            actual[request.request_id] = request.output_ids
            print(f"Finished {request.request_id}: {request.output_ids}")
        if len(actual) == len(cases):
            break

    print("Reference IDs:", expected)
    if actual != expected:
        raise AssertionError(f"Engine outputs differ from the reference: {actual}")
    for request_id, token_ids in actual.items():
        print(f"{request_id} continuation: {tokenizer.decode(token_ids, skip_special_tokens=True)}")
    print("Both Engine requests match their single-request references.")


if __name__ == "__main__":
    main()
