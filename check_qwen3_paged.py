import torch
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MAX_NEW_TOKENS, MODEL_ID, PROMPT, greedy_generate
from qwen3_paged_runner import PagedQwen3Runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-size", type=int)
    args = parser.parse_args()

    if args.chunk_size is not None and args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="eager",
        use_safetensors=True,
        local_files_only=True,
    ).to("cuda").eval()

    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to("cuda")
    prompt_length = input_ids.shape[1]
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    reference = greedy_generate(
        model, input_ids, MAX_NEW_TOKENS, eos_ids, use_cache=True
    )
    reference_ids = reference[0, prompt_length:].tolist()

    runner = PagedQwen3Runner(model, num_blocks=8, block_size=4)
    chunk_size = prompt_length if args.chunk_size is None else args.chunk_size

    for start in range(0, prompt_length, chunk_size):
        end = min(start + chunk_size, prompt_length)
        chunk = input_ids[:, start:end]
        print(f"prefill: start={runner.num_tokens}, end={end}, input={chunk.shape[1]}")
        logits = runner.forward(chunk)

    paged_ids = []
    for step in range(MAX_NEW_TOKENS):
        next_input = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        token_id = next_input.item()
        paged_ids.append(token_id)

        if token_id in eos_ids or step == MAX_NEW_TOKENS - 1:
            break

        if step == 0:
            print(f"decode: start={runner.num_tokens}, input={next_input.shape[1]}")
        logits = runner.forward(next_input)

    print("Paged block table:", runner.blocks.block_table(runner.request_id))
    print("Transformers KV IDs:", reference_ids)
    print("Paged KV IDs:       ", paged_ids)
    assert paged_ids == reference_ids, "Paged generation differs from the reference"
    print("Qwen3 paged KV matches Transformers.")


if __name__ == "__main__":
    main()