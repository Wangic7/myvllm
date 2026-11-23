import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from time import perf_counter

MODEL_ID = "./models/Qwen3-0.6B"
PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 16

@torch.inference_mode()
def greedy_generate(
    model, input_ids,max_new_tokens, eos_token_ids, use_cache=False,trace=False
):
    token_ids = input_ids
    step_input = input_ids
    cache = None

    for step in range(max_new_tokens):
        if trace:
            print(f"step {step + 1:02d}: input length = {step_input.shape[1]}")

        output = model(
                input_ids=step_input,
                attention_mask=torch.ones_like(token_ids),
                past_key_values=cache,
                use_cache=use_cache,
                logits_to_keep=1,
        )
        cache = output.past_key_values
        next_token = output.logits[:,-1,:].argmax(dim=-1,keepdim=True)
        token_ids = torch.cat((token_ids,next_token),dim=1)

        if next_token.item() in eos_token_ids:
            break

        step_input = next_token if use_cache else token_ids
    return token_ids

def timed_generate(model, input_ids, eos_token_ids, use_cache):
    torch.cuda.synchronize()
    started = perf_counter()
    token_ids = greedy_generate(
        model, input_ids, MAX_NEW_TOKENS, eos_token_ids,use_cache=use_cache
    )
    torch.cuda.synchronize()
    return token_ids, perf_counter() - started


def main():
    load_started = perf_counter()
    print(f"Loading {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16,
        attn_implementation="eager",
        use_safetensors=True,
    ).to("cuda").eval()
    torch.cuda.synchronize()
    print(f"Model load: {perf_counter() - load_started:.3f} s")

    input_ids = tokenizer(PROMPT,return_tensors="pt").input_ids.to("cuda")
    prompt_length = input_ids.shape[1]
    eos = model.generation_config.eos_token_id
    eos_token_ids = {eos} if isinstance(eos, int) else set(eos)

    config = GenerationConfig(
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        use_cache=False,
        eos_token_id=eos,
        pad_token_id=model.generation_config.pad_token_id,
    )

    greedy_generate(model, input_ids, 2, eos_token_ids, use_cache=False)
    greedy_generate(model, input_ids, 2, eos_token_ids, use_cache=True,trace=True)

    ours,no_cache_seconds = timed_generate(
        model, input_ids, eos_token_ids, use_cache=False
    )
    cached, cache_seconds = timed_generate(
        model, input_ids, eos_token_ids, use_cache=True
    )
    print(f"No cache: {no_cache_seconds:.3f} s")
    print(f"KV cache:  {cache_seconds:.3f} s")
    reference = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        generation_config=config,
        use_model_defaults=False,
    )

    ours = ours[:,prompt_length:]
    reference = reference[:,prompt_length:]
    print("Our token IDs:",ours[0].tolist())
    print("HF token IDs:",reference[0].tolist())
    torch.testing.assert_close(ours,reference,rtol=0,atol=0)
    torch.testing.assert_close(cached[:,prompt_length:],reference, rtol=0,atol=0)
    print("Cached token IDs match Transformers.")
    print("Greedy token IDs match Transformers.")
    print("Continuation:",tokenizer.decode(ours[0],skip_special_tokens=True))

if __name__ == "__main__":
    main()