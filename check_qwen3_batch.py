import torch
import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer

from baseline import MODEL_ID, PROMPT, greedy_generate
from continuous_batch import run_scheduled_step
from qwen3_paged_runner import PagedQwen3Runner
from scheduler import Scheduler
from time import perf_counter
from statistics import median

def run_workload(
        runner, eos_ids, cases, prompts, policy, trace=False, *,prefill_chunk_size=None, arrivals=None, on_token=None,max_batch_tokens=None,
        reserve_full_kv=True,
):
    scheduler = Scheduler(
        runner.blocks,
        max_running=2,
        batch_policy=policy,
        prefill_chunk_size=prefill_chunk_size,
        max_batch_tokens=max_batch_tokens,
        reserve_full_kv=reserve_full_kv,
    )
    if arrivals is None:
        arrivals = {1:("A","B"),3:("C",)}
    max_rounds = max(arrivals) - 1 + sum(
        len(prompts[request_id]) + limit - 1
        for request_id, (_,limit) in cases.items()
    )
    times = {"submitted": {},"admitted": {},"first_token": {}}
    actual = {}
    def record(event, request_id,timestamp):
        times[event][request_id] = timestamp

    torch.cuda.synchronize(runner.model.device)
    started_at = perf_counter()

    for round_no in range(1,max_rounds + 1):
        if trace:
            print(f"Round {round_no}")

        new_ids = arrivals.get(round_no,())
        if new_ids:
            submitted_at = started_at if round_no == 1 else perf_counter()
            for request_id in new_ids:
                record("submitted",request_id, submitted_at)
                scheduler.add_request(request_id, prompts[request_id],cases[request_id][1])
                if trace:
                    print(f"Submitted {request_id}")
        finished = run_scheduled_step(
            runner, scheduler, eos_ids, trace=trace, on_event=record,on_token=on_token
        )
        for request in finished:
            actual[request.request_id] = request.output_ids
            if trace:
                print(f"Finished {request.request_id}: {request.output_ids}")

        if len(actual) == len(cases):
            break
    elapsed = perf_counter() - started_at
    if len(actual) != len(cases):
        raise RuntimeError("The workload did not finish all requests")
    latencies = {}
    for request_id in cases:
        submitted = times["submitted"][request_id]
        admitted = times["admitted"][request_id]
        first_token = times["first_token"][request_id]
        assert submitted <= admitted <= first_token, request_id
        latencies[request_id] = (
            (admitted - submitted) * 1000,
            (first_token - submitted) * 1000,
        )
    return actual, latencies, elapsed

def benchmark(runner, eos_ids, cases,prompts, expected, repeats=6, *,prefill_chunk_size=None):
    results = {"fixed": [],"continuous": []}

    for trial in range(repeats + 1):
        order = ("fixed","continuous")
        if trial % 2 == 1:
            order = ("continuous", "fixed")

        for policy in order:
            actual, latencies, elapsed = run_workload(
                runner, eos_ids, cases, prompts, policy,
                prefill_chunk_size=prefill_chunk_size,
            )
            assert actual == expected, f"{policy}: output IDs differ:{actual}"

            if trial > 0:
                output_tokens = sum(len(ids) for ids in actual.values())
                results[policy].append((latencies, output_tokens / elapsed))

    for policy, runs in results.items():
        print(f"\n{policy} (median of {repeats} runs)")
        print("request    queue_ms    TTFT_ms")

        for request_id in cases:
            queue_ms = median(latencies[request_id][0] for latencies, _ in runs)
            ttft_ms = median(latencies[request_id][1] for latencies, _ in runs)
            print(f"{request_id:>7} {queue_ms:>11.3f} {ttft_ms:>10.3f}")

        tokens_per_second = median(rate for _,rate in runs)
        print(f"Output throughput: {tokens_per_second:.2f} token/s")

def benchmark_prefill(runner, eos_ids, cases, prompts, expected, chunk_size, repeats=4, *, token_budgets=None,):
    if not len(prompts["A"]) <= chunk_size < len(prompts["B"]):
        raise ValueError("chunk size must cover A but split B")
    configurations = ((None, None),( chunk_size,None))
    if token_budgets is not None:
        low, high = token_budgets
        if not len(prompts["A"]) <= low < high:
            raise ValueError("budgets must be increasing and cover A's prompts")
        configurations = ((chunk_size,low),(chunk_size, high))
    arrivals = {1: ("A",),3: ("B",)}
    results = {config: [] for config in configurations}
    output_tokens = sum(len(ids) for ids in expected.values())

    for trial in range(repeats + 1):
        order = configurations if trial % 2 == 0 else configurations[::-1]
        for size, budget in order:
            a_times = []

            def record_token(request_id, timestamp):
                if request_id == "A":
                    a_times.append(timestamp)
            actual, latencies, elapsed = run_workload(
                runner, eos_ids, cases, prompts, "continuous",
                prefill_chunk_size=size, max_batch_tokens=budget,
                arrivals=arrivals, on_token=record_token,
            )
            assert actual == expected,f"chunk {size}, budget {budget}:{actual}"
            if len(a_times) < 3:
                raise RuntimeError("A must produce at least three tokens")
            gaps = [
                (later - earlier) * 1000
                for earlier, later in zip(a_times, a_times[1:])
            ]
            if trial > 0:
                results[(size, budget)].append(
                    (gaps[1], max(gaps), latencies["B"][1],output_tokens / elapsed)
                )
    print(f"Prompts tokens: A={len(prompts['A'])},B={len(prompts['B'])}")
    labels = ("A gap at B arrival","A max ITL","B TTFT")
    for (size,budget),samples in results.items():
        if budget is not None:
            label = f"token budget {budget},chunk size {size}"
        else:
            label = "full prefill" if size is None else f"chunk size {size}"
        print(f"\n{label}(median of {repeats} runs)")
        for index, name in enumerate(labels):
            value = median(sample[index] for sample in samples)
            print(f"{name}:{value:.2f} ms")
        if budget is not None:
            rate = median(sample[3] for sample in samples)
            print(f"Output throughput: {rate:.2f} token/s")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=("continuous", "fixed"), default="continuous")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark",action="store_true")
    mode.add_argument("--prefill-benchmark",action="store_true")
    mode.add_argument("--max-batch-tokens",type=int)
    parser.add_argument("--chunk-size",type=int)
    parser.add_argument("--token-budgets",type=int,nargs=2)
    parser.add_argument("--kv-on-demand", action="store_true")
    args = parser.parse_args()
    if args.token_budgets is not None and not args.prefill_benchmark:
        parser.error("--token-budgets requires --prefill-benchmark")
    if args.chunk_size is not None and args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    if args.max_batch_tokens is not None and args.max_batch_tokens <= 0:
        parser.error("--max-batch-tokens must be positive")
    if args.kv_on_demand and (args.benchmark or args.prefill_benchmark):
        parser.error("--kv-on-demand requires trace mode")
    if not (args.benchmark or args.prefill_benchmark):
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
    if args.prefill_benchmark:
        long_prompt = (
            "Earth orbits the Sun. The Moon orbits Earth. " * 80
            + "The largest planet in the solar system is"
        )
        cases = {"A":(PROMPT,16),"B":(long_prompt,4)}
    prompts = {}
    expected = {}
    for request_id, (text, limit) in cases.items():
        ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
        prompts[request_id] = ids[0].tolist()
        output = greedy_generate(model, ids, limit, eos_ids, use_cache=True)
        expected[request_id] = output[0, ids.shape[1]:].tolist()

    if args.prefill_benchmark:
        block_size = 16
        num_blocks = 0
        for request_id,(_,limit) in cases.items():
            required = len(prompts[request_id]) + limit -1
            num_blocks += (required + block_size - 1) // block_size
        runner = PagedQwen3Runner(model,num_blocks=num_blocks,block_size=block_size)
        benchmark_prefill(
            runner,eos_ids,cases,prompts,expected,
            chunk_size=args.chunk_size or 128,
            token_budgets=args.token_budgets,
        )
        return

    runner = PagedQwen3Runner(model, num_blocks=8, block_size=4)
    if args.benchmark:
        benchmark(runner, eos_ids, cases, prompts, expected,
                  prefill_chunk_size=args.chunk_size,)
        return
    actual, _, _ = run_workload(
        runner, eos_ids, cases, prompts, args.policy, trace=True,
        prefill_chunk_size=args.chunk_size,
        max_batch_tokens=args.max_batch_tokens,
        reserve_full_kv=not args.kv_on_demand,
    )

    print("Reference IDs:", expected)
    assert actual == expected, f"Batched outputs differ: {actual}"
    print("All three requests match their single-request reference.")


if __name__ == "__main__":
    main()