from collections import deque
from dataclasses import dataclass, field

@dataclass
class Request:
    request_id: str
    prompt_ids: tuple[int,...]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)
    prefill_done: int = 0

    def max_cache_tokens(self):
        return len(self.prompt_ids) + self.max_new_tokens - 1

    def next_input(self,prefill_chunk_size=None):
        if self.output_ids:
            start = len(self.prompt_ids) + len(self.output_ids) - 1
            return start,(self.output_ids[-1],)

        start = self.prefill_done
        end = len(self.prompt_ids)
        if prefill_chunk_size is not None:
            end = min(start + prefill_chunk_size,end)
        return start,self.prompt_ids[start:end]

class Scheduler:
    def __init__(self, blocks, max_running, batch_policy="continuous",*,prefill_chunk_size=None,max_batch_tokens=None, reserve_full_kv=True,):
        if max_running <= 0:
            raise ValueError("max_running must be positive")
        if batch_policy not in ("continuous", "fixed"):
            raise ValueError("batch_policy must be continuous or fixed")

        if prefill_chunk_size is not None and prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be positive")
        if max_batch_tokens is not None and (
            not isinstance(max_batch_tokens,int) or max_batch_tokens <= 0
        ):
            raise ValueError("max_batch_tokens must be a positive integer")
        self.reserve_full_kv = reserve_full_kv
        self.max_batch_tokens = max_batch_tokens
        self.prefill_chunk_size = prefill_chunk_size
        self.batch_policy = batch_policy
        self.blocks = blocks
        self.max_running = max_running
        self._waiting = deque()
        self._running = {}
        self._live_ids = set()
        self._step_plan = {}

    def add_request(self, request_id, prompt_ids, max_new_tokens):
        if request_id in self._live_ids:
            raise ValueError(f"duplicate request ID: {request_id}")

        request = Request(request_id,tuple(prompt_ids),max_new_tokens)
        if not request.prompt_ids or max_new_tokens <= 0:
            raise ValueError("expected a non-empty peompt and positive max_new_tokens")
        required_slots = request.max_cache_tokens()
        pool_slots = self.blocks.num_blocks * self.blocks.block_size
        if required_slots > pool_slots:
            raise ValueError(
                f"Request {request_id!r} needs {required_slots} KV token slots. "
                f"The pool has {pool_slots}."
            )

        self._waiting.append(request)
        self._live_ids.add(request_id)

    def schedule(self):
        if self._step_plan:
            raise RuntimeError("apply the previous step's outputs first")

        committed_blocks = 0
        if not self.reserve_full_kv:
            committed_blocks = sum(
                self.blocks.required_blocks(request.max_cache_tokens())
                for request in self._running.values()
            )

        can_admit = self.batch_policy == "continuous" or not self._running
        while can_admit and self._waiting and len(self._running) < self.max_running:
            request = self._waiting[0]
            max_tokens = request.max_cache_tokens()
            if self.reserve_full_kv:
                if not self.blocks.ensure_capacity(request.request_id, max_tokens):
                    break
            else:
                needed = self.blocks.required_blocks(max_tokens)
                if committed_blocks + needed > self.blocks.num_blocks:
                    break
                committed_blocks += needed

            self._waiting.popleft()
            self._running[request.request_id] = request
        if self.max_batch_tokens is not None:
            plan = self._plan_with_token_budget()
        else:
            plan = {
                request_id: request.next_input(self.prefill_chunk_size)
                for request_id, request in self._running.items()
            }

        if not self.reserve_full_kv:
            for request_id, (start, token_ids) in plan.items():
                required = start + len(token_ids)
                if not self.blocks.ensure_capacity(request_id, required):
                    raise RuntimeError("KV block pool cannot fit the scheduled step")
        self._step_plan = plan
        return self._step_plan.copy()

    def _plan_with_token_budget(self):
        plan = {}
        remaining = self.max_batch_tokens
        for request_id,request in self._running.items():
            if request.output_ids:
                plan[request_id] = request.next_input()
                remaining -= 1
                if remaining == 0:
                    return plan
        for request_id,request in self._running.items():
            if request.output_ids:
                continue
            chunk_size = remaining
            if self.prefill_chunk_size is not None:
                chunk_size = min(chunk_size, self.prefill_chunk_size)
            start, token_ids = request.next_input(chunk_size)
            plan[request_id] = (start,token_ids)
            remaining -= len(token_ids)
            if remaining == 0:
                break
        return plan
    def is_prefill(self,request_id):
        return not self._running[request_id].output_ids

    def expects_token(self, request_id):
        start,token_ids = self._step_plan[request_id]
        prompt_length = len(self._running[request_id].prompt_ids)
        return start + len(token_ids) >= prompt_length
    def apply_outputs(self, outputs, eos_token_ids=()):
        expected = {
            request_id
            for request_id in self._step_plan
            if self.expects_token(request_id)
        }
        if not self._step_plan or outputs.keys() != expected:
            raise ValueError("expected outputs from token-producing requests")

        for request_id,(start,token_ids) in self._step_plan.items():
            if self.is_prefill(request_id):
                self._running[request_id].prefill_done = start + len(token_ids)
        finished = []
        for request_id, token_id in outputs.items():
            request = self._running[request_id]
            request.output_ids.append(token_id)
            if token_id in eos_token_ids or len(request.output_ids) == request.max_new_tokens:
                self.blocks.release(request_id)
                self._live_ids.remove(request_id)
                finished.append(self._running.pop(request_id))

        self._step_plan = {}
        return finished