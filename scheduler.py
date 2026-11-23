from collections import deque
from dataclasses import dataclass, field

@dataclass
class Request:
    request_id: str
    prompt_ids: tuple[int,...]
    max_new_tokens: int
    output_ids: list[int] = field(default_factory=list)

    def max_cache_tokens(self):
        return len(self.prompt_ids) + self.max_new_tokens - 1

    def next_input(self):
        if self.output_ids:
            start = len(self.prompt_ids) + len(self.output_ids) - 1
            return start,(self.output_ids[-1],)
        return 0, self.prompt_ids

class Scheduler:
    def __init__(self, blocks, max_running, batch_policy="continuous"):
        if max_running <= 0:
            raise ValueError("max_running must be positive")
        if batch_policy not in ("continuous", "fixed"):
            raise ValueError("batch_policy must be continuous or fixed")

        self.batch_policy = batch_policy
        self.blocks = blocks
        self.max_running = max_running
        self._waiting = deque()
        self._running = {}
        self._live_ids = set()
        self._step_pending = False

    def add_request(self, request_id, prompt_ids, max_new_tokens):
        if request_id in self._live_ids:
            raise ValueError(f"duplicate request ID: {request_id}")

        request = Request(request_id,tuple(prompt_ids),max_new_tokens)
        if not request.prompt_ids or max_new_tokens <= 0:
            raise ValueError("expected a non-empty peompt and positive max_new_tokens")
        if request.max_cache_tokens() > self.blocks.num_blocks * self.blocks.block_size:
            raise ValueError("requset cannot fit in the KV block pool")

        self._waiting.append(request)
        self._live_ids.add(request_id)

    def schedule(self):
        if self._step_pending:
            raise RuntimeError("apply the previous step's outputs first")

        can_admit = self.batch_policy == "continuous" or not self._running
        while can_admit and self._waiting and len(self._running) < self.max_running:
            request = self._waiting[0]
            if not self.blocks.ensure_capacity(request.request_id,request.max_cache_tokens()):
                break

            self._waiting.popleft()
            self._running[request.request_id] = request

        self._step_pending = bool(self._running)
        return {
            request_id: request.next_input()
            for request_id, request in self._running.items()
        }

    def apply_outputs(self, outputs, eos_token_ids=()):
        if not self._step_pending or outputs.keys() != self._running.keys():
            raise ValueError("expected one output per rqeuest in the scheduled step")

        finished = []
        for request_id, token_id in outputs.items():
            request = self._running[request_id]
            request.output_ids.append(token_id)
            if token_id in eos_token_ids or len(request.output_ids) == request.max_new_tokens:
                self.blocks.release(request_id)
                self._live_ids.remove(request_id)
                finished.append(self._running.pop(request_id))

        self._step_pending = False
        return finished