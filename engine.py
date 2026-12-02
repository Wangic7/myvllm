from continuous_batch import run_scheduled_step
from scheduler import Scheduler


class Engine:
    """Run tokenized requests through one runner and its KV block pool."""

    def __init__(
        self, runner, *, max_running=2, batch_policy="continuous",
        eos_token_ids=(), prefill_chunk_size=None, max_batch_tokens=None,
        reserve_full_kv=True,
    ):
        self._runner = runner
        self._scheduler = Scheduler(
            runner.blocks,
            max_running=max_running,
            batch_policy=batch_policy,
            prefill_chunk_size=prefill_chunk_size,
            max_batch_tokens=max_batch_tokens,
            reserve_full_kv=reserve_full_kv,
        )
        self._eos_token_ids = frozenset(eos_token_ids)

    def submit(self, request_id, prompt_ids, max_new_tokens):
        self._scheduler.add_request(request_id, prompt_ids, max_new_tokens)

    def step(self, *, trace=False, on_event=None, on_token=None):
        """Advance one scheduling round and return newly finished requests."""
        return run_scheduled_step(
            self._runner, self._scheduler, self._eos_token_ids,
            trace=trace, on_event=on_event, on_token=on_token,
        )
