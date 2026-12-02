from collections import deque

class BlockManager:
    def __init__(self, num_blocks,block_size):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")

        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free_blocks = deque(range(num_blocks))
        self._block_tables = {}

    def required_blocks(self, num_tokens):
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        return (num_tokens + self.block_size - 1) // self.block_size
    def ensure_capacity(self, request_id, num_tokens):
        required_blocks = self.required_blocks(num_tokens)
        table = self._block_tables.get(request_id,[])
        additional_blocks = max(0, required_blocks - len(table))

        if additional_blocks > len(self._free_blocks):
            return False

        for _ in range(additional_blocks):
            table.append(self._free_blocks.popleft())

        self._block_tables[request_id] = table
        return True

    def block_table(self, request_id):
        return tuple(self._block_tables[request_id])

    def slot_for(self, request_id, position):
        if position < 0:
            raise IndexError("position must be non-negative")
        logical_block, offset = divmod(position, self.block_size)
        physical_block = self._block_tables[request_id][logical_block]
        return physical_block * self.block_size + offset

    def release(self, request_id):
        table = self._block_tables.pop(request_id)
        self._free_blocks.extend(table)
