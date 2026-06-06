from dataclasses import dataclass, field
from typing import List, Optional
import math


@dataclass
class Sequence:
    """Represents a single user generation request."""

    request_id: str
    prompt_tokens: List[int]
    generated_tokens: List[int] = field(default_factory=list)
    block_table: List[int] = field(default_factory=list)
    is_finished: bool = False
    batch_idx: int = -1

    @property
    def all_tokens(self) -> List[int]:
        return self.prompt_tokens + self.generated_tokens

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_tokens) + len(self.generated_tokens)


class ContinuousBatchingScheduler:
    """
    Manages continuous batching and Paged KV Cache memory block allocation.
    """

    def __init__(self, max_blocks: int, block_size: int, max_batch_size: int):
        self.max_blocks = max_blocks
        self.block_size = block_size
        self.max_batch_size = max_batch_size

        # Memory pool: a list of free block indices
        self.free_blocks: List[int] = list(range(max_blocks))

        # Queues
        self.pending_queue: List[Sequence] = []
        self.active_batch: List[Sequence] = []

        # Batch slot management for recurrent states
        self.free_batch_slots: List[int] = list(range(max_batch_size))

    def add_request(self, request_id: str, prompt_tokens: List[int]):
        """Adds a new request to the pending queue."""
        seq = Sequence(request_id=request_id, prompt_tokens=prompt_tokens)
        self.pending_queue.append(seq)

    def _allocate_blocks(self, num_blocks_needed: int) -> Optional[List[int]]:
        """Attempts to allocate a specific number of blocks from the free pool."""
        if len(self.free_blocks) < num_blocks_needed:
            return None  # Out of Memory

        allocated = []
        for _ in range(num_blocks_needed):
            allocated.append(self.free_blocks.pop(0))
        return allocated

    def free_sequence(self, seq: Sequence):
        """Frees all blocks and batch slots associated with a finished sequence."""
        self.free_blocks.extend(seq.block_table)
        seq.block_table = []
        if seq.batch_idx != -1:
            self.free_batch_slots.append(seq.batch_idx)
            seq.batch_idx = -1
        seq.is_finished = True

    def step(self) -> List[Sequence]:
        """
        Moves pending requests to the active batch if memory allows,
        and allocates memory for the next generation step.
        Returns the active batch to be processed by the engine.
        """
        # 1. Try to schedule new requests from the pending queue
        while (
            self.pending_queue
            and len(self.active_batch) < self.max_batch_size
            and self.free_batch_slots
        ):
            seq = self.pending_queue[0]
            blocks_needed = math.ceil(len(seq.prompt_tokens) / self.block_size)

            allocated_blocks = self._allocate_blocks(blocks_needed)
            if allocated_blocks is None:
                # Not enough memory to schedule this request right now
                break

            seq.block_table.extend(allocated_blocks)
            seq.batch_idx = self.free_batch_slots.pop(0)
            self.active_batch.append(self.pending_queue.pop(0))

        # 2. Check memory for existing active requests that are crossing block boundaries
        # In a real engine, we might preempt/swap requests if we run completely out of memory,
        # but for this minimal version we just allocate if available.
        for seq in self.active_batch:
            blocks_needed = math.ceil(seq.num_tokens / self.block_size)
            if blocks_needed > len(seq.block_table):
                # We need exactly 1 more block for the next generated token
                new_block = self._allocate_blocks(1)
                if new_block:
                    seq.block_table.extend(new_block)
                else:
                    # OOM edge case: we would pause the sequence here in a production setting.
                    pass

        return self.active_batch

    def finish_sequence(self, request_id: str):
        """Marks a sequence as finished, freeing its memory and removing it from the active batch."""
        for seq in self.active_batch:
            if seq.request_id == request_id:
                self.free_sequence(seq)
                self.active_batch.remove(seq)
                break
