import pytest
from qw.scheduler import Sequence, ContinuousBatchingScheduler

def test_sequence_creation():
    seq = Sequence(request_id="req-1", prompt_tokens=[1, 2, 3])
    assert seq.num_tokens == 3
    assert seq.all_tokens == [1, 2, 3]
    seq.generated_tokens.append(4)
    assert seq.num_tokens == 4
    assert seq.all_tokens == [1, 2, 3, 4]

def test_scheduler_add_and_step():
    scheduler = ContinuousBatchingScheduler(max_blocks=10, block_size=4, max_batch_size=2)
    scheduler.add_request("req-1", [1, 2, 3]) # needs 1 block
    scheduler.add_request("req-2", [1, 2, 3, 4, 5]) # needs 2 blocks
    
    active = scheduler.step()
    assert len(active) == 2
    assert active[0].request_id == "req-1"
    assert active[1].request_id == "req-2"
    
    assert len(active[0].block_table) == 1
    assert len(active[1].block_table) == 2
    
    assert len(scheduler.pending_queue) == 0

def test_scheduler_memory_limits():
    scheduler = ContinuousBatchingScheduler(max_blocks=2, block_size=4, max_batch_size=2)
    scheduler.add_request("req-1", [1, 2, 3, 4, 5]) # needs 2 blocks
    scheduler.add_request("req-2", [1, 2, 3]) # needs 1 block
    
    active = scheduler.step()
    assert len(active) == 1
    assert active[0].request_id == "req-1"
    assert len(scheduler.pending_queue) == 1

def test_scheduler_step_token_generation_allocation():
    scheduler = ContinuousBatchingScheduler(max_blocks=10, block_size=2, max_batch_size=2)
    scheduler.add_request("req-1", [1, 2])
    
    active = scheduler.step()
    seq = active[0]
    assert len(seq.block_table) == 1
    
    seq.generated_tokens.append(3)
    scheduler.step()
    assert len(seq.block_table) == 2
    
    seq.generated_tokens.append(4)
    scheduler.step()
    assert len(seq.block_table) == 2

def test_scheduler_finish_sequence():
    scheduler = ContinuousBatchingScheduler(max_blocks=10, block_size=4, max_batch_size=2)
    scheduler.add_request("req-1", [1, 2, 3])
    scheduler.step()
    
    assert len(scheduler.free_blocks) == 9
    assert len(scheduler.free_batch_slots) == 1
    
    scheduler.finish_sequence("req-1")
    assert len(scheduler.active_batch) == 0
    assert len(scheduler.free_blocks) == 10
    assert len(scheduler.free_batch_slots) == 2
