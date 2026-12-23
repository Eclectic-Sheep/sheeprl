"""The replay buffer that a run loads from a checkpoint (`load_replay_buffer`): a memory-mapped one is copied to the
directory of the run."""

import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sheeprl.data.buffers import (
    EnvIndependentReplayBuffer,
    EpisodeBuffer,
    ReplayBuffer,
    SequentialReplayBuffer,
    load_replay_buffer,
)
from sheeprl.utils.memmap import copied_on_pickle

# The steps of every environment that a buffer holds
SIZE = 8
BUFFERS = {
    "transitions": lambda **kwargs: ReplayBuffer(SIZE, n_envs=2, **kwargs),
    "sequences": lambda **kwargs: SequentialReplayBuffer(SIZE, n_envs=2, **kwargs),
    "environments": lambda **kwargs: EnvIndependentReplayBuffer(
        SIZE, n_envs=2, buffer_cls=SequentialReplayBuffer, **kwargs
    ),
    # The episodes of all the environments share its storage
    "episodes": lambda **kwargs: EpisodeBuffer(2 * SIZE, minimum_episode_length=1, n_envs=2, **kwargs),
}


def process(rank=0, world_size=1):
    return SimpleNamespace(global_rank=rank, world_size=world_size, print=lambda *args: None)


def add(rb, steps, first_value):
    """Add `steps` steps (episodes of 2 steps) of 2 environments, whose observations count from `first_value`."""
    ends = np.zeros((steps, 2, 1), np.float32)
    ends[1::2] = 1
    rb.add(
        {
            "observations": first_value + np.arange(2 * steps, dtype=np.float32).reshape(steps, 2, 1),
            "terminated": ends,
            "truncated": np.zeros_like(ends),
        }
    )


def observations(rb):
    """The observations that the buffer holds, sorted."""
    if isinstance(rb, EpisodeBuffer):
        held = [episode["observations"] for episode in rb.buffer]
    else:
        buffers = rb.buffer if isinstance(rb, EnvIndependentReplayBuffer) else [rb]
        held = [np.array(b["observations"])[: SIZE if b.full else b._pos] for b in buffers]
    return np.sort(np.concatenate([np.asarray(x).reshape(-1) for x in held]))


def files(rb):
    """The files of the arrays of the buffer."""
    if isinstance(rb, EpisodeBuffer):
        arrays = list(rb._storage.values())
    else:
        buffers = rb.buffer if isinstance(rb, EnvIndependentReplayBuffer) else [rb]
        arrays = [v for b in buffers for v in b.buffer.values()]
    return [Path(v.filename) for v in arrays]


@pytest.mark.parametrize("copied", [False, True], ids=["reference", "copy"])
@pytest.mark.parametrize("steps", [4, 12], ids=["not full", "full"])
@pytest.mark.parametrize("name", list(BUFFERS))
def test_the_runs_resumed_from_one_checkpoint_have_their_own_memory_mapped_files(tmp_path, name, steps, copied):
    # They wrote in the files of the run that saved the checkpoint, and each one read the steps of the others
    first = BUFFERS[name](memmap=True, memmap_dir=tmp_path / "first")
    add(first, steps, 0)
    with copied_on_pickle(copied):
        checkpoint = pickle.dumps(first)
    at_the_checkpoint = observations(first)
    # The first run goes on after the checkpoint
    add(first, 2, 1000)
    at_the_end = observations(first)
    # With the data of the checkpoint, or the ones that its files have now
    expected = at_the_checkpoint if copied else observations(pickle.loads(checkpoint))

    runs = [load_replay_buffer(process(), [pickle.loads(checkpoint)], tmp_path / run) for run in ("second", "third")]
    for run, rb in zip(("second", "third"), runs):
        assert np.array_equal(observations(rb), expected)
        assert len(files(rb)) > 0 and all((tmp_path / run).resolve() in file.parents for file in files(rb))
    for i, rb in enumerate(runs):
        add(rb, 2, 2000 + 100 * i)
    for i, rb in enumerate(runs):
        held = observations(rb)
        assert np.array_equal(held[held >= 2000], 2000 + 100 * i + np.arange(4))
    assert np.array_equal(observations(first), at_the_end)


@pytest.mark.parametrize("name", list(BUFFERS))
def test_a_memory_mapped_buffer_is_not_copied_to_a_full_disk(tmp_path, monkeypatch, name):
    # The write of a memory-mapped file that doesn't fit on the disk would kill the process without an error
    first = BUFFERS[name](memmap=True, memmap_dir=tmp_path / "first")
    add(first, 4, 0)
    # 4 steps of 2 environments of 3 float32: only the rows written so far
    needed = 4 * 2 * 3 * 4
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=needed - 1))
    with pytest.raises(RuntimeError, match="set `buffer.memmap_dir` to a directory of another disk"):
        load_replay_buffer(process(), [pickle.loads(pickle.dumps(first))], tmp_path / "second")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=needed))
    load_replay_buffer(process(), [pickle.loads(pickle.dumps(first))], tmp_path / "second")


@pytest.mark.parametrize("name", list(BUFFERS))
def test_an_empty_memory_mapped_buffer_and_one_in_memory_are_loaded(tmp_path, name):
    empty = BUFFERS[name](memmap=True, memmap_dir=tmp_path / "first")
    rb = load_replay_buffer(process(), [pickle.loads(pickle.dumps(empty))], tmp_path / "second")
    add(rb, 2, 0)
    assert all((tmp_path / "second").resolve() in file.parents for file in files(rb))
    in_memory = BUFFERS[name]()
    add(in_memory, 4, 0)
    assert load_replay_buffer(process(), [in_memory], tmp_path / "third") is in_memory
    assert not (tmp_path / "third").exists()


def test_every_process_loads_its_own_buffer(tmp_path):
    saved = []
    for rank in range(2):
        rb = BUFFERS["transitions"](memmap=True, memmap_dir=tmp_path / f"first_{rank}")
        add(rb, 4, 100 * rank)
        saved.append(rb)
    for rank in range(2):
        rb = load_replay_buffer(process(rank, 2), saved, tmp_path / f"second_{rank}")
        assert np.array_equal(observations(rb), 100 * rank + np.arange(8))
    with pytest.raises(RuntimeError, match="Given 2, but 3 processes are instantiated"):
        load_replay_buffer(process(0, 3), saved, tmp_path / "third")
