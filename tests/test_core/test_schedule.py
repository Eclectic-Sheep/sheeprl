"""Characterization tests of `TrainSchedule`: the numbers it gives over representative configurations, pinned so that
a rewrite of the class can be checked to give exactly the same ones."""

import warnings

import pytest

from sheeprl.core import TrainSchedule
from sheeprl.utils.utils import dotdict


def make_cfg(
    num_envs=2,
    total_steps=40,
    learning_starts=10,
    replay_ratio=0.5,
    pretrain_steps=0,
    sequence_length=None,
    replay_context=None,
    buffer_checkpoint=True,
    dry_run=False,
    run_benchmarks=False,
    log_level=0,
    log_every=16,
    checkpoint_every=0,
):
    algo = {
        "total_steps": total_steps,
        "learning_starts": learning_starts,
        "replay_ratio": replay_ratio,
        "per_rank_pretrain_steps": pretrain_steps,
        "per_rank_sequence_length": sequence_length,
    }
    if replay_context is not None:
        algo["replay_context"] = replay_context
    return dotdict(
        {
            "env": {"num_envs": num_envs},
            "buffer": {"checkpoint": buffer_checkpoint},
            "algo": algo,
            "dry_run": dry_run,
            "run_benchmarks": run_benchmarks,
            "metric": {"log_level": log_level, "log_every": log_every},
            "checkpoint": {"every": checkpoint_every},
        }
    )


def observe(cfg, world_size=1, steps_per_iteration=1, checkpoint=None, off_policy=False):
    """What a run does with the schedule of these arguments.

    `actions` has one letter per step of the environments of every iteration of the run, in the order the collector
    plays them: `R` when it plays random actions (`warmup`), `P` when it plays the policy. `gradient_steps` has the
    gradient steps of every iteration of the run, asked in order once each, as the training loop does.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        schedule = TrainSchedule(cfg, world_size, steps_per_iteration, checkpoint, off_policy)
    iterations = list(schedule.iterations())
    step_policy_steps = [
        (i - 1) * schedule.policy_steps_per_iter + k * schedule.policy_steps_per_step
        for i in iterations
        for k in range(steps_per_iteration)
    ]
    return {
        "policy_steps_per_step": schedule.policy_steps_per_step,
        "policy_steps_per_iter": schedule.policy_steps_per_iter,
        "total_iters": schedule.total_iters,
        "start_iter": schedule.start_iter,
        "policy_step": schedule.policy_step,
        "gradient_step": schedule.gradient_step,
        "off_policy": schedule.off_policy,
        # Off-policy only
        "train_starts": getattr(schedule, "train_starts", None),
        "ratio": schedule.ratio.state_dict() if schedule.ratio is not None else None,
        "actions": "".join("R" if schedule.warmup(p) else "P" for p in step_policy_steps),
        "gradient_steps": [schedule.gradient_steps(i) for i in iterations],
        "warnings": [str(w.message) for w in caught],
    }


CASES = {
    # 2 envs, 4 steps per iteration: 8 policy steps per iteration
    "on_policy": dict(cfg=make_cfg(total_steps=100), steps_per_iteration=4),
    "on_policy_world_size_2": dict(cfg=make_cfg(total_steps=100), world_size=2, steps_per_iteration=4),
    "on_policy_resumed": dict(
        cfg=make_cfg(total_steps=100),
        world_size=2,
        steps_per_iteration=4,
        checkpoint={"iter_num": 3 * 2, "per_rank_gradient_steps": 30},
    ),
    "on_policy_dry_run": dict(cfg=make_cfg(total_steps=1000, dry_run=True), steps_per_iteration=4),
    "on_policy_interval_warnings": dict(
        cfg=make_cfg(total_steps=100, log_level=1, log_every=12, checkpoint_every=20), steps_per_iteration=4
    ),
    # 2 envs, 1 step per iteration: 2 policy steps per iteration
    "off_policy": dict(cfg=make_cfg(), off_policy=True),
    "off_policy_learning_starts_rounded_down": dict(
        cfg=make_cfg(learning_starts=11, replay_ratio=0.25), world_size=2, off_policy=True
    ),
    "off_policy_no_learning_starts": dict(cfg=make_cfg(learning_starts=0, replay_ratio=0.25), off_policy=True),
    "off_policy_zero_replay_ratio": dict(cfg=make_cfg(replay_ratio=0.0), off_policy=True),
    "off_policy_sequence_longer_than_learning_starts": dict(
        cfg=make_cfg(learning_starts=4, sequence_length=5, replay_ratio=1.0), off_policy=True
    ),
    "off_policy_sequence_shorter_than_learning_starts": dict(
        cfg=make_cfg(learning_starts=10, sequence_length=3, replay_ratio=1.0), off_policy=True
    ),
    "off_policy_sequence_and_replay_context": dict(
        cfg=make_cfg(learning_starts=4, sequence_length=5, replay_context=2, replay_ratio=1.0), off_policy=True
    ),
    "off_policy_sequence_several_steps_per_iteration": dict(
        cfg=make_cfg(learning_starts=0, sequence_length=5, total_steps=60), steps_per_iteration=3, off_policy=True
    ),
    "off_policy_pretrain": dict(cfg=make_cfg(replay_ratio=0.25, pretrain_steps=100), off_policy=True),
    "off_policy_world_size_2": dict(
        cfg=make_cfg(learning_starts=8, replay_ratio=1.5, total_steps=48), world_size=2, off_policy=True
    ),
    "off_policy_run_benchmarks": dict(
        cfg=make_cfg(learning_starts=4, replay_ratio=3.0, pretrain_steps=7, run_benchmarks=True), off_policy=True
    ),
    "off_policy_dry_run": dict(cfg=make_cfg(learning_starts=1000, pretrain_steps=100, dry_run=True), off_policy=True),
    "off_policy_dry_run_sequence": dict(
        cfg=make_cfg(sequence_length=3, replay_ratio=1.0, dry_run=True), off_policy=True
    ),
    "off_policy_interval_warnings": dict(
        cfg=make_cfg(log_level=1, log_every=5, checkpoint_every=7), world_size=2, off_policy=True
    ),
    # Resumed from the checkpoint of iteration 8 of `off_policy` (training since iteration 5)
    "off_policy_resumed_with_buffer": dict(
        cfg=make_cfg(),
        checkpoint={"iter_num": 8, "per_rank_gradient_steps": 4, "ratio": {"_ratio": 0.5, "_prev": 8.0}},
        off_policy=True,
    ),
    # Resumed from the checkpoint of iteration 3 of `off_policy` (still playing random actions)
    "off_policy_resumed_with_buffer_during_warmup": dict(
        cfg=make_cfg(),
        checkpoint={"iter_num": 3, "per_rank_gradient_steps": 0, "ratio": {"_ratio": 0.5, "_prev": None}},
        off_policy=True,
    ),
    # A checkpoint whose ratio counted its steps from another start: realigned, with a warning
    "off_policy_resumed_with_a_misaligned_ratio": dict(
        cfg=make_cfg(),
        checkpoint={"iter_num": 8, "per_rank_gradient_steps": 4, "ratio": {"_ratio": 0.5, "_prev": 16.0}},
        off_policy=True,
    ),
    # Resumed from the checkpoint of iteration 8 of `off_policy_pretrain`, without its buffer: it fills a new one
    "off_policy_resumed_without_buffer": dict(
        cfg=make_cfg(replay_ratio=0.25, pretrain_steps=100, buffer_checkpoint=False),
        checkpoint={"iter_num": 8, "per_rank_gradient_steps": 101, "ratio": {"_ratio": 0.25, "_prev": 6.0}},
        off_policy=True,
    ),
    "off_policy_resumed_without_buffer_during_warmup": dict(
        cfg=make_cfg(buffer_checkpoint=False),
        checkpoint={"iter_num": 3, "per_rank_gradient_steps": 0, "ratio": {"_ratio": 0.5, "_prev": None}},
        off_policy=True,
    ),
    "off_policy_resumed_without_buffer_with_sequences": dict(
        cfg=make_cfg(learning_starts=0, sequence_length=4, buffer_checkpoint=False),
        checkpoint={"iter_num": 6, "per_rank_gradient_steps": 3, "ratio": {"_ratio": 0.5, "_prev": 6.0}},
        off_policy=True,
    ),
    # Resumed from the checkpoint of iteration 5 of `off_policy_world_size_2`, saved by 2 processes
    "off_policy_world_size_2_resumed_with_buffer": dict(
        cfg=make_cfg(learning_starts=8, replay_ratio=1.5, total_steps=48),
        world_size=2,
        checkpoint={"iter_num": 5 * 2, "per_rank_gradient_steps": 12, "ratio": {"_ratio": 1.5, "_prev": 8.0}},
        off_policy=True,
    ),
}

EXPECTED = {
    "on_policy": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 8,
        "total_iters": 12,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": False,
        "train_starts": None,
        "ratio": None,
        "actions": "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [None, None, None, None, None, None, None, None, None, None, None, None],
        "warnings": [],
    },
    "on_policy_world_size_2": {
        "policy_steps_per_step": 4,
        "policy_steps_per_iter": 16,
        "total_iters": 6,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": False,
        "train_starts": None,
        "ratio": None,
        "actions": "PPPPPPPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [None, None, None, None, None, None],
        "warnings": [],
    },
    "on_policy_resumed": {
        "policy_steps_per_step": 4,
        "policy_steps_per_iter": 16,
        "total_iters": 6,
        "start_iter": 4,
        "policy_step": 48,
        "gradient_step": 30,
        "off_policy": False,
        "train_starts": None,
        "ratio": None,
        "actions": "PPPPPPPPPPPP",
        "gradient_steps": [None, None, None],
        "warnings": [],
    },
    "on_policy_dry_run": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 8,
        "total_iters": 1,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": False,
        "train_starts": None,
        "ratio": None,
        "actions": "PPPP",
        "gradient_steps": [None],
        "warnings": [],
    },
    "on_policy_interval_warnings": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 8,
        "total_iters": 12,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": False,
        "train_starts": None,
        "ratio": None,
        "actions": "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [None, None, None, None, None, None, None, None, None, None, None, None],
        "warnings": [
            (
                "The metric.log_every parameter (12) is not a multiple of the policy_steps_per_iter value (8), so "
                "the metrics will be logged at the nearest greater multiple of the policy_steps_per_iter value."
            ),
            (
                "The checkpoint.every parameter (20) is not a multiple of the policy_steps_per_iter value (8), so "
                "the checkpoint will be saved at the nearest greater multiple of the policy_steps_per_iter value."
            ),
        ],
    },
    "off_policy": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "RRRRRPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [],
    },
    "off_policy_learning_starts_rounded_down": {
        "policy_steps_per_step": 4,
        "policy_steps_per_iter": 4,
        "total_iters": 10,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 2,
        "ratio": {"_ratio": 0.25, "_prev": None},
        "actions": "RRPPPPPPPP",
        "gradient_steps": [0, 0, 0, 1, 0, 1, 0, 1, 0, 1],
        "warnings": [],
    },
    "off_policy_no_learning_starts": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 1,
        "ratio": {"_ratio": 0.25, "_prev": None},
        "actions": "PPPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "warnings": [],
    },
    "off_policy_zero_replay_ratio": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 0.0, "_prev": None},
        "actions": "RRRRRPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "warnings": [],
    },
    "off_policy_sequence_longer_than_learning_starts": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 1.0, "_prev": None},
        "actions": "RRPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        "warnings": [
            (
                "The training starts after 10 policy steps, not after `algo.learning_starts=4`: it samples sequences "
                "of `algo.per_rank_sequence_length=5` steps of every environment"
            ),
        ],
    },
    "off_policy_sequence_shorter_than_learning_starts": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 1.0, "_prev": None},
        "actions": "RRRRRPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        "warnings": [],
    },
    "off_policy_sequence_and_replay_context": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 7,
        "ratio": {"_ratio": 1.0, "_prev": None},
        "actions": "RRPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
        "warnings": [
            (
                "The training starts after 14 policy steps, not after `algo.learning_starts=4`: it samples sequences "
                "of `algo.per_rank_sequence_length=7` steps of every environment"
            ),
        ],
    },
    "off_policy_sequence_several_steps_per_iteration": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 6,
        "total_iters": 10,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 2,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "PPPPPPPPPPPPPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        "warnings": [
            (
                "The training starts after 12 policy steps, not after `algo.learning_starts=0`: it samples sequences "
                "of `algo.per_rank_sequence_length=5` steps of every environment"
            ),
        ],
    },
    "off_policy_pretrain": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 0.25, "_prev": None},
        "actions": "RRRRRPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 100, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
        "warnings": [],
    },
    "off_policy_world_size_2": {
        "policy_steps_per_step": 4,
        "policy_steps_per_iter": 4,
        "total_iters": 12,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 2,
        "ratio": {"_ratio": 1.5, "_prev": None},
        "actions": "RRPPPPPPPPPP",
        "gradient_steps": [0, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        "warnings": [],
    },
    "off_policy_run_benchmarks": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 2,
        "ratio": {"_ratio": 3.0, "_prev": None},
        "actions": "RRPPPPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [],
    },
    "off_policy_dry_run": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 1,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 1,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "P",
        "gradient_steps": [1],
        "warnings": [],
    },
    "off_policy_dry_run_sequence": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 3,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 3,
        "ratio": {"_ratio": 1.0, "_prev": None},
        "actions": "PPP",
        "gradient_steps": [0, 0, 2],
        "warnings": [],
    },
    "off_policy_interval_warnings": {
        "policy_steps_per_step": 4,
        "policy_steps_per_iter": 4,
        "total_iters": 10,
        "start_iter": 1,
        "policy_step": 0,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 2,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "RRPPPPPPPP",
        "gradient_steps": [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [
            (
                "The metric.log_every parameter (5) is not a multiple of the policy_steps_per_iter value (4), so the "
                "metrics will be logged at the nearest greater multiple of the policy_steps_per_iter value."
            ),
            (
                "The checkpoint.every parameter (7) is not a multiple of the policy_steps_per_iter value (4), so the "
                "checkpoint will be saved at the nearest greater multiple of the policy_steps_per_iter value."
            ),
        ],
    },
    "off_policy_resumed_with_buffer": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 9,
        "policy_step": 16,
        "gradient_step": 4,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 0.5, "_prev": 8.0},
        "actions": "PPPPPPPPPPPP",
        "gradient_steps": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [],
    },
    "off_policy_resumed_with_buffer_during_warmup": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 4,
        "policy_step": 6,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "RRPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [],
    },
    "off_policy_resumed_with_a_misaligned_ratio": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 9,
        "policy_step": 16,
        "gradient_step": 4,
        "off_policy": True,
        "train_starts": 5,
        "ratio": {"_ratio": 0.5, "_prev": 8.0},
        "actions": "PPPPPPPPPPPP",
        "gradient_steps": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [
            (
                "The replay ratio of the checkpoint counted 16.0 steps, but the run resumes after 8.0: it continues "
                "from 8.0 instead of doing 0 gradient steps at once"
            ),
        ],
    },
    "off_policy_resumed_without_buffer": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 9,
        "policy_step": 16,
        "gradient_step": 101,
        "off_policy": True,
        "train_starts": 13,
        "ratio": {"_ratio": 0.25, "_prev": None},
        "actions": "PPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 100, 0, 1, 0, 1, 0, 1, 0],
        "warnings": [],
    },
    "off_policy_resumed_without_buffer_during_warmup": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 4,
        "policy_step": 6,
        "gradient_step": 0,
        "off_policy": True,
        "train_starts": 8,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "RRPPPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [],
    },
    "off_policy_resumed_without_buffer_with_sequences": {
        "policy_steps_per_step": 2,
        "policy_steps_per_iter": 2,
        "total_iters": 20,
        "start_iter": 7,
        "policy_step": 12,
        "gradient_step": 3,
        "off_policy": True,
        "train_starts": 10,
        "ratio": {"_ratio": 0.5, "_prev": None},
        "actions": "PPPPPPPPPPPPPP",
        "gradient_steps": [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "warnings": [
            (
                "The training starts after 8 policy steps, not after `algo.learning_starts=0`: it samples sequences "
                "of `algo.per_rank_sequence_length=4` steps of every environment"
            ),
        ],
    },
    "off_policy_world_size_2_resumed_with_buffer": {
        "policy_steps_per_step": 4,
        "policy_steps_per_iter": 4,
        "total_iters": 12,
        "start_iter": 6,
        "policy_step": 20,
        "gradient_step": 12,
        "off_policy": True,
        "train_starts": 2,
        "ratio": {"_ratio": 1.5, "_prev": 8.0},
        "actions": "PPPPPPP",
        "gradient_steps": [3, 3, 3, 3, 3, 3, 3],
        "warnings": [],
    },
}


@pytest.mark.parametrize("name", list(CASES))
def test_train_schedule_characterization(name):
    assert observe(**CASES[name]) == EXPECTED[name]
