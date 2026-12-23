"""The step bookkeeping of a run."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, Optional

from sheeprl.utils.utils import Ratio, dotdict


class TrainSchedule:
    """How many iterations a run lasts, where a resumed run starts, and, for the off-policy algorithms, when they play
    random actions and how many gradient steps every iteration does.

    The units:
    - an iteration plays `steps_per_iteration` steps in every environment of every process, then trains. The iterations
      are numbered from 1;
    - a policy step is one step of one environment. `policy_step` counts the ones of all the environments of all the
      processes (the `Collector` advances it);
    - a gradient step is one optimization step of one process. `gradient_step` counts the ones of one process (the
      training loop advances it).

    A resumed run starts from the iteration after the one of its checkpoint (saved at the end of an iteration).

    An off-policy run (`off_policy=True`) fills its replay buffer before training:
    - the iterations from 1 to `warmup_iters` play random actions: the first `algo.learning_starts` policy steps,
      rounded down to whole iterations;
    - the first training is at the end of iteration `train_starts`: the last one with random actions (iteration 1 if
      there are none), or a later one for the algorithms that sample sequences of `algo.per_rank_sequence_length` steps
      of every environment (Dreamer, plus DreamerV3.5's `algo.replay_context`), which wait until every environment has
      played that many steps;
    - from then on, every iteration does `algo.replay_ratio` gradient steps per policy step of its process (`Ratio`),
      counting the policy steps from the start of iteration `train_starts`. Iteration `train_starts` also does
      `algo.per_rank_pretrain_steps` more (the `pretrain` of DreamerV1 and DreamerV2).

    A resumed off-policy run continues as the run it resumes: it plays random actions only in the iterations up to
    `warmup_iters` it has not played yet. With the replay buffer of the checkpoint, it trains with the ratio of the
    checkpoint. Without it (`buffer.checkpoint=False`), it fills a new one first, for as many iterations as a new run
    does, from the iteration it resumes from; then it trains as a new run does, pretraining included.

    A dry run lasts one iteration; an off-policy one plays no random actions, does no pretraining, and lasts until its
    first training.
    """

    def __init__(
        self,
        cfg: dotdict,
        world_size: int,
        steps_per_iteration: int,
        checkpoint: Optional[Dict[str, Any]] = None,
        off_policy: bool = False,
    ) -> None:
        self.world_size = world_size
        # The policy steps of one step of the environments of all the processes
        self.policy_steps_per_step = cfg.env.num_envs * world_size
        # The policy steps of one iteration: of the environments of one process, and of all the processes
        self.policy_steps_per_rank = cfg.env.num_envs * steps_per_iteration
        self.policy_steps_per_iter = self.policy_steps_per_rank * world_size
        self.total_iters = 1 if cfg.dry_run else cfg.algo.total_steps // self.policy_steps_per_iter

        # Where the run starts: from the beginning, or after the iteration of the checkpoint it resumes
        self.start_iter = 1
        self.policy_step = 0
        self.gradient_step = 0
        if checkpoint is not None:
            # `iter_num` is the iteration of the checkpoint multiplied by the number of processes
            self.start_iter = checkpoint["iter_num"] // world_size + 1
            self.policy_step = checkpoint["iter_num"] * self.policy_steps_per_rank
            self.gradient_step = checkpoint.get("per_rank_gradient_steps", 0)

        # The schedule of the off-policy algorithms (`_init_off_policy`). The on-policy algorithms play no random
        # actions and decide their gradient steps from their rollout: they have no replay ratio
        self.ratio: Optional[Ratio] = None
        self.warmup_iters = 0
        self.train_starts: Optional[int] = None
        self.pretrain_steps = 0
        self.run_benchmarks = False
        if off_policy:
            self._init_off_policy(cfg, steps_per_iteration, checkpoint)

        _warn_about_intervals(cfg, self.policy_steps_per_iter)

    def _init_off_policy(self, cfg: dotdict, steps_per_iteration: int, checkpoint: Optional[Dict[str, Any]]) -> None:
        """Set the random actions, the first training and the replay ratio of an off-policy run."""
        # A dry run plays no random actions and does no pretraining
        self.warmup_iters = cfg.algo.learning_starts // self.policy_steps_per_iter if not cfg.dry_run else 0
        self.ratio = Ratio(cfg.algo.replay_ratio)
        self.pretrain_steps = cfg.algo.per_rank_pretrain_steps if not cfg.dry_run else 0
        if self.pretrain_steps < 0:
            raise ValueError(f"`algo.per_rank_pretrain_steps` must be non-negative, got {self.pretrain_steps}")

        # The number of iterations that fill the replay buffer before the first training: the largest of the iterations
        # with random actions, of the ones every environment needs to play one sampled sequence (with its context
        # steps), and 1
        sequence_length = (cfg.algo.get("per_rank_sequence_length") or 0) + (cfg.algo.get("replay_context") or 0)
        sequence_iters = math.ceil(sequence_length / steps_per_iteration)
        fill_iters = max(self.warmup_iters, sequence_iters, 1)
        if sequence_iters > max(self.warmup_iters, 1) and not cfg.dry_run:
            warnings.warn(
                f"The training starts after {fill_iters * self.policy_steps_per_iter} policy steps, not after "
                f"`algo.learning_starts={cfg.algo.learning_starts}`: it samples sequences of "
                f"`algo.per_rank_sequence_length={sequence_length}` steps of every environment"
            )

        # The buffer is filled from the first iteration; a resumed run that doesn't find its buffer in the checkpoint
        # fills a new one from the iteration it resumes from. It trains first at the end of the last filling iteration
        refill = checkpoint is not None and not cfg.buffer.checkpoint
        fill_from = self.start_iter if refill else 1
        self.train_starts = fill_from + fill_iters - 1
        if cfg.dry_run:
            # A dry run lasts until its first training
            self.total_iters = max(self.total_iters, self.train_starts)

        # A run resumed with its buffer continues with the ratio of the checkpoint, which has counted the policy steps
        # up to the end of the iteration of the checkpoint
        if checkpoint is not None and not refill:
            self.ratio.load_state_dict(checkpoint["ratio"])
            self.ratio.realign(self._ratio_steps(self.start_iter - 1))
        # One gradient step per iteration, whatever the replay ratio (`exp=sac_benchmarks`)
        self.run_benchmarks = bool(cfg.get("run_benchmarks", False))

    @property
    def off_policy(self) -> bool:
        return self.ratio is not None

    def iterations(self) -> range:
        """The iterations still to do, numbered from 1."""
        return range(self.start_iter, self.total_iters + 1)

    def warmup(self, policy_step: int) -> bool:
        """Whether the environments play random actions after `policy_step` policy steps: in the iterations from 1 to
        `warmup_iters` of the off-policy algorithms."""
        return policy_step < self.warmup_iters * self.policy_steps_per_iter

    def gradient_steps(self, iteration: int) -> Optional[int]:
        """The gradient steps every process does at the end of `iteration`.

        `None` for on-policy algorithms, which decide it from the rollout. For off-policy algorithms, 0 before
        `train_starts`, then `algo.replay_ratio` gradient steps per policy step of the process, plus
        `algo.per_rank_pretrain_steps` at `train_starts`.
        """
        if self.ratio is None:
            return None
        if iteration < self.train_starts:
            return 0
        if self.run_benchmarks:
            return 1
        steps = max(0, self.ratio(self._ratio_steps(iteration)))
        if iteration == self.train_starts:
            steps += self.pretrain_steps
        return steps

    def _ratio_steps(self, iteration: int) -> float:
        """The policy steps of one process counted by the replay ratio at the end of `iteration`: the ones played from
        the start of iteration `train_starts`."""
        return (iteration - self.train_starts + 1) * self.policy_steps_per_iter / self.world_size


def _warn_about_intervals(cfg: dotdict, policy_steps_per_iter: int) -> None:
    """Warn when the logging or the checkpoint interval is not a whole number of iterations: a run logs and saves its
    checkpoints only at the end of an iteration."""
    if cfg.metric.log_level > 0 and cfg.metric.log_every % policy_steps_per_iter != 0:
        warnings.warn(
            f"The metric.log_every parameter ({cfg.metric.log_every}) is not a multiple of the "
            f"policy_steps_per_iter value ({policy_steps_per_iter}), so "
            "the metrics will be logged at the nearest greater multiple of the "
            "policy_steps_per_iter value."
        )
    if cfg.checkpoint.every % policy_steps_per_iter != 0:
        warnings.warn(
            f"The checkpoint.every parameter ({cfg.checkpoint.every}) is not a multiple of the "
            f"policy_steps_per_iter value ({policy_steps_per_iter}), so "
            "the checkpoint will be saved at the nearest greater multiple of the "
            "policy_steps_per_iter value."
        )
