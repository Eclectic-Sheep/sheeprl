from __future__ import annotations

import warnings
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Sequence

import gymnasium as gym
import numpy as np
import torch
from lightning import Fabric
from lightning.fabric.wrappers import _FabricModule
from torch import Tensor
from torch.optim import Optimizer

from sheeprl.algos.ppo.agent import PPOPlayer, build_agent
from sheeprl.utils.env import make_env
from sheeprl.utils.imports import _IS_MLFLOW_AVAILABLE
from sheeprl.utils.utils import dotdict, polynomial_decay, unwrap_fabric

if TYPE_CHECKING:
    from mlflow.models.model import ModelInfo

AGGREGATOR_KEYS = {"Rewards/rew_avg", "Game/ep_len_avg", "Loss/value_loss", "Loss/policy_loss", "Loss/entropy_loss"}
MODELS_TO_REGISTER = {"agent"}


def anneal_lr(cfg: dotdict, optimizer: Optimizer, iteration: int, total_iters: int) -> None:
    """With `algo.anneal_lr`, set the learning rate of `optimizer` to its value for the iteration `iteration` (numbered
    from 1) of `total_iters`: a linear decay from `algo.optimizer.lr` to 0 at the end of the training. It depends only
    on the iteration, so a resumed run follows the schedule of its own `algo.total_steps`."""
    if cfg.algo.anneal_lr:
        # The first iteration uses the configured value
        lr = polynomial_decay(iteration - 1, initial=cfg.algo.optimizer.lr, final=0.0, max_decay_steps=total_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr


def anneal(
    cfg: dotdict,
    optimizer: Optimizer,
    iteration: int,
    total_iters: int,
    initial_clip_coef: float,
    initial_ent_coef: float,
) -> None:
    """Set the learning rate of `optimizer` and the coefficients `cfg.algo.clip_coef` and `cfg.algo.ent_coef` that
    `algo.anneal_lr`, `algo.anneal_clip_coef` and `algo.anneal_ent_coef` anneal to their values for the iteration
    `iteration` (numbered from 1) of `total_iters`: a linear decay from the configured values, to 0 at the end of the
    training. They depend only on the iteration, so a resumed run follows the schedule of its own `algo.total_steps`
    (and starts from the values of the iteration it resumes from)."""
    # The first iteration uses the configured values
    decay = partial(polynomial_decay, iteration - 1, final=0.0, max_decay_steps=total_iters)
    anneal_lr(cfg, optimizer, iteration, total_iters)
    if cfg.algo.anneal_clip_coef:
        cfg.algo.clip_coef = decay(initial=initial_clip_coef)
    if cfg.algo.anneal_ent_coef:
        cfg.algo.ent_coef = decay(initial=initial_ent_coef)


def bootstrap_truncated(
    rewards: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    final_values: Callable[[np.ndarray], np.ndarray],
    gamma: float,
) -> np.ndarray:
    """The rewards of a step of the environments, with the discounted value of the final observation added to the
    reward of every episode truncated by the time limit.

    An episode both truncated and terminated in the same step (gymnasium's `TimeLimit` truncates also when the
    termination falls on the last allowed step) ended: it isn't bootstrapped. The rewards are expected already clipped,
    if they are: the value of the final observation is not a reward to clip.

    Args:
        rewards (np.ndarray): the rewards of the environments, one per environment.
        terminated (np.ndarray): whether the episode of every environment terminated.
        truncated (np.ndarray): whether the episode of every environment was truncated.
        final_values (Callable[[np.ndarray], np.ndarray]): the values of the final observations of the environments
            whose indices it receives.
        gamma (float): the discount factor.

    Returns:
        The bootstrapped rewards (a new array).
    """
    # A copy, in floating point (of the precision of the rewards, at least float32)
    rewards = np.array(rewards, dtype=np.result_type(np.asarray(rewards).dtype, np.float32))
    truncated_envs = np.nonzero(np.logical_and(truncated, np.logical_not(terminated)))[0]
    if len(truncated_envs) > 0:
        rewards[truncated_envs] += gamma * np.asarray(final_values(truncated_envs)).reshape(len(truncated_envs))
    return rewards


def prepare_obs(
    fabric: Fabric, obs: Dict[str, np.ndarray], *, cnn_keys: Sequence[str] = [], num_envs: int = 1, **kwargs
) -> Dict[str, Tensor]:
    torch_obs = {}
    for k in obs.keys():
        torch_obs[k] = torch.from_numpy(obs[k].copy()).to(fabric.device).float()
        if k in cnn_keys:
            torch_obs[k] = torch_obs[k].reshape(num_envs, -1, *torch_obs[k].shape[-2:])
        else:
            torch_obs[k] = torch_obs[k].reshape(num_envs, -1)
    return normalize_obs(torch_obs, cnn_keys, obs.keys())


@torch.no_grad()
def test(agent: PPOPlayer, fabric: Fabric, cfg: dotdict, log_dir: str, policy_step: int = 0):
    env = make_env(cfg, None, 0, log_dir, "test", vector_env_idx=0)()
    agent.eval()
    done = False
    cumulative_rew = 0
    obs = env.reset(seed=cfg.seed)[0]

    while not done:
        torch_obs = prepare_obs(fabric, obs, cnn_keys=cfg.algo.cnn_keys.encoder)

        # Act greedly through the environment
        actions = agent.get_actions(torch_obs, greedy=True)
        if agent.actor.is_continuous:
            actions = torch.cat(actions, dim=-1)
        else:
            actions = torch.cat([act.argmax(dim=-1) for act in actions], dim=-1)

        # Single environment step
        obs, reward, done, truncated, _ = env.step(actions.cpu().numpy().reshape(env.action_space.shape))
        done = done or truncated
        cumulative_rew += reward

        if cfg.dry_run:
            done = True
    fabric.print("Test - Reward:", cumulative_rew)
    if cfg.metric.log_level > 0:
        fabric.log_dict({"Test/cumulative_reward": cumulative_rew}, policy_step)
    env.close()


def normalize_obs(
    obs: Dict[str, np.ndarray | Tensor], cnn_keys: Sequence[str], obs_keys: Sequence[str]
) -> Dict[str, np.ndarray | Tensor]:
    return {k: obs[k] / 255 - 0.5 if k in cnn_keys else obs[k] for k in obs_keys}


def log_models(
    cfg: dotdict,
    models_to_log: Dict[str, torch.nn.Module | _FabricModule],
    run_id: str,
    experiment_id: str | None = None,
    run_name: str | None = None,
) -> Dict[str, "ModelInfo"]:
    if not _IS_MLFLOW_AVAILABLE:
        raise ModuleNotFoundError(str(_IS_MLFLOW_AVAILABLE))
    import mlflow  # noqa

    with mlflow.start_run(run_id=run_id, experiment_id=experiment_id, run_name=run_name, nested=True) as _:
        model_info = {}
        unwrapped_models = {}
        for k in cfg.model_manager.models.keys():
            if k not in models_to_log:
                warnings.warn(f"Model {k} not found in models_to_log, skipping.", category=UserWarning)
                continue
            unwrapped_models[k] = unwrap_fabric(models_to_log[k])
            model_info[k] = mlflow.pytorch.log_model(unwrapped_models[k], name=k, serialization_format="pickle")
        mlflow.log_dict(cfg, "config.json")
    return model_info


def log_models_from_checkpoint(
    fabric: Fabric, env: gym.Env | gym.Wrapper, cfg: dotdict, state: Dict[str, Any]
) -> Sequence["ModelInfo"]:
    if not _IS_MLFLOW_AVAILABLE:
        raise ModuleNotFoundError(str(_IS_MLFLOW_AVAILABLE))
    import mlflow  # noqa

    # Create the models
    is_continuous = isinstance(env.action_space, gym.spaces.Box)
    is_multidiscrete = isinstance(env.action_space, gym.spaces.MultiDiscrete)
    actions_dim = tuple(
        env.action_space.shape
        if is_continuous
        else (env.action_space.nvec.tolist() if is_multidiscrete else [env.action_space.n])
    )
    agent, _ = build_agent(fabric, actions_dim, is_continuous, cfg, env.observation_space, state["agent"])

    # Log the model, create a new run if `cfg.run_id` is None.
    model_info = {}
    with mlflow.start_run(run_id=cfg.run.id, experiment_id=cfg.experiment.id, run_name=cfg.run.name, nested=True) as _:
        model_info["agent"] = mlflow.pytorch.log_model(
            unwrap_fabric(agent), name="agent", serialization_format="pickle"
        )
        mlflow.log_dict(cfg.to_log, "config.json")
    return model_info
