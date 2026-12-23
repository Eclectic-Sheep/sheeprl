"""Tests of the wrappers of the environments that the tests don't install, on stubs of their packages."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from sheeprl.utils import imports


@pytest.fixture
def import_wrapper(monkeypatch):
    """Import a module of `sheeprl.envs` on stubs of the packages it needs: `packages` has the attributes of every
    stubbed module. The module and the stubs are removed at the end of the test."""

    def _import(name, available, packages):
        monkeypatch.setattr(imports, available, True)
        for package, attributes in packages.items():
            stub = ModuleType(package)
            stub.__dict__.update(attributes)
            monkeypatch.setitem(sys.modules, package, stub)
            parent, _, child = package.rpartition(".")
            if parent:
                setattr(sys.modules[parent], child, stub)
        monkeypatch.setitem(sys.modules, name, None)
        del sys.modules[name]
        return importlib.import_module(name)

    return _import


@pytest.mark.parametrize(
    "done, time_left, terminated, truncated",
    [(False, 392, False, False), (True, 392, True, False), (True, 0, False, True)],
    ids=["playing", "death", "time over"],
)
def test_super_mario_is_truncated_only_when_its_time_is_over(import_wrapper, done, time_left, terminated, truncated):
    # `info["time"]` is the time left: a death with time left was a truncation, whose value was bootstrapped, and the
    # end of the time a termination
    module = import_wrapper(
        "sheeprl.envs.super_mario_bros",
        "_IS_SUPER_MARIO_BROS_AVAILABLE",
        {
            "gym_super_mario_bros": {},
            "gym_super_mario_bros.actions": {"COMPLEX_MOVEMENT": [], "RIGHT_ONLY": [], "SIMPLE_MOVEMENT": []},
            "nes_py": {},
            "nes_py.wrappers": {"JoypadSpace": object},
        },
    )
    env = module.SuperMarioBrosWrapper.__new__(module.SuperMarioBrosWrapper)
    env.env = SimpleNamespace(step=lambda action: (np.zeros((2, 2, 3), np.uint8), 0.0, done, {"time": time_left}))
    assert env.step(0)[2:4] == (terminated, truncated)


def test_the_crafter_environments_play_their_own_worlds_after_the_first_episode(import_wrapper):
    # The reset at the end of an episode has no seed: it replaced the seed of the environment with `None`, and all the
    # environments played the same worlds from the second episode on
    class Env:
        # As `crafter.Env`: the world of an episode depends on the seed and on the number of the episode
        def __init__(self, seed):
            self._seed, self._episode = seed, 0

        def reset(self):
            self._episode += 1
            return np.array([hash((self._seed, self._episode)) % (2**31 - 1)])

    module = import_wrapper("sheeprl.envs.crafter", "_IS_CRAFTER_AVAILABLE", {"crafter": {"Env": Env}})

    def worlds(seed):
        env = module.CrafterWrapper.__new__(module.CrafterWrapper)
        env.env = Env(None)
        return [env.reset(seed=s)[0]["rgb"].item() for s in (seed, None, None)]

    first, second = worlds(1), worlds(2)
    assert len({*first, *second}) == 6
    assert worlds(1) == first


def test_the_episodes_of_dmc_are_reproducible_after_the_first_one(import_wrapper):
    # The reset at the end of an episode has no seed: it gave the task new random numbers, not seeded
    module = import_wrapper(
        "sheeprl.envs.dmc",
        "_IS_DMC_AVAILABLE",
        {"dm_control": {"suite": None}, "dm_env": {"specs": None}},
    )

    def episodes(seed):
        env = module.DMCWrapper.__new__(module.DMCWrapper)
        task = SimpleNamespace(_random=None)
        env.env = SimpleNamespace(
            task=task, reset=lambda: SimpleNamespace(observation={"state": task._random.uniform(size=2)})
        )
        env._from_pixels, env._from_vectors = False, True
        return np.stack([env.reset(seed=s)[0]["state"] for s in (seed, None, None)])

    np.testing.assert_array_equal(episodes(1), episodes(1))
    assert len(np.unique(np.concatenate((episodes(1), episodes(2))))) == 12
