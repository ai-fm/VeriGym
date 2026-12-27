import os
from contextlib import closing

import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv
from gymnasium.vector import SyncVectorEnv
import numpy as np

from verigym.frameworks.stormpy.stormpy_utils import load_stormpy_model
from verigym.environments.frameworkexplicitenv import FrameworkExplicitEnv
from verigym.environments.generativeenv import GenerativeEnv
from verigym.environments.explicitenv import AbstractedExplicitEnv
from verigym.environments.transition_func import TransitionFunction
from verigym.environments.reward_func import RewardFunction

TESTS_DIR = os.path.dirname(__file__)
PRISM_TEST = os.path.join(TESTS_DIR, "models", "test_2d.prism")

def run_vec_env_eval(vec_env, num_envs):
    """
    I am testing all of them the same way for most function, this is to avoid duplicate code.
    """

    assert vec_env.num_envs == num_envs
    
    obs, _ = vec_env.reset()
    assert obs.shape[0] == num_envs

    # test step
    actions = [vec_env.single_action_space.sample() for _ in range(num_envs)]
    obs, reward, term, trunc, info = vec_env.step(actions)
    assert len(obs) == num_envs or obs.shape[0] == num_envs
    assert len(reward) == num_envs
    assert len(term) == num_envs
    assert len(trunc) == num_envs

    # test independence
    if isinstance(vec_env, SyncVectorEnv):
        # async does not expose envs
        obs1, _ = vec_env.reset()
        vec_env.envs[0].step(vec_env.single_action_space.sample())
        obs2, _ = vec_env.reset()
        assert obs1 is not obs2

    # test several steps
    vec_env.reset()
    for _ in range(10):
        actions = [vec_env.single_action_space.sample() for _ in range(num_envs)]
        obs, reward, term, trunc, info = vec_env.step(actions)
        if any(term) or any(trunc):
            vec_env.reset()

    assert obs.shape[0] == num_envs

    

def test_make_vec_explicit():
    num_envs = 4
    
    T = TransitionFunction.from_array(
        np.array(
            [[[0.0, 0.5, 0.5], # s0, a
            [0.2, 0.8, 0.0]], # s0, b
            [[0.5, 0.5, 0.0], # s1, a
             [0.0, 0.2, 0.8]],# s1, b
             [[0.0, 0.0, 1.0],
              [0.0, 0.0, 1.0]]]
        )
    )
    R = RewardFunction.from_array(
        np.array(
            [[1.0, 0.0],
            [0.2, 1.0],
            [0.0, 0.0]]
        )
    )
    kwargs = {
        "nr_states": 3,
        "nr_actions": 2,
        "initial_state_distr": np.array([1.0, 0.0, 0.0]),
        "transition_function": T,
        "reward_function": R
    }
    vec_env_sync = AbstractedExplicitEnv.make_vec(num_envs, vectorization_mode="sync",
                                        **kwargs)
    vec_env_async = AbstractedExplicitEnv.make_vec(num_envs=num_envs, vectorization_mode="async",
                                         **kwargs)
    
    run_vec_env_eval(vec_env_sync, num_envs)
    run_vec_env_eval(vec_env_async, num_envs)


def test_vec_from_gymnasium():
    num_envs = 4
    with gym.make("FrozenLake-v1", is_slippery=False) as env:
        for mode in ("sync", "async"):
            vec = GenerativeEnv.vec_from_gymnasium(env, num_envs, vectorization_mode=mode)
            with closing(vec):
                run_vec_env_eval(vec, num_envs)


def test_vec_from_gymnasium_keeps_states_and_seeds_independent():
    with gym.make("FrozenLake-v1", is_slippery=False) as env:
        with closing(GenerativeEnv.vec_from_gymnasium(env, num_envs=2)) as vec:
            vec.reset(seed=5)
            # Both moves start at square 0. Moving down from square 1 hits a hole.
            obs, _, terminated, _, _ = vec.step([2, 1])
            np.testing.assert_array_equal(obs, [1, 4])
            assert not terminated.any()
            assert vec.np_random_seed == (5, 6)

            vec.reset(seed=20, options={"reset_mask": np.array([True, False])})
            assert vec.np_random_seed == (20, 6)
            np.testing.assert_array_equal(vec.step([2, 1])[0], [1, 8])


def test_vec_from_gymnasium_constructs_envs_in_workers():
    def make_lake():
        lake = FrozenLakeEnv(is_slippery=False)
        lake.created_in = os.getpid()
        return lake

    spec = gym.envs.registration.EnvSpec("WorkerLake-v0", entry_point=make_lake)
    with gym.make(spec) as env:
        vec = GenerativeEnv.vec_from_gymnasium(
            env, num_envs=2, vectorization_mode="async", vector_kwargs={"context": "spawn"}
        )
        with closing(vec):
            owners = vec.get_attr("created_in")
            assert os.getpid() not in owners
            assert len(set(owners)) == 2


def test_vec_from_stormpy():
    mdp = load_stormpy_model(PRISM_TEST)
    num_envs = 4

    vec_env_sync = FrameworkExplicitEnv.vec_from_stormpy(mdp, num_envs = num_envs, vectorization_mode="sync")
    run_vec_env_eval(vec_env_sync, num_envs)

    caught_error = False
    try:    
        FrameworkExplicitEnv.vec_from_stormpy(mdp, num_envs = num_envs, vectorization_mode="async")
    except ValueError:
        caught_error = True

    assert caught_error


def test_vec_from_stormpy_builds_envs_of_its_class():
    """`vec_from_stormpy` builds envs of the class it is called on, with "sync" vectorization by default.
    Regression: it always built `FrameworkExplicitEnv`s, and failed without a vectorization mode."""
    class CustomFrameworkEnv(FrameworkExplicitEnv):
        pass

    mdp = load_stormpy_model(PRISM_TEST)
    num_envs = 2

    vec_env = CustomFrameworkEnv.vec_from_stormpy(mdp, num_envs=num_envs)

    assert isinstance(vec_env, SyncVectorEnv)
    assert all(type(env) is CustomFrameworkEnv for env in vec_env.envs)
    run_vec_env_eval(vec_env, num_envs)
