"""BlindnessAwareObservation: the flag, the memory, the spec and resets."""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
pytest.importorskip("vmas")
import torch
from tensordict import TensorDict
from torchrl.envs.utils import check_env_specs

from marl_blindness import make_env
from marl_blindness.aware import BlindnessAwareObservation
from marl_blindness.blindness import OBS_KEY


def step(transform, obs):
    agents = TensorDict({"observation": obs}, batch_size=obs.shape[:2])
    next_td = TensorDict({"agents": agents}, batch_size=obs.shape[:1])
    return transform._step(TensorDict({}, batch_size=obs.shape[:1]), next_td).get(OBS_KEY)


def test_flag_marks_blind_agents_and_keeps_others_unchanged():
    obs = torch.tensor([[[1.0, 2.0], [0.0, 0.0]]])  # agent 1 is blind
    out = step(BlindnessAwareObservation(), obs)
    assert out.shape == (1, 2, 3)
    assert out[0, 0].tolist() == [1.0, 2.0, 0.0]
    assert out[0, 1].tolist() == [0.0, 0.0, 1.0]


def test_memory_holds_the_last_seen_observation_while_blind():
    t = BlindnessAwareObservation(memory=True)
    step(t, torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]))
    out = step(t, torch.tensor([[[5.0, 6.0], [0.0, 0.0]]]))
    assert out[0, 1].tolist() == [3.0, 4.0, 1.0]  # last seen, flagged
    out = step(t, torch.tensor([[[7.0, 8.0], [0.0, 0.0]]]))
    assert out[0, 1].tolist() == [3.0, 4.0, 1.0]  # still held


def test_fading_memory_shrinks_the_held_observation_each_blind_step():
    t = BlindnessAwareObservation(memory=True, decay=0.5)
    step(t, torch.tensor([[[4.0, 8.0]]]))
    assert step(t, torch.zeros(1, 1, 2))[0, 0].tolist() == [2.0, 4.0, 1.0]
    assert step(t, torch.zeros(1, 1, 2))[0, 0].tolist() == [1.0, 2.0, 1.0]
    assert step(t, torch.tensor([[[3.0, 3.0]]]))[0, 0].tolist() == [3.0, 3.0, 0.0]  # sight is back
    with pytest.raises(ValueError):
        BlindnessAwareObservation(memory=True, decay=1.5)


def test_age_counts_blind_steps_and_resets_when_sight_returns():
    t = BlindnessAwareObservation(memory=True, age=True)
    step(t, torch.tensor([[[4.0, 8.0]]]))
    ages = [step(t, o)[0, 0, -1].item() for o in [torch.zeros(1, 1, 2)] * 3 + [torch.ones(1, 1, 2)]]
    assert ages == pytest.approx([0.1, 0.2, 0.3, 0.0])
    for _ in range(15):
        out = step(t, torch.zeros(1, 1, 2))
    assert out[0, 0].tolist() == [1.0, 1.0, 1.0, 1.0]  # held observation, flag, age capped at 1


def test_reset_forgets_memory_only_for_reset_environments():
    t = BlindnessAwareObservation(memory=True)
    step(t, torch.ones(2, 2, 3))
    reset = TensorDict({"_reset": torch.tensor([[True], [False]])}, batch_size=[2])
    obs = torch.full((2, 2, 3), 9.0)
    obs[0, 1] = 0  # agent 1 of env 0 starts its new episode blind
    t._reset(reset, TensorDict({"agents": TensorDict({"observation": obs}, batch_size=[2, 2])}, batch_size=[2]))
    assert (t.last_seen[0, 0] == 9).all() and (t.last_seen[0, 1] == 0).all()  # new episode, no memory
    # Env 1 is mid-episode: the base env's current reading for it must not reach the memory
    assert (t.last_seen[1] == 1).all()


def test_partial_reset_does_not_leak_sight_to_a_blind_agent():
    t = BlindnessAwareObservation(memory=True)
    step(t, torch.ones(2, 1, 2))
    step(t, torch.zeros(2, 1, 2))  # both agents go blind, holding [1, 1]
    reset = TensorDict({"_reset": torch.tensor([[True], [False]])}, batch_size=[2])
    unblinded = torch.full((2, 1, 2), 7.0)  # what VMAS returns for every env on a partial reset
    t._reset(reset, TensorDict({"agents": TensorDict({"observation": unblinded}, batch_size=[2, 1])}, batch_size=[2]))
    out = step(t, torch.zeros(2, 1, 2))  # env 1's agent is still blind
    assert out[1, 0].tolist() == [1.0, 1.0, 1.0]  # still the old memory, not the 7s


def test_stacked_frames_hold_the_last_n_flagged_observations():
    env = make_env(blindness="each-steps", blind_prob=0.5, num_envs=4, max_steps=10, aware="stack3")
    check_env_specs(env)
    obs = env.rollout(8, break_when_any_done=False).get(("next", "agents", "observation"))
    assert obs.shape[-1] == 3 * 17  # 3 frames of 16 values plus the flag
    assert torch.equal(obs[:, 1:, :, :34], obs[:, :-1, :, 17:])  # each step shifts the frames by one


@pytest.mark.parametrize("aware", ["flag", "memory", "fade", "fade0.5", "memory-age"])
def test_aware_env_passes_spec_checks_and_flags_blindness(aware):
    env = make_env(blindness="each-steps", blind_prob=0.5, num_envs=8, max_steps=20, aware=aware)
    check_env_specs(env)
    obs = env.rollout(15, break_when_any_done=False).get(("next", "agents", "observation"))
    extra = 2 if aware == "memory-age" else 1
    assert obs.shape[-1] == 16 + extra  # balance has 16 observation values, plus the flag (and age)
    flags = obs[..., 16]
    assert ((flags == 0) | (flags == 1)).all() and flags.any() and not flags.all()


def test_unknown_aware_option_is_rejected():
    with pytest.raises(ValueError):
        make_env(aware="remember", num_envs=2, max_steps=5)


def test_partial_reset_keeps_the_age_of_envs_still_mid_episode():
    t = BlindnessAwareObservation(memory=True, age=True)
    step(t, torch.ones(2, 1, 2))
    step(t, torch.zeros(2, 1, 2))
    step(t, torch.zeros(2, 1, 2))  # both blind for 2 steps
    reset = TensorDict({"_reset": torch.tensor([[True], [False]])}, batch_size=[2])
    t._reset(reset, TensorDict({"agents": TensorDict({"observation": torch.full((2, 1, 2), 7.0)},
                                                     batch_size=[2, 1])}, batch_size=[2]))
    out = step(t, torch.zeros(2, 1, 2))
    assert out[0, 0, -1].item() == pytest.approx(0.1)  # new episode: first blind step
    assert out[1, 0, -1].item() == pytest.approx(0.3)  # mid-episode: third blind step
    assert out[1, 0, :2].tolist() == [1.0, 1.0]  # and still the old memory
