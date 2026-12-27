"""VMAS environments with optional blindness, built the way the training script builds them."""
from collections.abc import Callable

from torchrl.envs import CatFrames, Compose, RewardSum, Transform, TransformedEnv
from torchrl.envs.libs.vmas import VmasEnv

from .aware import BlindnessAwareObservation
from .blindness import (
    OBS_KEY,
    BlindAllAgentsEveryStep,
    BlindOneRandomAgentEveryStep,
    BlindOneRandomAgentIfProbability,
    BlindOneRandomAgentIfProbabilityForJSteps,
    BlindRandomAgentsIfProbability,
    BlindRandomAgentsIfProbabilityForJSteps,
)

# Blindness kinds by name: name -> function(n_agents, prob, max_blind_steps) -> transform
BLINDNESS = {
    "none": None,
    "one-every-step": lambda n, p, j: BlindOneRandomAgentEveryStep(n),
    "all-every-step": lambda n, p, j: BlindAllAgentsEveryStep(n),
    "one": lambda n, p, j: BlindOneRandomAgentIfProbability(n, p),
    "each": lambda n, p, j: BlindRandomAgentsIfProbability(n, p),
    "one-steps": lambda n, p, j: BlindOneRandomAgentIfProbabilityForJSteps(n, p, j),
    "each-steps": lambda n, p, j: BlindRandomAgentsIfProbabilityForJSteps(n, p, j),
}


def make_env(
    scenario: str = "balance",
    n_agents: int = 3,
    num_envs: int = 30,
    max_steps: int = 200,
    device: str = "cpu",
    blindness: str | Callable[[int], Transform] = "none",
    blind_prob: float = 0.1,
    max_blind_steps: int = 10,
    aware: str = "none",
    **scenario_kwargs,
) -> TransformedEnv:
    """A vectorised VMAS environment with episode rewards summed and optional blindness.

    blindness is a name from BLINDNESS, or a function that takes the number of
    agents and returns a transform. aware adds a "blind" flag to each agent's
    observation ("flag"), plus its last seen observation while blind ("memory"),
    or that observation fading by a factor on each blind step ("fade" for 0.7,
    or "fade0.5" and so on for another factor), or held memory plus how many
    steps the agent has been blind ("memory-age"), or the flag plus the last N
    observations stacked ("stack4" and so on), a short memory the policy learns to use.

    Some scenarios (give_way, ball_passage, multi_give_way) fix their own number
    of agents and ignore n_agents; the returned env's n_agents is the real one.
    """
    base = VmasEnv(
        scenario=scenario, num_envs=num_envs, continuous_actions=True,
        max_steps=max_steps, device=device, n_agents=n_agents, **scenario_kwargs,
    )
    env = TransformedEnv(base, RewardSum(in_keys=[base.reward_key], out_keys=[("agents", "episode_reward")]))
    if callable(blindness):
        env = TransformedEnv(env, blindness(base.n_agents))
    elif BLINDNESS[blindness] is not None:
        env = TransformedEnv(env, BLINDNESS[blindness](base.n_agents, blind_prob, max_blind_steps))
    if aware != "none":
        env = TransformedEnv(env, _aware_transform(aware))
    return env


def set_blind_prob(env: TransformedEnv, blind_prob: float) -> None:
    """Change the blindness probability of an env made by make_env, e.g. for a curriculum.

    Nested TransformedEnvs merge into one Compose, so env.transform is not the
    blindness transform itself; this finds it.
    """
    transforms = list(env.transform) if hasattr(env.transform, "__iter__") else [env.transform]
    found = [t for t in transforms if hasattr(t, "_blind_prob")]
    if not found:
        raise ValueError("this env has no blindness with a probability to change")
    for t in found:
        t._blind_prob = blind_prob


def _aware_transform(aware: str) -> Transform:
    if aware == "flag":
        return BlindnessAwareObservation()
    if aware == "memory":
        return BlindnessAwareObservation(memory=True)
    if aware == "memory-age":
        return BlindnessAwareObservation(memory=True, age=True)
    if aware.startswith("stack"):
        return Compose(BlindnessAwareObservation(), CatFrames(N=int(aware[5:]), dim=-1, in_keys=[OBS_KEY]))
    if aware.startswith("fade"):
        return BlindnessAwareObservation(memory=True, decay=float(aware[4:] or 0.7))
    raise ValueError(f"unknown aware option {aware!r}: "
                     "use none, flag, memory, memory-age, stack<N>, fade or fade<factor>")
