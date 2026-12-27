"""Blindness-aware observations: let each agent know when its sensors are off.

A blinded agent normally sees all zeros, which it can't tell apart from a real
reading. BlindnessAwareObservation goes after a blindness transform and adds a
flag to each agent's observation (1 while blind). With memory=True it also
replaces a blind agent's zeros with the last observation it actually saw.
With decay below 1 that held observation fades: it is multiplied by decay on
every blind step, so after a few steps the agent is back to seeing about zero.
"""
import torch
from tensordict import TensorDictBase
from torchrl.data import Unbounded
from torchrl.envs.transforms import Transform

from .blindness import OBS_KEY


class BlindnessAwareObservation(Transform):
    """Append a "blind" flag to each agent's observation; optionally hold the last seen one.

    An agent counts as blind when its whole observation is exactly zero, which
    is what the blindness transforms produce.
    """

    def __init__(self, memory: bool = False, decay: float = 1.0):
        super().__init__()
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay must be between 0 and 1, got {decay}")
        self.memory = memory
        self.decay = decay
        self.last_seen = None  # [*batch, n_agents, obs_dim]

    def _augment(self, obs: torch.Tensor) -> torch.Tensor:
        blind = (obs == 0).all(-1, keepdim=True)
        if self.memory:
            if self.last_seen is None or self.last_seen.shape != obs.shape:
                self.last_seen = torch.zeros_like(obs)
            held = self.last_seen if self.decay == 1.0 else self.last_seen * self.decay
            obs = torch.where(blind, held, obs)
            self.last_seen = obs
        return torch.cat([obs, blind.to(obs.dtype)], dim=-1)

    def _step(self, tensordict: TensorDictBase, next_tensordict: TensorDictBase) -> TensorDictBase:
        next_tensordict.set(OBS_KEY, self._augment(next_tensordict.get(OBS_KEY)))
        return next_tensordict

    def _reset(self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase) -> TensorDictBase:
        obs = tensordict_reset.get(OBS_KEY)
        if not self.memory:
            tensordict_reset.set(OBS_KEY, self._augment(obs))
            return tensordict_reset
        reset = tensordict.get("_reset", None) if tensordict is not None else None
        blind = (obs == 0).all(-1, keepdim=True)
        fresh = obs.masked_fill(blind, 0)  # a new episode starts with no memory
        if reset is None or self.last_seen is None or self.last_seen.shape != obs.shape:
            self.last_seen = fresh
        else:
            # Only environments starting a new episode take the reset observation.
            # The others are mid-episode: the base env returns their current,
            # unblinded observation here, which must not leak into the memory.
            env_reset = reset.reshape(obs.shape[:-2] + (-1,)).any(-1)
            self.last_seen = torch.where(env_reset[..., None, None], fresh, self.last_seen)
        tensordict_reset.set(OBS_KEY, torch.cat([self.last_seen, blind.to(obs.dtype)], dim=-1))
        return tensordict_reset

    def transform_observation_spec(self, observation_spec):
        leaf = observation_spec[OBS_KEY]
        observation_spec[OBS_KEY] = Unbounded(
            shape=leaf.shape[:-1] + (leaf.shape[-1] + 1,), device=leaf.device, dtype=leaf.dtype
        )
        return observation_spec
