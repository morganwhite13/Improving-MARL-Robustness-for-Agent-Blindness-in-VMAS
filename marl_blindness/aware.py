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

    def __init__(self, memory: bool = False, decay: float = 1.0, age: bool = False):
        super().__init__()
        if not 0.0 <= decay <= 1.0:
            raise ValueError(f"decay must be between 0 and 1, got {decay}")
        self.memory = memory
        self.decay = decay
        self.age = age  # also append how long the agent has been blind: steps / AGE_SCALE, at most 1
        self.last_seen = None  # [*batch, n_agents, obs_dim]
        self.blind_steps = None  # [*batch, n_agents, 1]

    AGE_SCALE = 10

    def _extra(self, blind: torch.Tensor, dtype) -> list[torch.Tensor]:
        features = [blind.to(dtype)]
        if self.age:
            features.append((self.blind_steps.to(dtype) / self.AGE_SCALE).clamp(max=1.0))
        return features

    def _augment(self, obs: torch.Tensor) -> torch.Tensor:
        blind = (obs == 0).all(-1, keepdim=True)
        if self.memory:
            if self.last_seen is None or self.last_seen.shape != obs.shape:
                self.last_seen = torch.zeros_like(obs)
            held = self.last_seen if self.decay == 1.0 else self.last_seen * self.decay
            obs = torch.where(blind, held, obs)
            self.last_seen = obs
        if self.age:
            if self.blind_steps is None or self.blind_steps.shape != blind.shape:
                self.blind_steps = torch.zeros(blind.shape, dtype=torch.long, device=obs.device)
            self.blind_steps = torch.where(blind, self.blind_steps + 1, 0)
        return torch.cat([obs, *self._extra(blind, obs.dtype)], dim=-1)

    def _step(self, tensordict: TensorDictBase, next_tensordict: TensorDictBase) -> TensorDictBase:
        next_tensordict.set(OBS_KEY, self._augment(next_tensordict.get(OBS_KEY)))
        return next_tensordict

    def _reset(self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase) -> TensorDictBase:
        obs = tensordict_reset.get(OBS_KEY)
        if not self.memory and not self.age:
            tensordict_reset.set(OBS_KEY, self._augment(obs))
            return tensordict_reset
        reset = tensordict.get("_reset", None) if tensordict is not None else None
        blind = (obs == 0).all(-1, keepdim=True)
        fresh = obs.masked_fill(blind, 0)  # a new episode starts with no memory
        fresh_steps = blind.long()
        # Only environments starting a new episode take the reset observation.
        # The others are mid-episode: the base env returns their current,
        # unblinded observation here, which must not leak into the state.
        partial = reset is not None
        env_reset = reset.reshape(obs.shape[:-2] + (-1,)).any(-1)[..., None, None] if partial else None
        if self.memory:
            if not partial or self.last_seen is None or self.last_seen.shape != obs.shape:
                self.last_seen = fresh
            else:
                self.last_seen = torch.where(env_reset, fresh, self.last_seen)
            obs = self.last_seen
        if self.age:
            if not partial or self.blind_steps is None or self.blind_steps.shape != blind.shape:
                self.blind_steps = fresh_steps
            else:
                self.blind_steps = torch.where(env_reset, fresh_steps, self.blind_steps)
        # Rows of envs that aren't resetting are discarded: TorchRL's _update_during_reset keeps
        # their previous (blinded, augmented) observation, so only the state above matters for them.
        tensordict_reset.set(OBS_KEY, torch.cat([obs, *self._extra(blind, obs.dtype)], dim=-1))
        return tensordict_reset

    def transform_observation_spec(self, observation_spec):
        leaf = observation_spec[OBS_KEY]
        observation_spec[OBS_KEY] = Unbounded(
            shape=leaf.shape[:-1] + (leaf.shape[-1] + 1 + self.age,), device=leaf.device, dtype=leaf.dtype
        )
        return observation_spec
