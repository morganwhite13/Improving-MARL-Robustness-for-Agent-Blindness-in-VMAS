"""Does a policy use what it sees? Evaluate it with its sensors cut off.

Trains one variant from run_variant.py (same settings and seed, so it is the
same policy as in variants_results.json) and evaluates it, exactly as in the
robustness test, in three conditions:

  sighted          no blindness
  first-step only  every agent blind on every step after the first
                   observation of each episode (a memory agent keeps that one)
  no sensing       every observation is zero, including the first

If a policy scores about the same with no sensing as sighted, it has learned a
fixed routine rather than reacting to what it sees.

It also evaluates each-agent blindness (1-10 steps) at probabilities 0.1,
0.2 and 0.5, as in the robustness test.

Usage: python experiments/run_ablation.py <variant>[@<scenario>] <seed> <out.json> [train_prob]
  variants: plain-none, plain-each, aware-memory-each, aware-fade-each (memory fading
            by 0.7 per blind step), aware-fade0.4-each, aware-memory-age-each
            (memory plus how long the agent has been blind), aware-stack4-each (flag plus
            the last 4 observations), late-memory-each (100 iterations sighted, then 50 with
            memory and blindness), late-plain-each (the same without memory)
  train_prob: training blindness probability (default 0.1, as in run_variant.py)
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402
from torchrl.envs.transforms import Transform  # noqa: E402

from marl_blindness import ORIGINAL, evaluate, make_env, set_blind_prob, train  # noqa: E402
from marl_blindness.blindness import OBS_KEY  # noqa: E402


class NoSensing(Transform):
    """Zero every agent's observation, at reset as well as on every step."""

    def __init__(self, n_agents):
        super().__init__()

    def _zero(self, td):
        td.set(OBS_KEY, torch.zeros_like(td.get(OBS_KEY)))
        return td

    def _step(self, tensordict, next_tensordict):
        return self._zero(next_tensordict)

    def _reset(self, tensordict, tensordict_reset):
        return self._zero(tensordict_reset)


TRAIN = {"plain-none": ("none", "none"), "plain-each": ("each-steps", "none"),
         "aware-memory-each": ("each-steps", "memory"), "aware-fade-each": ("each-steps", "fade"),
         "aware-fade0.4-each": ("each-steps", "fade0.4"), "aware-memory-age-each": ("each-steps", "memory-age"),
         "aware-stack4-each": ("each-steps", "stack4"), "late-memory-each": ("each-steps", "memory"),
         "late-plain-each": ("each-steps", "none")}
LATE_START = 100  # late-*-each: train sighted for this many iterations, then 50 more with blindness
CONDITIONS = {"sighted": "none", "first-step only": "all-every-step", "no sensing": NoSensing}
EACH_PROBS = [0.1, 0.2, 0.5]

name, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
train_prob = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
variant, scenario = (name.split("@") + ["balance"])[:2]
blindness, aware = TRAIN[variant]
torch.set_num_threads(1)
cfg = ORIGINAL.with_(n_iters=int(os.environ.get("ABL_ITERS", 100)))
progress = None
if variant.startswith("late-"):
    cfg = cfg.with_(n_iters=LATE_START + 50)

    def progress(i, reward):
        if i + 1 == LATE_START:
            set_blind_prob(env, train_prob)  # blindness from the next iteration's data on

env = make_env(scenario=scenario, blindness=blindness, blind_prob=0.0 if progress else train_prob, aware=aware)
torch.manual_seed(seed)
env.set_seed(seed)
start = time.time()
result = train(env, cfg, progress=progress)
record = {"variant": variant, "scenario": scenario, "seed": seed, "train_prob": train_prob, "train_minutes": (time.time() - start) / 60,
          "eval": {label: evaluate(result.policy, lambda kind=kind: make_env(scenario=scenario, blindness=kind,
                                                                             aware=aware), seed=1000 + seed)
                   for label, kind in CONDITIONS.items()}}
record["eval"].update({f"each agent p={p}": evaluate(result.policy, lambda p=p: make_env(
    scenario=scenario, blindness="each-steps", blind_prob=p, aware=aware), seed=1000 + seed) for p in EACH_PROBS})
json.dump(record, open(out, "w"), indent=1)
print(f"DONE {name} seed={seed}: " + ", ".join(f"{k} {v:.2f}" for k, v in record["eval"].items()), flush=True)
