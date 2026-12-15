"""Local adapters for the exact compact policy and the selected correction chain."""

import json
from pathlib import Path

from bot import features
from bot.deep_cfr_lookup import DeepCFRLookup
import numpy as np
from poker_gpu import sha256
from home_shared import decide, _strategy


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CompactPlayer:
    features = features
    np = np
    model_type = "compact_advantage"
    decide = decide
    _strategy = _strategy

    def __init__(self, path):
        self.digest = sha256(path)
        self.lookup = DeepCFRLookup(path)
        model = self.lookup._models[0]
        if str(model.get("training_revision")) != "r1-cpu-v4" or model["_model_type"] != "advantage":
            raise ValueError("Wrong compact model")
        self.opening_model = {k[8:]: v for k, v in model.items() if k.startswith("opening_")}
        self.opening_model["_model_type"] = "advantage"
        self.lookup.get_strategy = self._strategy


class StreetPolicy:
    def __init__(self, model, source):
        spec = read(model)
        if spec["format"] != "preflop-street-policy-v1" or Path(source) != Path(__file__).resolve().parent:
            raise ValueError("Unexpected street policy or encoder")
        self.dependency_hashes = {}
        self.policies = {}
        for street in ("preflop", "postflop"):
            path = Path(model).parent / spec[street]["path"]
            policy = CompactPlayer(path)
            if policy.digest != spec[street]["sha256"]:
                raise ValueError("Changed street weights")
            self.dependency_hashes[str(path)] = policy.digest
            self.policies[street] = policy

    def decide(self, state, seed):
        return self.policies["preflop" if state["street"] == "preflop" else "postflop"].decide(state, seed)


def backbone(policy):
    return policy.parent.parent.parent.parent.flop.base.policies["postflop"]


def load_policy(folder, postflop=None):
    from poker_river_response import RiverResponsePolicy

    policy = RiverResponsePolicy(folder / "policy.json")
    if postflop is not None:
        policy.parent.parent.parent.parent.flop.base.policies["postflop"] = CompactPlayer(postflop)
    return policy
