"""Run the selected full strategy or an explicitly named home trial over JSONL."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

# Configure BLAS and asset paths before importing the numerical runtime.
# ruff: noqa: E402
HOME = Path(__file__).resolve().parent
os.environ["BOT_DATA_DIR"] = str(HOME / "data")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from home_shared import action_key
from home_policy import load_policy, read, backbone
from home_game import replay
from poker_gpu import sha256


def check_policy(policy, folder, original=True):
    counts = Counter()
    error = 0.0
    fingerprint = hashlib.sha256()
    for case in read(folder / "probes.json"):
        req = case["request"]
        view = replay(req)
        reply = policy.decide(view, req["seed"])
        counts[reply["policy_source"]] += 1
        fingerprint.update(
            json.dumps(
                [reply[k] for k in ("policy_source", "distribution", "action")],
                allow_nan=False,
                sort_keys=True,
            ).encode()
        )

        def probs(rows):
            return {action_key(r["action"]): r["probability"] for r in rows}

        expected = probs(case["distribution"])
        actual = probs(reply["distribution"])
        if (
            not abs(sum(actual.values()) - 1.0) < 1e-8
            or not min(actual.values()) >= 0
            or action_key(reply["action"]) not in actual
        ):
            raise ValueError("Invalid policy output")
        if original or case["street"] == "preflop":
            diff = max(
                abs(expected.get(k, 0.0) - actual.get(k, 0.0)) for k in expected.keys() | actual.keys()
            )
            error = max(error, diff)
            if (
                not diff < 2e-5
                or case["source"] != reply["policy_source"]
                or case["action"] != reply["action"]
                or view["street"] != case["street"]
            ):
                raise ValueError(f"Policy differs on {case['street']} ({case['source']}, max error {diff})")
    if original and not {"first_flop_repair", "river-response"} <= counts.keys():
        raise ValueError("Both street corrections must be exercised")
    return dict(
        positions=sum(counts.values()),
        sources=dict(counts),
        max_reference_error=error,
        compared="all" if original else "preflop",
        answers_sha256=fingerprint.hexdigest(),
    )


def setup(seed, checkpoint=None):
    from poker_gpu_train import verify, VERSION, verified_trial

    data = read(HOME / "manifest.json")
    if str(seed) not in data["parents"] or data["format"] != VERSION:
        raise ValueError("Unknown seed or bundle")
    verify(HOME, data["files"])
    folder = HOME / f"inputs/seed-{seed}"
    policy = load_policy(folder)
    status = check_policy(policy, folder)
    bundle = sha256(HOME / "manifest.json")
    if checkpoint is not None:
        verified_trial(checkpoint, seed, bundle)
        policy = load_policy(folder, checkpoint / "postflop.npz")
        status["candidate"] = check_policy(policy, folder, original=False)
    status.update(seed=seed, postflop_sha256=backbone(policy).digest, trial=checkpoint is not None)
    return policy, status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=342)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--latest", action="store_true", help="Use the latest completed trial for this seed")
    parser.add_argument("--check", action="store_true", help="Test the original policy on all bundled seeds")
    args = parser.parse_args()
    if args.latest:
        from poker_gpu_train import latest

        args.checkpoint = latest(args.seed)
        if args.checkpoint is None:
            sys.exit("No home trial for this seed")
    if args.check:
        seeds = [args.seed] if args.checkpoint else read(HOME / "manifest.json")["parents"]
        for seed in seeds:
            print(json.dumps(setup(int(seed), args.checkpoint)[1]), flush=True)
        return
    policy, status = setup(args.seed, args.checkpoint)
    manifest = sha256(args.checkpoint / "result.json") if args.checkpoint else policy.digest
    print("Ready for JSONL requests.", file=sys.stderr, flush=True)
    for line in sys.stdin:
        try:
            if len(line) > 1048576:
                raise ValueError("Request exceeds 1 MiB")
            req = json.loads(line)
            reply = policy.decide(replay(req), req.get("seed", 0))
            reply.update(
                backend="river-response",
                base_policy_sha256=policy.digest,
                policy_manifest_sha256=manifest,
                trial=status["trial"],
                postflop_sha256=status["postflop_sha256"],
            )
        except (TypeError, ValueError, KeyError, FloatingPointError) as e:
            reply = dict(ok=False, error=str(e))
        print(json.dumps(reply, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
