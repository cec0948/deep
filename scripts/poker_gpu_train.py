"""Standalone home trial. Run from an extracted, verified poker-home-gpu-v1 bundle."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

# Configure BLAS and asset paths before importing the numerical runtime.
# ruff: noqa: E402
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from poker_gpu import device_for, draw_plan, fit_regret, ridge, sha256

HOME = Path(__file__).resolve().parent
CAPACITY = 100_000
BATCH, STEPS, TRAVERSALS, LR = 512, 768, 256, 0.001
VERSION = "poker-home-gpu-v1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def verify(folder, files):
    for name, expected in files.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file() or sha256(path) != expected:
            raise ValueError("Missing or changed input: " + name)


def blind_probe(data, spec, device, out):
    """Reproduce the three historical fits, excluding validation and holdout deals."""
    proof, results = {}, {}
    with np.load(data / "blind.npz", allow_pickle=False) as b:
        x, y, w = b["features"], b["targets"], b["weights"]
        if len(x) != spec["training_rows"]:
            raise ValueError("Training row count differs")
        for mode in ("pooled", "context", "cross"):
            n = len(b[mode + "_center"])
            fitted = ridge(x[:, :n], y, w, spec["ridge"], device)
            errors = []
            for name, value in fitted.items():
                key = mode + "_" + name
                errors.append(float(np.max(np.abs(value - b[key]))))
                results[key] = value
            if not max(errors) < 1.0e-7:
                raise ValueError("Regression differs from the verified CPU model")
            proof[mode] = max(errors)
    np.savez(out / "blind-fit.npz", **results)
    return dict(training_rows=len(x), max_absolute_errors=proof)


def load_weights(path):
    from compact_regret import ARRAY_MAP, CompactRegretNet

    net = CompactRegretNet()
    with np.load(path, allow_pickle=False) as f:
        for module, prefix in ((net.main, ""), (net.opening, "opening_")):
            module.load_state_dict({k: torch.from_numpy(f[prefix + v]) for k, v in ARRAY_MAP.items()})
        net.main_scales.copy_(torch.from_numpy(f["main_scales"]))
        net.opening_scale.copy_(torch.from_numpy(f["opening_scale"]))
    if not all(torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("Nonfinite network")
    return net.eval()


def restore_replay(path, seed, iteration):
    from training.buffer import ReservoirBuffer

    buffers = []
    rng = np.random.default_rng()
    with np.load(path, allow_pickle=False) as r:
        if int(r["seed"]) != seed or int(r["iteration"]) != iteration:
            raise ValueError("Wrong source seed or iteration")
        for i in range(6):
            state = {k: r[f"{i}_{k}"] for k in ("features", "advantages", "iterations")}
            for k, shape in [
                ("features", (CAPACITY, 51)),
                ("advantages", (CAPACITY, 5)),
                ("iterations", (CAPACITY,)),
            ]:
                a = state[k]
                if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
                    raise ValueError("Corrupt replay " + k)
            total = int(r[f"{i}_total_seen"])
            if total < CAPACITY or not (
                0 < state["iterations"].min() <= state["iterations"].max() <= iteration
            ):
                raise ValueError("Invalid replay age or count")
            buf = ReservoirBuffer(CAPACITY, 51)
            buf.load_state_dict(dict(state, count=CAPACITY, total_seen=total))
            buffers.append(buf)
        rng.bit_generator.state = json.loads(r["generator"].item())
        np.random.set_state(("MT19937", r["keys"], int(r["pos"]), int(r["gauss"]), float(r["cache"])))
    return buffers, rng


def sampler_for(buffers):
    from compact_regret import ReplayView
    from regret_partition import base_strata
    from scaled_regret_fitting import ScaledRegretSampler

    views = []
    for buf in buffers:
        x = buf.features[: len(buf)]
        streets = x[:, 17:21]
        if not np.isin(streets, (0.0, 1.0)).all() or not (streets.sum(axis=1) == 1).all():
            raise ValueError("Bad street encoding")
        mask = streets[:, 0] == 0
        views.append(ReplayView(x[mask], buf.advantages[: len(buf)][mask], buf.iterations[: len(buf)][mask]))
    sampler = ScaledRegretSampler(views, base_strata, "stratum-scaled-feature-conditional")
    if (
        sampler.groups.min() < 10
        or sampler.groups.max() > 21
        or not (sampler.features[:, 18:21].sum(axis=0) > 0).all()
    ):
        raise ValueError("Expected postflop samples on all three streets")
    return sampler


@contextmanager
def run_lock(seed):
    """Non-blocking, per-seed OS lock. The OS releases it even on process exit."""
    runs = HOME / "runs"
    runs.mkdir(exist_ok=True)
    with (runs / f"seed-{seed}.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Cannot lock this seed. Check for another running trial.") from error
        yield


def latest(seed):
    runs = sorted(p for p in (HOME / "runs").glob(f"*-seed-{seed}") if p.is_dir())
    if not runs:
        return None
    if not (runs[-1] / "result.json").is_file():
        raise ValueError("Most recent trial incomplete. Check progress.json and choose --resume explicitly.")
    return runs[-1]


def verified_trial(source, seed, bundle):
    prior = read(source / "result.json")
    if (
        prior["seed"] != seed
        or prior["bundle_sha256"] != bundle
        or prior["status"] != "complete"
        or prior.get("backend") != "river-response"
        or prior["selected_policy"] != read(HOME / "manifest.json")["parents"][str(seed)]
        or prior["end_iteration"] != prior["start_iteration"] + prior["requested_rounds"]
        or not 1 <= prior["requested_rounds"] <= 24
        or set(prior["files"]) != {"postflop.npz", "replay.npz", "blind-fit.npz"}
    ):
        raise ValueError("Resume needs a complete matching trial")
    verify(source, prior["files"])
    return prior["end_iteration"]


def save_checkpoint(out, seed, iteration, buffers, rng, model):
    from compact_regret import export_compact

    export_compact(model, out / "postflop.npz")
    restored = load_weights(out / "postflop.npz")
    if not all(torch.equal(t, restored.state_dict()[k]) for k, t in model.state_dict().items()):
        raise ValueError("Export does not reproduce weights")
    arrays = {}
    for i, buf in enumerate(buffers):
        for k, v in buf.state_dict().items():
            if k != "count":
                arrays[f"{i}_{k}"] = v
    _, keys, pos, gauss, cache = np.random.get_state()
    arrays.update(
        keys=keys,
        pos=pos,
        gauss=gauss,
        cache=cache,
        seed=seed,
        iteration=iteration,
        generator=json.dumps(rng.bit_generator.state),
    )
    # One bounded checkpoint per run. Compression is timed outside the fit.
    np.savez_compressed(out / "replay.npz", **arrays)
    with np.load(out / "replay.npz", allow_pickle=False) as f:
        if not all(np.array_equal(v, f[k]) for k, v in arrays.items()):
            raise ValueError("Replay export differs")
    return {name: sha256(out / name) for name in ("postflop.npz", "replay.npz", "blind-fit.npz")}


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = device_for(args.device)
    label = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU reference"
    print(f"{label} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)
    manifest = read(HOME / "manifest.json")
    bundle = sha256(HOME / "manifest.json")
    if manifest["format"] != VERSION or str(args.seed) not in manifest["parents"]:
        raise ValueError("Wrong bundle or missing seed")
    verify(HOME, manifest["files"])
    os.environ["BOT_DATA_DIR"] = str(HOME / "data")
    seed_root = HOME / f"inputs/seed-{args.seed}"
    source = seed_root
    iteration = manifest["base_iteration"]
    from compact_regret import ARRAY_MAP
    from home_policy import load_policy, backbone
    from home_play import check_policy
    from home_game import collect

    policy = load_policy(seed_root)
    proof = check_policy(policy, seed_root)
    print("Selected policy checked:", proof, flush=True)
    if args.continue_latest:
        args.resume = latest(args.seed)
    if args.resume:
        print("Resuming:", args.resume, flush=True)
        source = args.resume.resolve()
        iteration = verified_trial(source, args.seed, bundle)
        policy = load_policy(seed_root, source / "postflop.npz")
        check_policy(policy, seed_root, original=False)
    if args.check:
        load_weights(source / "postflop.npz")
        restore_replay(source / "replay.npz", args.seed, iteration)
        print("Replay restored:", iteration, flush=True)
        return
    if args.rounds < 1 or args.rounds > 24:
        raise ValueError("Use 1 to 24 rounds per trial")
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = HOME / "runs" / f"{tag}-seed-{args.seed}"
    out.mkdir(parents=True)
    print("Output:", out, flush=True)
    info = dict(
        status="running",
        device=str(device),
        gpu=label if device.type == "cuda" else None,
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        seed=args.seed,
        bundle_sha256=bundle,
        start_iteration=iteration,
        requested_rounds=args.rounds,
        model_promoted=False,
        evaluation_complete=False,
        history_average=False,
        rounds=[],
        backend="river-response",
        source_postflop_sha256=backbone(policy).digest,
        source_replay_sha256=sha256(source / "replay.npz"),
        selected_policy=manifest["parents"][str(args.seed)],
        reference=proof,
        fixed=["preflop", "flop_repair", "river_corrections"],
    )
    write(out / "progress.json", info)
    try:
        info["blind_fit"] = blind_probe(HOME / "inputs", manifest["blind"], device, out)
        print("Blind training rows:", info["blind_fit"]["training_rows"], "CPU parity OK", flush=True)
        specialist = load_weights(seed_root / "preflop.npz")
        model = load_weights(source / "postflop.npz")
        if not all(
            torch.equal(t, specialist.opening.state_dict()[k]) for k, t in model.opening.state_dict().items()
        ):
            raise ValueError("Opening policy changed")
        buffers, rng = restore_replay(source / "replay.npz", args.seed, iteration)
        for i in range(args.rounds):
            iteration += 1
            start = time.perf_counter()
            print(f"Collecting corrected self-play {i + 1}/{args.rounds}...", flush=True)
            data = collect(policy, buffers, rng, iteration, TRAVERSALS)
            collected = time.perf_counter()
            sampler = sampler_for(buffers)
            rows = draw_plan(sampler, STEPS, BATCH)
            prepared = time.perf_counter()
            data.update(
                iteration=iteration,
                traversals=TRAVERSALS,
                collect_seconds=collected - start,
                prepare_seconds=prepared - collected,
                replay_rows=sum(map(len, buffers)),
                fit_draws_by_street=[
                    int(sampler.draws[sampler.features[:, j] == 1].sum()) for j in (18, 19, 20)
                ],
            )
            if sum(data["fit_draws_by_street"]) != STEPS * BATCH or min(data["fit_draws_by_street"]) <= 0:
                raise ValueError("Invalid street sampling budget")
            if not i and args.compare and device.type == "cuda" and not args.resume:
                print("Timing identical first-round samples on CPU...", flush=True)
                _, cpu = fit_regret(model.main, sampler, rows, torch.device("cpu"), LR)
                info["cpu_reference"] = cpu
            fitted, stats = fit_regret(model.main, sampler, rows, device, LR)
            if not i and "cpu_reference" in info:
                if stats["draw_sha256"] != cpu["draw_sha256"]:
                    raise ValueError("Draw mismatch")
                info["first_fit_speedup"] = cpu["fit_seconds"] / stats["fit_seconds"]
                print(f"First-round fit CPU/GPU: {info['first_fit_speedup']:.2f}x (fit only)", flush=True)
            model.main = fitted
            groups = np.unique(sampler.groups)
            model.main_scales[groups] = torch.from_numpy(sampler.scales[groups])
            # Feed the updated neural network back into the existing corrections.
            weights = backbone(policy).lookup._models[0]
            for key, name in ARRAY_MAP.items():
                weights[name] = fitted.state_dict()[key].numpy()
            data.update(stats)
            info["rounds"].append(data)
            write(out / "progress.json", info)
            print(
                f"{i + 1}/{args.rounds} | seat {data['traverser']} | collected {data['new_rows']} | "
                f"fit {stats['fit_seconds']:.2f}s | loss {stats['mean_loss']:.6f}",
                flush=True,
            )
        print("Saving and verifying checkpoint...", flush=True)
        files = save_checkpoint(out, args.seed, iteration, buffers, rng, model)
        candidate = load_policy(seed_root, out / "postflop.npz")
        info["candidate_check"] = check_policy(candidate, seed_root, original=False)
        if info["candidate_check"] != check_policy(policy, seed_root, original=False):
            raise ValueError("Saved and in-memory candidate differ")
        info.update(
            status="complete",
            end_iteration=iteration,
            files=files,
            peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
        )
        write(out / "progress.json", info)
        write(out / "result.json", info)
        print("Trial complete. No model promotion. Report:", out / "result.json", flush=True)
    except BaseException as e:
        write(out / "progress.json", dict(info, status="failed", error=f"{type(e).__name__}: {e}"))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument(
        "--check", action="store_true", help="Check availability and run a small tensor operation"
    )
    parser.add_argument("--seed", type=int, default=342)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--compare", action="store_true", help="Also time a CPU copy of the first CUDA fit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--continue-latest",
        action="store_true",
        help="Continue the last local run, or start with the selected source on first use",
    )
    mode.add_argument(
        "--resume", type=Path, help="Explicitly continue from a completed portable trial directory"
    )
    try:
        args = parser.parse_args()
        if args.check:
            run(args)
        else:
            with run_lock(args.seed):
                run(args)
    except (ValueError, RuntimeError, FileNotFoundError) as error:
        sys.exit(str(error))
