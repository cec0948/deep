"""Create a private, standalone training bundle using verified cloud checkpoints."""

import argparse
import ast
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED

import numpy as np

from controlled_poker_refit import read, verify_files
from fullhouse_v3_common import ROOT, digest
from poker_blind_history import observation
from run_poker_preflop_pilot import CAMPAIGN, SOURCE, SEEDS, verify_parent
from score_poker_blind_history import frozen
from snapshot_poker_preflop_online import verify_export
from train_poker_average_continuation import load_checkpoint
from train_poker_blind_history import STUDY, blocks, receipts

SCRIPTS = ROOT / "scripts"
VERSION = "poker-home-gpu-v1"


def blind_inputs(dst):
    sha = digest(STUDY / "design.json")
    spec, fit = frozen(sha)
    x, y, w = [], [], []
    cells = receipts(sha, "train")
    for item in cells:
        first = len(x)
        for block, counts, records in blocks(spec, sha, item):
            if block["block"] >= int(item["blocks"] * spec["fit"]["train_fraction"]):
                continue
            for row, _, pay in records:
                x.append(observation(row["state"], counts)[0])
                y.append(pay[1:] - pay[0])
        n = len(x) - first
        if n == 0:
            raise ValueError("Empty training cell")
        w.extend([1.0 / n] * n)
    if len(x) != fit["training_positions"]:
        raise ValueError("Unexpected blind history training count")
    arrays = dict(features=np.asarray(x), targets=np.asarray(y), weights=np.asarray(w) / len(cells))
    for name in ("pooled", "context", "cross"):
        m = read(STUDY / f"models/{name}.json")
        for key in ("center", "scale", "intercept", "coef"):
            arrays[name + "_" + key] = np.asarray(m[key])
    np.savez_compressed(dst / "blind.npz", **arrays)
    return dict(training_rows=len(x), train_sha256=fit["train_sha256"], ridge=spec["fit"]["ridge"])


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reference(path):
    return dict(path=path.name, sha256=digest(path))


def policy_chain(seed, dst):
    root = STUDY.with_name("blind-guard-20261214")
    play = read(root / "play-ready.json")
    if not play["evaluation_complete"] or play["selected"] != "parent" or play["backend"] != "river-response":
        raise ValueError("The selected model lineage changed")
    original = (root / f"play/seed-{seed}/policy.json").resolve()
    src = original
    expected = play["policy_sha256"][str(seed)]
    layers = []
    for name in ("policy", "step", "diverse", "call", "flop"):
        verify_files({src: expected})
        node = read(src)
        if node["seed"] != seed:
            raise ValueError("Wrong seed in policy chain")
        link = "base480" if name == "flop" else "baseline"
        asset = "critic" if name == "flop" else "model"
        file = (src.parent / node[asset]["path"]).resolve()
        verify_files({file: node[asset]["sha256"]})
        target = dst / ("critic.npz" if name == "flop" else name + "-model.json")
        shutil.copyfile(file, target)
        node[asset]["path"] = target.name
        if name == "flop":
            verify_files({SOURCE / "bot/features.py": node["feature_source"]["sha256"]})
            node["feature_source"]["path"] = "../.."
        layers.append((dst / (name + ".json"), node, link))
        ref = node[link]
        src, expected = (src.parent / ref["path"]).resolve(), ref["sha256"]
    verify_files({src: expected})
    assets = read(src)
    portable = dict(format=assets["format"])
    for key in ("preflop", "postflop"):
        ref = assets[key]
        verify_files({ref["path"]: ref["sha256"]})
        target = dst / (key + ".npz")
        shutil.copyfile(ref["path"], target)
        portable[key] = reference(target)
    parent = dst / "base.json"
    write_json(parent, portable)
    for path, node, link in reversed(layers):
        node[link] = reference(parent)
        write_json(path, node)
        parent = path
    write_json(dst / "probes.json", cloud_checks(original))
    return assets, digest(original)


def cloud_checks(original):
    """Reference JSONL answers from the selected Linux policy and native engine."""
    from contextlib import closing
    from fullhouse_runtime import Bridge
    from poker_river_response import RiverResponsePolicy

    policy = RiverResponsePolicy(original)
    rows = []
    changed = set()
    with closing(Bridge()) as engine:
        for deal in range(64):
            button = deal % 6
            state = engine.call(dict(op="reset", seed=2049010000 + deal, button=button))
            actions = []
            # Two players continue to the river. Alternate limps and nonstandard sizes.
            line = [
                225 if deal % 2 else "call",
                *["fold"] * 4,
                "call" if deal % 2 else "check",
                "check",
                "check",
                "check",
                "check",
                (100, 350, 9775)[deal % 3],
                None,
            ]
            for step, move in enumerate(line):
                seat = state["seat_to_act"]
                if step in (0, 5, 6, 7, 8, 11):
                    req = dict(
                        button=button,
                        hero=seat,
                        hole=state["your_cards"],
                        board=state["community_cards"],
                        actions=actions.copy(),
                        seed=700 + deal,
                    )
                    reply = policy.decide(state, req["seed"])
                    key = reply["policy_source"]
                    if deal < 6 or key not in changed:
                        rows.append(
                            dict(
                                request=req,
                                street=state["street"],
                                source=key,
                                action=reply["action"],
                                distribution=reply["distribution"],
                            )
                        )
                    changed.add(key)
                if move is not None:
                    action = (
                        dict(kind="raise", to=move, seat=seat)
                        if isinstance(move, int)
                        else dict(kind=move, seat=seat)
                    )
                    actions.append(action)
                    state = engine.call(dict(op="step", action=action))
            if deal >= 5 and {"first_flop_repair", "river-response"} <= changed:
                return rows
    raise ValueError("Reference cases did not exercise both repairs")


def function_source(file, name, owner=None):
    """Lift pure functions only, without Linux process management or repository paths."""
    import textwrap

    raw = (SCRIPTS / file).read_text()
    tree = ast.parse(raw)
    if owner:
        tree = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    return textwrap.dedent("".join(raw.splitlines(True)[fn.lineno - 1 : fn.end_lineno]))


def portable_runtime(dst):
    helpers = [
        ("fullhouse_runtime.py", "validate_request"),
        ("fullhouse_runtime.py", "decide", "Fullhouse"),
        ("fullhouse_v4_runtime.py", "_strategy", "FullhouseV4"),
        ("poker_river_runtime.py", "action_key"),
        ("poker_river_runtime.py", "legal_menu"),
        ("sample_poker_flop_diagnostic.py", "abstract_indices"),
    ]
    header = "import json\nimport random\nimport numpy as np\nfrom regret_partition import is_opening\n"
    (dst / "home_shared.py").write_text(header + "\n\n".join(function_source(*args) for args in helpers))
    for name in ("policy", "game", "play"):
        shutil.copyfile(SCRIPTS / "poker_home" / (name + ".py"), dst / ("home_" + name + ".py"))
    for name in (
        "river_response",
        "river_value_step",
        "river_call_diverse",
        "river_call_learning",
        "river_dominance",
        "street_progress",
        "flop_repair",
    ):
        file = "poker_" + name + ".py"
        code = (SCRIPTS / file).read_text().split("if __name__ == '__main__':")[0]
        for old, new in [
            ("controlled_poker_refit import read", "home_policy import read"),
            ("fullhouse_v3_common import digest", "poker_gpu import sha256 as digest"),
            ("poker_preflop_specialist import StreetPolicy", "home_policy import StreetPolicy"),
            (
                "poker_river_runtime import action_key, legal_menu",
                "home_shared import action_key, legal_menu",
            ),
            ("sample_poker_flop_diagnostic import abstract_indices", "home_shared import abstract_indices"),
        ]:
            code = code.replace("from " + old, "from " + new)
        (dst / file).write_text(code)
    shutil.copyfile(SOURCE / "bot/deep_cfr_lookup.py", dst / "bot/deep_cfr_lookup.py")
    # The frozen engine accepts only five heads. Support concrete legal raise
    # sizes in the portable copy, including clamped repairs and replayed actions.
    code = (SOURCE / "training/game.py").read_text()
    for old, new in [
        (
            "hole_cards: np.ndarray, action_id: int\n)",
            "hole_cards: np.ndarray, action_id: int, raise_to=None\n)",
        ),
        (
            "chips = _bet_chip_amount(action_id, pot, to_call, my_stack)",
            "chips = raise_to - int(my_bet) if raise_to is not None else _bet_chip_amount(action_id, pot, to_call, my_stack)",
        ),
    ]:
        if code.count(old) != 1:
            raise ValueError("Unexpected game source")
        code = code.replace(old, new)
    (dst / "training/game.py").write_text(code)


def seed_inputs(dst, seed):
    path = dst / f"seed-{seed}"
    path.mkdir()
    spec, original = policy_chain(seed, path)
    parent, checkpoint = load_checkpoint(CAMPAIGN / f"seed-{seed}")
    if (
        parent["seed"] != seed
        or parent["iteration"] != 480
        or len(parent["buffers"]) != 6
        or Path(spec["postflop"]["path"]) != checkpoint / "current.npz"
        or parent["config"]["buffer_capacity"] != 100000
    ):
        raise ValueError("Unexpected recovery source")
    tree = ast.parse((SCRIPTS / "compact_regret.py").read_text())
    mapping = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "ARRAY_MAP" for t in n.targets)
    )
    verify_export(checkpoint / "current.npz", parent["net"], mapping)
    replay = {}
    for i, b in enumerate(parent["buffers"]):
        if b["count"] != 100000 or b["total_seen"] < b["count"]:
            raise ValueError("Unexpected reservoir size")
        for key in ("features", "advantages", "iterations", "total_seen"):
            replay[f"{i}_{key}"] = b[key]
    # Only the RNGs used by traversals, reservoir insertion and index sampling.
    algo, keys, pos, gauss, cache = parent["rng"]["numpy"]
    if algo != "MT19937":
        raise ValueError("Unknown RNG")
    replay.update(
        keys=keys,
        pos=pos,
        gauss=gauss,
        cache=cache,
        generator=json.dumps(parent["rng"]["generator"]),
        iteration=480,
        seed=seed,
    )
    np.savez_compressed(path / "replay.npz", **replay)
    with np.load(path / "replay.npz", allow_pickle=False) as loaded:
        if not all(np.array_equal(v, loaded[k]) for k, v in replay.items()):
            raise ValueError("Replay round trip failed")
    return dict(
        original_sha256=original, policy_sha256=digest(path / "policy.json"), backend="river-response"
    )


def build(path, seeds):
    verify_parent()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        dst = Path(tmp) / "choihome-poker"
        dst.mkdir()
        for file in (
            "poker_gpu.py",
            "poker_gpu_train.py",
            "compact_regret.py",
            "regret_partition.py",
            "regret_fitting.py",
            "scaled_regret_fitting.py",
        ):
            shutil.copyfile(SCRIPTS / file, dst / file)
        for file in (
            "training/__init__.py",
            "training/traverse_fast.py",
            "training/game.py",
            "training/network.py",
            "training/buffer.py",
            "training/r1_support.py",
            "bot/features.py",
            "data/preflop_equity.npz",
        ):
            (dst / file).parent.mkdir(exist_ok=True)
            shutil.copyfile(SOURCE / file, dst / file)
        (dst / "bot/__init__.py").touch()
        portable_runtime(dst)
        shutil.copyfile(ROOT / ".cache/fullhouse-bot/LICENSE", dst / "LICENSE-fullhouse.txt")
        for name in ("setup_choihome.cmd", "run_choihome.cmd", "play_choihome.cmd", "requirements.txt"):
            raw = (SCRIPTS / "poker_home" / name).read_text()
            (dst / name).write_bytes((raw.replace("\n", "\r\n") if name.endswith(".cmd") else raw).encode())
        shutil.copyfile(ROOT / "docs/poker-gpu-home.md", dst / "README.md")
        data = dst / "inputs"
        data.mkdir()
        specs = {str(seed): seed_inputs(data, seed) for seed in seeds}
        blind = blind_inputs(data)
        manifest = dict(
            format=VERSION,
            parents=specs,
            blind=blind,
            base_iteration=480,
            files={p.relative_to(dst).as_posix(): digest(p) for p in sorted(dst.rglob("*")) if p.is_file()},
        )
        (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        archive = Path(tmp) / "export.zip"
        with ZipFile(archive, "x") as z:
            for p in sorted(dst.rglob("*")):
                if p.is_file():
                    z.write(
                        p,
                        p.relative_to(tmp),
                        compress_type=ZIP_STORED if p.name == "replay.npz" else ZIP_DEFLATED,
                    )
        with ZipFile(archive) as z:
            if z.testzip() is not None:
                raise ValueError("Archive verification failed")
        with path.open("xb") as out, archive.open("rb") as src:
            shutil.copyfileobj(src, out)
        if digest(path) != digest(archive):
            raise ValueError("Export differs")
        print(json.dumps(dict(bytes=path.stat().st_size, sha256=digest(path), seeds=seeds, blind=blind)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    build(args.output.resolve(), args.seeds)
