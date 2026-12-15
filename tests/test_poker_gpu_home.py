"""Portable training checks. No dependency on the private cloud weights."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

# The private numerical environment is optional for pure engine tests.
# ruff: noqa: E402
torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import poker_gpu as gpu
import poker_gpu_train as train
from regret_fitting import ConditionalRegretSampler, train_conditional


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(51, 5)

    def forward(self, x, mask):
        return self.layer(x) * mask


def test_sampler_and_cpu_fit_equal_original():
    rng = np.random.default_rng(341)
    x = rng.normal(size=(90, 51)).astype(np.float32)
    x[:, 46:] = [1, 1, 0, 1, 0]
    sampler = SimpleNamespace(
        features=x,
        targets=rng.normal(size=(90, 5)).astype(np.float32),
        cdf=np.linspace(1 / 90, 1, 90),
        draws=np.zeros(90, dtype=int),
    )
    sampler.sample = lambda n: ConditionalRegretSampler.sample(sampler, n)
    model = Net()
    original = deepcopy(model)
    reference = deepcopy(model)
    previous = np.random.get_state()
    try:
        np.random.seed(343)
        rows = gpu.draw_plan(sampler, 11, 16)
        after = np.random.random()
        draws = sampler.draws.copy()
        fitted, stats = gpu.fit_regret(model, sampler, rows, torch.device("cpu"), 0.001)
        np.random.seed(343)
        sampler.draws[:] = 0
        loss = train_conditional(
            reference, sampler, torch.optim.Adam(reference.parameters(), lr=0.001), 11, 16
        )
        assert after == np.random.random()
        np.testing.assert_array_equal(draws, sampler.draws)
        assert loss == pytest.approx(stats["mean_loss"])
        for a, b, c, d in zip(
            model.parameters(),
            original.parameters(),
            fitted.parameters(),
            reference.parameters(),
            strict=True,
        ):
            assert torch.equal(a, b) and torch.equal(c, d)
        x[0, 1] = np.nan
        with pytest.raises(ValueError, match="Invalid replay"):
            gpu.fit_regret(model, sampler, rows, torch.device("cpu"), 0.001)
    finally:
        np.random.set_state(previous)


def test_ridge_weighting_and_intercept():
    rng = np.random.default_rng(22)
    x, y = rng.normal(size=(64, 4)), rng.normal(size=(64, 2))
    w = rng.random(64)
    w /= w.sum()
    result = gpu.ridge(x, y, w, 0.08, torch.device("cpu"))
    z = (x - w @ x) / np.maximum(0.05, np.sqrt(w @ (x - w @ x) ** 2))
    np.testing.assert_allclose(
        result["coef"], np.linalg.solve((z.T * w) @ z + 0.08 * np.eye(4), (z.T * w) @ (y - w @ y))
    )
    np.testing.assert_allclose(result["intercept"], w @ y)


def test_cuda_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        gpu.device_for("cuda")


def test_per_seed_lock_and_partial_trial(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "HOME", tmp_path)
    assert train.latest(342) is None
    with train.run_lock(342), train.run_lock(343):
        with pytest.raises(RuntimeError, match="lock"):
            with train.run_lock(342):
                pytest.fail("Concurrent trial")
    with train.run_lock(342):
        pass
    folder = tmp_path / "runs/20261216-seed-342"
    folder.mkdir()
    with pytest.raises(ValueError, match="incomplete"):
        train.latest(342)
    assert train.latest(343) is None


def test_resume_checks_policy_bundle_seed_and_files(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "HOME", tmp_path)
    parent = dict(original_sha256="cloud", policy_sha256="portable")
    (tmp_path / "manifest.json").write_text(json.dumps({"parents": {"342": parent}}))
    for name in ("postflop.npz", "replay.npz", "blind-fit.npz"):
        (tmp_path / name).write_bytes(b"weights")
    files = {p.name: gpu.sha256(p) for p in tmp_path.glob("*.npz")}
    record = dict(
        seed=342,
        bundle_sha256="pack",
        selected_policy=parent,
        status="complete",
        files=files,
        backend="river-response",
        start_iteration=480,
        end_iteration=486,
        requested_rounds=6,
    )
    (tmp_path / "result.json").write_text(json.dumps(record))
    assert train.verified_trial(tmp_path, 342, "pack") == 486
    for seed, key in ((343, "pack"), (342, "wrong")):
        with pytest.raises(ValueError):
            train.verified_trial(tmp_path, seed, key)
    (tmp_path / "postflop.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed input"):
        train.verified_trial(tmp_path, 342, "pack")
    with pytest.raises(ValueError):
        train.verify(tmp_path, {"../outside": "bad"})
