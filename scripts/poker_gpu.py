"""Portable FP32 poker fitting kernels. No engine, registry or Linux imports."""

from copy import deepcopy
import hashlib
from pathlib import Path
import time

import numpy as np
import torch


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def device_for(name):
    if name not in ("cpu", "cuda"):
        raise ValueError("Select cpu or cuda explicitly")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"CUDA unavailable (torch {torch.__version__}, CUDA {torch.version.cuda}). "
                "Check nvidia-smi and the CUDA build of PyTorch. No CPU fallback."
            )
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.set_device(0)
        # Force an actual kernel before opening a run directory.
        if not torch.ones(8, device="cuda").sum().item() == 8:
            raise RuntimeError("CUDA preflight failed")
    return torch.device(name)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def draw_plan(sampler, steps, batch_size):
    """Keep the existing NumPy RNG stream and sampling law, vectorize its indexing."""
    if steps <= 0 or batch_size <= 0:
        raise ValueError("Empty draw plan")
    cdf = sampler.cdf
    if not np.isfinite(cdf).all() or cdf[-1] != 1.0 or np.any(np.diff(cdf) < 0):
        raise ValueError("Invalid sampler CDF")
    rows = np.searchsorted(cdf, np.random.random((steps, batch_size)), side="right")
    sampler.draws += np.bincount(rows.ravel(), minlength=len(cdf))
    return rows.astype(np.int64, copy=False)


def ridge(x, target, weights, penalty, device):
    """Same centered two-output weighted regression as train_poker_blind_history."""
    x, y, w = (torch.as_tensor(a, device=device, dtype=torch.float64) for a in (x, target, weights))
    if (
        x.ndim != 2
        or y.shape != (len(x), 2)
        or w.shape != (len(x),)
        or penalty <= 0
        or not torch.all(w > 0)
        or abs(w.sum().item() - 1.0) > 1e-9
    ):
        raise ValueError("Invalid ridge inputs")
    center, intercept = w @ x, w @ y
    scale = torch.sqrt(w @ (x - center).square()).clamp_min(0.05)
    z = (x - center) / scale
    a = z.T * w
    lhs = a @ z + penalty * torch.eye(x.shape[1], dtype=x.dtype, device=device)
    rhs = a @ (y - intercept)
    coef = torch.linalg.solve(lhs, rhs)
    error = (lhs @ coef - rhs).abs().max().item()
    if not error < 1.0e-8:
        raise FloatingPointError("Blind history fit failed")
    return {
        k: v.cpu().numpy()
        for k, v in dict(center=center, intercept=intercept, scale=scale, coef=coef).items()
    }


def fit_regret(net, sampler, rows, device, lr):
    """Fit a detached copy, with a single transfer for the replay and draw plan."""
    x, y = sampler.features, sampler.targets
    if (
        x.dtype != np.float32
        or y.dtype != np.float32
        or x.ndim != 2
        or x.shape[1] != 51
        or y.shape != (len(x), 5)
        or rows.ndim != 2
        or rows.dtype != np.int64
        or not rows.size
        or rows.min() < 0
        or rows.max() >= len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or not np.isin(x[:, 46:51], [0.0, 1.0]).all()
        or (x[:, 46:51].sum(axis=1) < 1).any()
    ):
        raise ValueError("Invalid replay or indices")
    probe = torch.from_numpy(x[rows[0]])
    with torch.no_grad():
        reference = net(probe, probe[:, 46:51])
    model = deepcopy(net).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr, fused=device.type == "cuda")
    sync(device)
    start = time.perf_counter()
    features, targets, indices = (torch.from_numpy(a).to(device) for a in (x, y, rows))
    sync(device)
    loaded = time.perf_counter()
    with torch.no_grad():
        p = features.index_select(0, indices[0])
        actual = model(p, p[:, 46:51]).cpu()
        torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-4)
    sync(device)
    training = time.perf_counter()
    losses, norms = [], []
    for index in indices.unbind():
        batch = features.index_select(0, index)
        legal = batch[:, 46:51]
        output = model(batch, legal)
        loss = (output - targets.index_select(0, index) * legal).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        losses.append(loss.detach())
    # Check every step together. Never commit model or replay after a bad step.
    stats = torch.stack([torch.stack(losses), torch.stack(norms)]).cpu()
    if not torch.isfinite(stats).all():
        raise FloatingPointError("Nonfinite loss or gradient")
    model.cpu().eval()
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise FloatingPointError("Invalid weights")
    if all(torch.equal(a, b) for a, b in zip(net.parameters(), model.parameters(), strict=True)):
        raise ValueError("No weight change")
    with torch.no_grad():
        after = model(probe, probe[:, 46:51])
        if not torch.isfinite(after).all() or torch.any(after[probe[:, 46:51] == 0]):
            raise FloatingPointError("Invalid exported action scores")
    sync(device)
    end = time.perf_counter()
    return model, dict(
        device=str(device),
        steps=len(rows),
        batch_size=rows.shape[1],
        train_rows=int(rows.size),
        transfer_seconds=loaded - start,
        fit_seconds=end - training,
        train_rows_per_second=rows.size / (end - training),
        mean_loss=stats[0].double().mean().item(),
        gradient_norm_max=stats[1].max().item(),
        cpu_probe_max_error=(reference - actual).abs().max().item(),
        draw_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),
    )
