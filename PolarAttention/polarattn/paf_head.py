"""Fit-only PA-F probes for paired pooled 512d pre-output-projection contexts.

The caller provides row-aligned arms and labels from one seed's fit split;
this module neither sees validation at fit time nor persists any data. Both
heads minimize the ordinary mean logistic loss + (ridge / 2) * ||w||² in
one common standardized space. The intercept is not penalized. The ridge
provides uniform curvature in the weights; both classes ensure a finite
unique optimum, with positive local curvature also in the intercept.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


FEATURE_DIM = 512
STD_FLOOR = 1e-4
RIDGE = 1e-3
MAX_ITER = 200
GRAD_L2_TOL = 1e-7
LBFGS_TOL_GRAD = 1e-10  # Optimizer's L-infinity norm in preconditioned coordinates.
LBFGS_TOL_CHANGE = 1e-16
LBFGS_HISTORY = 50
POLISH_MAX_STEPS = 1
POLISH_OBJECTIVE_ULPS = 8
POLISH_HESSIAN_ROWS = 4096


def fit_recipe() -> dict:
    """Primitive metadata for recording the fixed recipe in an external manifest."""
    return {
        "feature_dim": FEATURE_DIM,
        "scale": "equal-size fit-arm population moments, per dimension",
        "std_floor": STD_FLOOR,
        "objective": "mean unweighted binary logistic NLL + (ridge/2)*||weight||^2",
        "ridge": RIDGE,
        "bias_penalized": False,
        "initialization": "zero",
        "device": "cpu",
        "dtype": "float64",
        "optimizer": "LBFGS/strong_wolfe",
        "preconditioner": "per-arm zero-init Hessian Cholesky",
        "max_iter": MAX_ITER,
        "max_eval_factor": 2,
        "history_size": LBFGS_HISTORY,
        "tolerance_grad": LBFGS_TOL_GRAD,
        "tolerance_change": LBFGS_TOL_CHANGE,
        "polish": "above raw gradient gate only; exact Newton, accept lower raw gradient L2 and objective nonincrease within roundoff",
        "polish_max_steps": POLISH_MAX_STEPS,
        "polish_objective_ulps": POLISH_OBJECTIVE_ULPS,
        "polish_hessian_rows": POLISH_HESSIAN_ROWS,
        "grad_l2_tol": GRAD_L2_TOL,
    }


@dataclass(frozen=True)
class Scale:
    mean: Tensor
    std: Tensor  # Population standard deviation after applying STD_FLOOR.


@dataclass(frozen=True)
class Head:
    weight: Tensor
    bias: Tensor  # Scalar intercept.


@dataclass(frozen=True)
class ArmReceipt:
    iterations: int
    evaluations: int  # L-BFGS closure calls, excluding post-L-BFGS work.
    polish_steps: int  # Accepted exact Newton steps after L-BFGS.
    objective: float
    grad_l2: float  # Raw full objective gradient (weight AND bias).


@dataclass(frozen=True)
class FitReceipt:
    n_fit: int  # Per arm.
    n_positive: int  # Labels shared by the two arms, without reweighting.
    max_iter: int
    max_eval: int
    grad_l2_tol: float
    s: ArmReceipt
    m: ArmReceipt


@dataclass(frozen=True)
class FitPair:
    scale: Scale
    s_head: Head
    m_head: Head
    receipt: FitReceipt


@dataclass(frozen=True)
class Prediction:
    margin: Tensor  # CPU FP64 raw logit z, without clipping or rounding.
    pred: Tensor  # CPU int64: class 1 iff margin > 0 (ties are class 0).


class ProbeConvergenceError(RuntimeError):
    """Either arm missed the numerical gate; neither fitted head is returned."""

    def __init__(self, receipt: FitReceipt) -> None:
        self.receipt = receipt
        super().__init__(
            f"PA-F probe failed gradient L2 gate {receipt.grad_l2_tol:g}: "
            f"S={receipt.s.grad_l2:.6g}, M={receipt.m.grad_l2:.6g}"
        )


def _check_finite(tensor: Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all().item():
        raise ValueError(f"{name} contains nonfinite values")


def _features(tensor: Tensor, name: str) -> Tensor:
    if (
        not isinstance(tensor, Tensor)
        or tensor.layout != torch.strided
        or not tensor.is_floating_point()
        or tensor.ndim != 2
        or tensor.shape[1] != FEATURE_DIM
    ):
        raise ValueError(f"{name} must be a dense floating-point [n, {FEATURE_DIM}] tensor")
    cpu = tensor.detach().to(device="cpu", dtype=torch.float64).contiguous()
    _check_finite(cpu, name)
    return cpu


def _labels(labels: Tensor, n: int) -> Tensor:
    if (
        not isinstance(labels, Tensor)
        or labels.layout != torch.strided
        or labels.is_complex()
        or labels.is_quantized
        or labels.shape != (n,)
    ):
        raise ValueError("labels must be a dense binary tensor of shape [n]")
    target = labels.detach().to(device="cpu", dtype=torch.float64)
    if not ((target == 0) | (target == 1)).all().item():
        raise ValueError("labels must contain only 0 and 1")
    return target


def _common_scale(s: Tensor, m: Tensor) -> Scale:
    # Equal-size population moment merge; avoids allocating a concatenated [2n, d].
    s_var, s_mean = torch.var_mean(s, dim=0, correction=0)
    m_var, m_mean = torch.var_mean(m, dim=0, correction=0)
    mean = 0.5 * s_mean + 0.5 * m_mean
    half_gap = 0.5 * s_mean - 0.5 * m_mean
    std = (0.5 * s_var + 0.5 * m_var + half_gap.square()).sqrt().clamp_min_(STD_FLOOR)
    _check_finite(mean, "fit mean")
    _check_finite(std, "fit std")
    return Scale(mean, std)


def _standardize(x: Tensor, scale: Scale) -> Tensor:
    standardized = x - scale.mean
    standardized.div_(scale.std)
    _check_finite(standardized, "standardized features")
    return standardized


def _objective(x: Tensor, sign: Tensor, theta: Tensor) -> tuple[Tensor, Tensor]:
    # sign=2*y-1. This softplus form avoids subtracting two large terms;
    # sigmoid(-z) for class 1 preserves small gradient tails when z is large.
    w, b = theta[:-1], theta[-1]
    neg_margin = -sign * (x.mv(w) + b)
    _check_finite(neg_margin, "solver margins")
    residual = -sign * neg_margin.sigmoid() / x.shape[0]
    loss = torch.logaddexp(neg_margin.new_zeros(()), neg_margin).mean() + (0.5 * RIDGE) * w.dot(w)
    grad = torch.cat((x.T.mv(residual) + RIDGE * w, residual.sum().reshape(1)))
    _check_finite(loss, "solver objective")
    _check_finite(grad, "solver gradient")
    return loss, grad


def _preconditioner(x: Tensor) -> Tensor:
    # The Hessian at zero is X_aug.T @ X_aug / (4n) with ridge on the weights.
    # Assemble the intercept blocks without allocating an augmented data matrix.
    d = FEATURE_DIM
    hessian = x.new_empty((d + 1, d + 1))
    hessian[:d, :d] = (x.T @ x).mul_(0.25 / x.shape[0])
    hessian.diagonal()[:d].add_(RIDGE)
    cross = x.mean(dim=0).mul_(0.25)
    hessian[:d, d] = hessian[d, :d] = cross
    hessian[d, d] = 0.25
    chol = torch.linalg.cholesky(hessian)
    eye = torch.eye(d + 1, dtype=x.dtype, device=x.device)
    return torch.linalg.solve_triangular(chol, eye, upper=False)


def _newton_candidate(
    x: Tensor, theta: Tensor, grad: Tensor, check_stop: Callable[[], None] | None,
) -> Tensor | None:
    # Hessian uses sigmoid(z)*sigmoid(-z), stable even when sigmoid(z) rounds to 1.
    d = FEATURE_DIM
    logits = x.mv(theta[:d]) + theta[d]
    curvature = (logits.sigmoid() * (-logits).sigmoid()) / x.shape[0]
    hessian = x.new_zeros((d + 1, d + 1))
    gram = hessian[:d, :d]
    cross = x.new_zeros(d)
    for rows, curv in zip(x.split(POLISH_HESSIAN_ROWS), curvature.split(POLISH_HESSIAN_ROWS)):
        if check_stop is not None:
            check_stop()
        weighted = rows * curv.sqrt().unsqueeze(1)
        gram.addmm_(weighted.T, weighted)
        cross.addmv_(rows.T, curv)
    gram.diagonal().add_(RIDGE)
    hessian[:d, d] = hessian[d, :d] = cross
    hessian[d, d] = curvature.sum()
    chol, info = torch.linalg.cholesky_ex(hessian)
    if info.item() != 0:
        return None
    return theta - torch.cholesky_solve(grad.unsqueeze(1), chol).squeeze(1)


def _fit_arm(
    x: Tensor, sign: Tensor, max_iter: int, max_eval: int, check_stop: Callable[[], None] | None,
) -> tuple[Head, ArmReceipt]:
    if check_stop is not None:
        check_stop()
    # With H(0) = L L^T, solve over u = L^T theta. This is just a change of
    # coordinates: no whitening of the feature scale or of the ridge penalty.
    inv_chol = _preconditioner(x)
    u = x.new_zeros(FEATURE_DIM + 1)
    solver = torch.optim.LBFGS(
        [u], max_iter=max_iter, max_eval=max_eval, history_size=LBFGS_HISTORY,
        tolerance_grad=LBFGS_TOL_GRAD, tolerance_change=LBFGS_TOL_CHANGE,
        line_search_fn="strong_wolfe",
    )

    @torch.no_grad()
    def closure() -> Tensor:
        if check_stop is not None:
            check_stop()
        loss, grad = _objective(x, sign, inv_chol.T.mv(u))
        u.grad = inv_chol.mv(grad)
        _check_finite(u.grad, "preconditioned solver gradient")
        return loss

    solver.step(closure)
    # Recompute the raw gradient at the returned iterate, not at a trial point.
    theta = inv_chol.T.mv(u)
    loss, grad = _objective(x, sign, theta)
    grad_l2 = grad.norm().item()
    if not math.isfinite(grad_l2):
        raise ValueError("solver gradient L2 norm contains nonfinite values")
    objective = loss.item()
    polish_steps = 0
    # Near stationarity, the Armijo decrease can round to zero while the raw
    # gradient still exceeds the gate. Use curvature to resolve that last step.
    for _ in range(POLISH_MAX_STEPS):
        if grad_l2 <= GRAD_L2_TOL:
            break
        candidate = _newton_candidate(x, theta, grad, check_stop)
        if candidate is None or not torch.isfinite(candidate).all().item():
            break
        try:
            next_loss, next_grad = _objective(x, sign, candidate)
        except ValueError:  # Nonfinite trial objective, margins or gradient.
            break
        next_objective = next_loss.item()
        next_norm = next_grad.norm().item()
        roundoff = POLISH_OBJECTIVE_ULPS * math.ulp(max(1.0, abs(objective)))
        if not (next_norm < grad_l2 and next_objective <= objective + roundoff):
            break
        theta, grad = candidate, next_grad
        objective, grad_l2 = next_objective, next_norm
        polish_steps += 1
    state = solver.state[u]
    return Head(theta[:-1].clone(), theta[-1].clone()), ArmReceipt(
        iterations=state["n_iter"],
        evaluations=state["func_evals"],
        polish_steps=polish_steps,
        objective=objective,
        grad_l2=grad_l2,
    )


@torch.no_grad()
def fit_pair(
    s_fit: Tensor,
    m_fit: Tensor,
    labels: Tensor,
    *,
    max_iter: int = MAX_ITER,
    check_stop: Callable[[], None] | None = None,
) -> FitPair:
    """Zero-init CPU/FP64 full-batch L-BFGS, with identical caps for both arms.

    If supplied, check_stop() may raise to abort the fit; it is called before
    setup, before each arm's preconditioner, at each solver closure and
    between row blocks of any post-L-BFGS Newton polish.

    Writing d=512, per arm the preconditioner (and any polish) costs
    O(n*d² + d³); each closure costs O(n*d + d²), mostly two passes over
    the features. The fit holds the paired FP64 inputs plus one standardized
    arm at a time and up to one weighted row block for polish. For
    repeatability keep the CPU/PyTorch runtime and thread
    settings fixed; there is no RNG or change to process-global thread settings.
    """
    if type(max_iter) is not int or not 1 <= max_iter <= MAX_ITER:
        raise ValueError(f"max_iter must be an integer in [1, {MAX_ITER}]")
    if check_stop is not None:
        check_stop()
    s = _features(s_fit, "s_fit")
    m = _features(m_fit, "m_fit")
    if s.shape != m.shape:
        raise ValueError("fit arms must have the same shape")
    n = s.shape[0]
    target = _labels(labels, n)
    n_positive = int(target.sum().item())
    if not 0 < n_positive < n:
        raise ValueError("fit labels must contain both classes")
    sign = 2 * target - 1
    scale = _common_scale(s, m)
    max_eval = 2 * max_iter  # L-BFGS checks this soft limit after each line search.
    s_head, s_receipt = _fit_arm(_standardize(s, scale), sign, max_iter, max_eval, check_stop)
    m_head, m_receipt = _fit_arm(_standardize(m, scale), sign, max_iter, max_eval, check_stop)
    receipt = FitReceipt(n, n_positive, max_iter, max_eval, GRAD_L2_TOL, s_receipt, m_receipt)
    if max(s_receipt.grad_l2, m_receipt.grad_l2) > GRAD_L2_TOL:
        raise ProbeConvergenceError(receipt)
    return FitPair(scale, s_head, m_head, receipt)


@torch.no_grad()
def predict(features: Tensor, scale: Scale, head: Head) -> Prediction:
    """Apply a fitted arm with the shared fit scale; never update fit state."""
    x = _standardize(_features(features, "prediction features"), scale)
    margin = x.mv(head.weight) + head.bias
    _check_finite(margin, "prediction margins")
    return Prediction(margin, (margin > 0).to(torch.int64))
