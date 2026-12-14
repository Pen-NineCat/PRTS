"""PE0 PolarEnc operators and the paired, stateless classification backbone."""

from __future__ import annotations

import math
from typing import Literal, TypedDict

import numpy as np
import torch
from torch import Tensor, nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

Mode = Literal["binary", "magnitude", "signed"]
MIN_THETA = 1e-3
MIN_INITIAL_THETA = 2e-3
RATE_TARGET = 0.20


class QuantizationStats(TypedDict):
    """Counts are [T,C]; denominator is the valid-token count per (t,c)."""

    pos: Tensor
    neg: Tensor
    event: Tensor
    near_pos: Tensor
    near_neg: Tensor
    denominator: Tensor
    theta: Tensor
    window: Tensor
    codes: Tensor


class CalibrationStats(TypedDict):
    """Per-slot CPU summaries; denominator counts valid tokens times C."""

    pos: Tensor
    neg: Tensor
    event: Tensor
    tie_pos: Tensor
    tie_neg: Tensor
    rate: Tensor
    theta: Tensor
    window: Tensor
    denominator: int


def _check_mode(mode: str) -> None:
    if mode not in ("binary", "magnitude", "signed"):
        raise ValueError(f"unknown quantization mode: {mode!r}")


def _check_mask(mask: Tensor, shape: torch.Size, device: torch.device) -> None:
    if mask.ndim != 2 or mask.shape != shape or mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean [B,L] and match the input")
    if mask.device != device:
        raise ValueError("valid_mask and input must be on the same device")
    if not mask.numel() or not mask.any(dim=1).all().item():
        raise ValueError("each input sample must contain at least one valid token")


def _slot(x: Tensor) -> Tensor:
    return x[:, None, None, None]


class _HardPolar(torch.autograd.Function):
    """Save U once; form both hard paths here and their triangular VJP together."""

    @staticmethod
    def forward(ctx, u, theta_pos, theta_neg, window, mask, mode):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(u, theta_pos, theta_neg, window, mask)
        ctx.mode = mode
        codes = (u > _slot(theta_pos)).to(u.dtype)
        codes.masked_fill_(~mask[None, :, :, None], 0)
        if mode == "binary":
            return codes
        neg = (u < -_slot(theta_neg)) & mask[None, :, :, None]
        if mode == "magnitude":
            return codes.add_(neg)
        events = codes + neg
        return codes.add_(neg, alpha=-1), events

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        u, theta_pos, theta_neg, window, mask = ctx.saved_tensors
        ds = grads[0]
        df = grads[1] if ctx.mode == "signed" else None
        invalid = ~mask[None, :, :, None]

        def branch(theta: Tensor, negative: bool, upstream: Tensor) -> Tensor:
            margin = u - _slot(theta) if not negative else u.neg().sub_(_slot(theta))
            h = _slot(window)
            return (
                margin.abs_().div_(h).neg_().add_(1).clamp_min_(0).div_(h)
                .mul_(upstream).masked_fill_(invalid, 0)
            )

        pos_grad = df if ds is None else ds if df is None else ds + df
        du = branch(theta_pos, False, pos_grad)
        dpos = -du.sum(dim=(1, 2, 3))
        dneg = None
        if ctx.mode != "binary":
            neg_grad = ds
            if ctx.mode == "signed":
                neg_grad = df if ds is None else -ds if df is None else df - ds
            neg = branch(theta_neg, True, neg_grad)
            dneg = -neg.sum(dim=(1, 2, 3))
            du.sub_(neg)
        return du, dpos, dneg, None, None, None


def _quantize(
    u: Tensor,
    mask: Tensor,
    theta: Tensor,
    window: Tensor,
    mode: Mode,
    negative_theta: Tensor,
) -> tuple[Tensor, Tensor]:
    with torch.no_grad():
        good = torch.isfinite(u).all()
        for x in (theta, window) if negative_theta is theta else (theta, negative_theta, window):
            good = good & (torch.isfinite(x) & (x > 0)).all()
        if not good.item():
            raise ValueError("quantization requires finite preactivations and finite positive thresholds/windows")
    result = _HardPolar.apply(u, theta, negative_theta, window, mask, mode)
    # The S and F branches coincide algebraically for binary and magnitude.
    return result if mode == "signed" else (result, result)


def quantize(
    u: Tensor,
    valid_mask: Tensor,
    theta: Tensor,
    window: Tensor,
    mode: Mode,
    *,
    negative_theta: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Return hard codes and differentiable hard events for [T,B,L,C] input.

    Thresholds and fixed surrogate windows have shape [T]. The optional negative
    threshold is a positive magnitude, for stand-alone asymmetric operator probes;
    the PE0 encoder and classifier always use shared symmetric thresholds.
    """
    _check_mode(mode)
    if u.ndim != 4 or not u.is_floating_point() or not u.numel():
        raise ValueError("u must be a nonempty floating-point tensor [T,B,L,C]")
    _check_mask(valid_mask, u.shape[1:3], u.device)
    if negative_theta is None:
        negative_theta = theta
    for x in (theta, negative_theta, window):
        if x.shape != (u.shape[0],) or x.dtype != u.dtype or x.device != u.device:
            raise ValueError("thresholds/windows must be [T] and match the input dtype/device")
    return _quantize(u, valid_mask, theta, window, mode, negative_theta)


@torch.no_grad()
def _stats(u: Tensor, mask: Tensor, theta: Tensor, window: Tensor, mode: Mode, codes: Tensor) -> QuantizationStats:
    valid = mask[None, :, :, None]
    p, h = _slot(theta), _slot(window)

    def count(entries: Tensor) -> Tensor:
        return entries.logical_and_(valid).sum(dim=(1, 2), dtype=torch.int64)

    pos = count(u > p)
    near_pos = count((u - p).abs_() < h)
    if mode == "binary":
        neg, near_neg = torch.zeros_like(pos), torch.zeros_like(pos)
    else:
        neg = count(u < -p)
        near_neg = count((u + p).abs_() < h)
    return {
        "pos": pos,
        "neg": neg,
        "event": pos + neg,
        "near_pos": near_pos,
        "near_neg": near_neg,
        "denominator": mask.sum(dtype=torch.int64),
        "theta": theta.detach(),
        "window": window.detach().clone(),
        "codes": codes.detach(),
    }


def _inverse_softplus(y: Tensor) -> Tensor:
    return y + torch.log(-torch.expm1(-y))


class _PolarQuantizer(nn.Module):
    def __init__(self, steps: int, mode: Mode):
        super().__init__()
        _check_mode(mode)
        self.mode = mode
        raw = _inverse_softplus(torch.tensor(1.0 - MIN_THETA))
        self.rho = nn.Parameter(raw.repeat(steps))
        self.register_buffer("window", torch.full((steps,), 0.5))

    @property
    def theta(self) -> Tensor:
        return F.softplus(self.rho) + MIN_THETA

    def forward(self, u: Tensor, mask: Tensor, *, diagnostics: bool = False):
        theta = self.theta
        codes, events = _quantize(u, mask, theta, self.window, self.mode, theta)
        stats = _stats(u, mask, theta, self.window, self.mode, codes) if diagnostics else None
        return codes, events, stats

    @torch.no_grad()
    def set_calibration(self, theta: Tensor, window: Tensor) -> None:
        # Invert in float64, then store in the parameter's FP32 dtype.
        self.rho.copy_(_inverse_softplus(theta.to(torch.float64) - MIN_THETA))
        self.window.copy_(window)


def _init_projection(layer: nn.Linear) -> None:
    nn.init.normal_(layer.weight, std=1 / math.sqrt(layer.in_features))
    nn.init.zeros_(layer.bias)


class PolarEncoder(nn.Module):
    """Standalone stateless [B,L,d_in] -> [T,B,L,width] encoder."""

    def __init__(self, d_in: int, width: int, *, steps: int = 4, mode: Mode = "binary"):
        super().__init__()
        if min(d_in, width, steps) <= 0:
            raise ValueError("d_in, width and steps must be positive")
        _check_mode(mode)
        self.steps, self.width = steps, width
        # One GEMM with independent weight and bias row blocks for each t.
        self.projection = nn.Linear(d_in, steps * width)
        _init_projection(self.projection)
        self.quantizer = _PolarQuantizer(steps, mode)

    @property
    def mode(self) -> Mode:
        return self.quantizer.mode

    @property
    def theta(self) -> Tensor:
        return self.quantizer.theta

    @property
    def window(self) -> Tensor:
        return self.quantizer.window

    def _project(self, x: Tensor) -> Tensor:
        return self.projection(x).unflatten(-1, (self.steps, self.width)).permute(2, 0, 1, 3).contiguous()

    def forward(self, x: Tensor, valid_mask: Tensor, *, diagnostics: bool = False):
        if x.ndim != 3 or x.shape[-1] != self.projection.in_features or not x.is_floating_point():
            raise ValueError("x must be floating-point [B,L,d_in]")
        _check_mask(valid_mask, x.shape[:2], x.device)
        codes, _, stats = self.quantizer(self._project(x), valid_mask, diagnostics=diagnostics)
        return (codes, stats) if diagnostics else codes

    def encode(self, x: Tensor, valid_mask: Tensor, *, diagnostics: bool = False):
        return self(x, valid_mask, diagnostics=diagnostics)


class _TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, ff_width: int):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, ff_width)
        self.fc2 = nn.Linear(ff_width, width)

    def forward(self, codes: Tensor, mask: Tensor) -> Tensor:
        steps, batch, length, width = codes.shape
        x = codes.reshape(steps * batch, length, width)
        valid = mask.repeat(steps, 1)
        qkv = self.qkv(self.attn_norm(x)).reshape(steps * batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        # No flash or memory-efficient backend, including on CUDA. TF32 and
        # cuBLAS determinism are process-level settings set by the runner.
        with sdpa_kernel(SDPBackend.MATH):
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :], dropout_p=0.0)
        x = x + self.out(a.transpose(1, 2).reshape(steps * batch, length, width))
        x = x + self.fc2(F.gelu(self.fc1(self.ff_norm(x))))
        return x.masked_fill(~valid[:, :, None], 0).reshape(steps, batch, length, width)


def _rate_loss(events: Tensor, valid_tokens: Tensor) -> Tensor:
    rate = events.sum(dim=(1, 2, 3)) / (valid_tokens * events.shape[-1])
    return (rate - RATE_TARGET).abs().mean()


def _rms_sum(values: np.ndarray) -> np.ndarray:
    # Accumulate in float64 without materializing a float64 copy of all U.
    return np.einsum("ti,ti->t", values, values, dtype=np.float64)


def _window(squares: np.ndarray, count: int) -> Tensor:
    return torch.from_numpy((0.5 * np.maximum(np.sqrt(squares / count), 0.01)).astype(np.float32))


def _quantiles(values: np.ndarray, mode: Mode) -> Tensor:
    # Exact linear 0.8 quantile; only one flat float32 slot scratch at a time.
    rank = (values.shape[1] - 1) * 0.8
    lo, hi = math.floor(rank), math.ceil(rank)
    result = []
    for row in values:
        scratch = row.copy() if mode == "binary" else np.abs(row)
        scratch.partition((lo, hi))
        lower, upper = float(scratch[lo]), float(scratch[hi])
        result.append(max(lower + (rank - lo) * (upper - lower), MIN_INITIAL_THETA))
    return torch.tensor(result, dtype=torch.float64)


def _calibration_stats(values: np.ndarray, quantizer: _PolarQuantizer) -> CalibrationStats:
    theta = quantizer.theta.detach().cpu()
    pos, neg, tie_pos, tie_neg = [], [], [], []
    for row, t in zip(values, theta.numpy(), strict=True):
        pos.append(np.count_nonzero(row > t))
        tie_pos.append(np.count_nonzero(row == t))
        neg.append(np.count_nonzero(row < -t) if quantizer.mode != "binary" else 0)
        tie_neg.append(np.count_nonzero(row == -t) if quantizer.mode != "binary" else 0)
    pos, neg, tie_pos, tie_neg = (torch.tensor(x, dtype=torch.int64) for x in (pos, neg, tie_pos, tie_neg))
    event = pos + neg
    return {
        "pos": pos,
        "neg": neg,
        "event": event,
        "tie_pos": tie_pos,
        "tie_neg": tie_neg,
        "rate": event.to(torch.float64) / values.shape[1],
        "theta": theta,
        "window": quantizer.window.detach().cpu().clone(),
        "denominator": values.shape[1],
    }


class PolarClassifier(nn.Module):
    """Embedding quantizer -> one shared Transformer block -> deep quantizer -> two logits."""

    def __init__(
        self,
        vocab_size: int,
        embed: Mode = "binary",
        deep: Mode = "binary",
        *,
        steps: int = 4,
        width: int = 128,
        max_len: int = 64,
        heads: int = 4,
        ff_width: int = 256,
    ):
        super().__init__()
        if min(vocab_size, max_len, steps, width, heads, ff_width) <= 0 or width % heads:
            raise ValueError("dimensions must be positive and heads must divide width")
        _check_mode(embed)
        _check_mode(deep)
        self.steps, self.width, self.max_len = steps, width, max_len
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.position_embedding = nn.Embedding(max_len, width)
        nn.init.normal_(self.token_embedding.weight, std=1.0)
        nn.init.normal_(self.position_embedding.weight, std=0.1)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()
        self.embed = PolarEncoder(width, width, steps=steps, mode=embed)
        self.block = _TransformerBlock(width, heads, ff_width)
        self.deep_projection = nn.Linear(width, width)
        _init_projection(self.deep_projection)
        self.deep = _PolarQuantizer(steps, deep)
        self.head = nn.Linear(steps * width, 2)

    def _check_ids(self, ids: Tensor, mask: Tensor, *, device: torch.device) -> None:
        if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64) or ids.shape[1] > self.max_len:
            raise ValueError("ids must be integer [B,L] with L <= max_len")
        if ids.device != device:
            raise ValueError(f"ids must be on {device}")
        _check_mask(mask, ids.shape, ids.device)

    def _embed_u(self, ids: Tensor, mask: Tensor) -> Tensor:
        positions = self.position_embedding.weight[:ids.shape[1]]
        x = self.token_embedding(ids.masked_fill(~mask, 0)) + positions
        return self.embed._project(x.masked_fill(~mask[:, :, None], 0))

    def _deep_u(self, spikes: Tensor, mask: Tensor) -> Tensor:
        return self.deep_projection(self.block(spikes, mask))

    def _readout(self, codes: Tensor, mask: Tensor) -> Tensor:
        pooled = codes.sum(dim=2) / mask.sum(dim=1)[None, :, None]
        return self.head(pooled.transpose(0, 1).flatten(1))

    def forward(self, ids: Tensor, valid_mask: Tensor, *, details: bool = False):
        self._check_ids(ids, valid_mask, device=self.token_embedding.weight.device)
        emb, ef, embed_stats = self.embed.quantizer(self._embed_u(ids, valid_mask), valid_mask, diagnostics=details)
        deep, df, deep_stats = self.deep(self._deep_u(emb, valid_mask), valid_mask, diagnostics=details)
        logits = self._readout(deep, valid_mask)
        valid_tokens = valid_mask.sum()
        loss = _rate_loss(ef, valid_tokens) + _rate_loss(df, valid_tokens)
        return (logits, loss, {"embed": embed_stats, "deep": deep_stats}) if details else (logits, loss)

    def embed_spikes(self, ids: Tensor, mask: Tensor) -> Tensor:
        self._check_ids(ids, mask, device=self.token_embedding.weight.device)
        codes, _, _ = self.embed.quantizer(self._embed_u(ids, mask), mask)
        return codes

    def _check_spikes(self, spikes: Tensor, mask: Tensor) -> None:
        weight = self.token_embedding.weight
        if (spikes.ndim != 4 or spikes.shape[0] != self.steps or spikes.shape[-1] != self.width
                or spikes.shape[2] > self.max_len or spikes.device != weight.device or spikes.dtype != weight.dtype):
            raise ValueError("spikes must be [T,B,L,C] and match the classifier dimensions/dtype/device")
        _check_mask(mask, spikes.shape[1:3], spikes.device)
        if not torch.isfinite(spikes).all().item():
            raise ValueError("replay spikes must be finite")

    def deep_spikes(self, spikes: Tensor, mask: Tensor) -> Tensor:
        """Apply the block and deep quantizer to supplied embedding codes."""
        self._check_spikes(spikes, mask)
        u = self._deep_u(spikes.masked_fill(~mask[None, :, :, None], 0), mask)
        codes, _, _ = self.deep(u, mask)
        return codes

    def from_deep(self, spikes: Tensor, mask: Tensor) -> Tensor:
        """Run only the readout from supplied deep codes."""
        self._check_spikes(spikes, mask)
        return self._readout(spikes.masked_fill(~mask[None, :, :, None], 0), mask)

    def from_embed(self, spikes: Tensor, mask: Tensor) -> Tensor:
        """Run the full downstream path from supplied embedding codes."""
        return self._readout(self.deep_spikes(spikes, mask), mask)

    @torch.no_grad()
    def calibrate(self, ids_cpu: Tensor, mask_cpu: Tensor, batch_size: int = 64) -> dict[str, CalibrationStats]:
        """Calibrate on fixed CPU training samples, running activations on the model device.

        A site's valid U is kept once in contiguous CPU float32 memory. Deep RMS
        uses the binary reference embedding of the same initial weights, not the
        arm's own embedding distribution; the deep threshold uses the arm's U.
        """
        self._check_ids(ids_cpu, mask_cpu, device=torch.device("cpu"))
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        weight = self.token_embedding.weight
        if weight.dtype != torch.float32:
            raise ValueError("PE0 calibration requires an FP32 model")
        denominator = int(mask_cpu.sum()) * self.width

        def batches():
            for i in range(0, len(ids_cpu), batch_size):
                yield ids_cpu[i:i + batch_size].to(weight.device), mask_cpu[i:i + batch_size].to(weight.device)

        def valid_values(u: Tensor, mask: Tensor) -> np.ndarray:
            if not torch.isfinite(u).all().item():
                raise ValueError("non-finite preactivations during calibration")
            return u[:, mask].reshape(self.steps, -1).cpu().numpy()

        values = np.empty((self.steps, denominator), dtype=np.float32)
        squares = np.zeros(self.steps, dtype=np.float64)
        offset = 0
        for ids, mask in batches():
            chunk = valid_values(self._embed_u(ids, mask), mask)
            end = offset + chunk.shape[1]
            values[:, offset:end] = chunk
            squares += _rms_sum(chunk)
            offset = end
        embed_window = _window(squares, denominator)
        binary_theta = _quantiles(values, "binary")
        embed_theta = binary_theta if self.embed.mode == "binary" else _quantiles(values, self.embed.mode)
        self.embed.quantizer.set_calibration(embed_theta, embed_window)
        embed_report = _calibration_stats(values, self.embed.quantizer)
        # Reuse the same exact-quantile buffer for the deep location.
        binary_rho = _inverse_softplus(binary_theta - MIN_THETA).to(device=weight.device, dtype=weight.dtype)
        binary_theta = F.softplus(binary_rho) + MIN_THETA

        squares.fill(0)
        offset = 0
        for ids, mask in batches():
            u = self._embed_u(ids, mask)
            codes, _, _ = self.embed.quantizer(u, mask)
            chunk = valid_values(self._deep_u(codes, mask), mask)
            end = offset + chunk.shape[1]
            values[:, offset:end] = chunk
            if self.embed.mode == "binary":
                reference = chunk
            else:
                binary_codes = ((u > _slot(binary_theta)) & mask[None, :, :, None]).to(u.dtype)
                reference = valid_values(self._deep_u(binary_codes, mask), mask)
            squares += _rms_sum(reference)
            offset = end
        self.deep.set_calibration(_quantiles(values, self.deep.mode), _window(squares, denominator))
        return {"embed": embed_report, "deep": _calibration_stats(values, self.deep)}

    def optimizer_groups(self) -> list[dict]:
        """AdamW groups for PE0; the zero padding row remains zero under decay."""
        decay = {id(m.weight) for m in self.modules() if isinstance(m, (nn.Linear, nn.Embedding))}
        weight, other = [], []
        for param in self.parameters():
            (weight if id(param) in decay else other).append(param)
        return [{"params": weight, "weight_decay": 0.01}, {"params": other, "weight_decay": 0.0}]
