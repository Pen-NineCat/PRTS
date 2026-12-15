"""Site-specific training targets on the frozen v1 recurrence and codebooks."""

from collections.abc import Mapping
from numbers import Real

from ..v1 import model as v1
from ..v1.quantizer import PolarSpikeQuantizer


_SITES = {
    "embed_quant": "E", "in_quant": "in", "r_quant": "r", "k_quant": "k",
    "kap_quant": "kap", "v_quant": "v", "o_quant": "o", "ffn_in_quant": "f1",
    "ffn_mid_quant": "f2", "deep_quant": "D",
}


def _targets(values: Mapping[str, float] | None) -> dict[str, float]:
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise TypeError("site_rate_targets must be a mapping")
    result = {}
    for site, rate in values.items():
        if site not in _SITES.values():
            raise ValueError(f"unknown quantization site: {site!r}")
        if isinstance(rate, bool) or not isinstance(rate, Real) or not 0 < rate < 1:
            raise ValueError(f"expected a firing rate strictly between 0 and 1 at {site}, got {rate!r}")
        result[site] = float(rate)
    return result


def rwkv7_config(preset: str, *, site_rate_targets: Mapping[str, float] | None = None) -> dict:
    """Return independent constructor arguments with partial training-target overrides."""
    cfg = dict(embed_mode="stateless", use_delta=True, r_mode="binary", k_mode="binary",
               surrogate="mode_matched", default_steps=4)
    if preset == "T4":
        cfg.update(mode="signed", f2_mode="binary_sq")
        targets = {}
    elif preset == "K4_budget":
        cfg.update(mode="spot", f2_mode="pot", f2_steps=5)
        targets = {"E": 0.528, "in": 0.400, "v": 0.500, "o": 0.412,
                   "f1": 0.400, "f2": 0.359, "D": 0.495}
    else:
        raise ValueError(f"unknown PolarRWKV-7 preset: {preset!r}")
    targets.update(_targets(site_rate_targets))
    return {**cfg, "site_rate_targets": targets}


class _SiteQuantizer(PolarSpikeQuantizer):
    """Keep the mode's calibration target independent of its training objective."""

    def __init__(self, source: PolarSpikeQuantizer, target: float, steps: int):
        super().__init__(source.mode, steps=steps, param_shape=source.param_shape,
                         use_center_bias=source.use_center_bias, surrogate=source.surrogate,
                         surr_alpha=source.surr_alpha, norm=source.norm)
        self.load_state_dict(source.state_dict())
        self.calibration_target = self.rate_target
        self.rate_target = target

    def fit_values(self, raw_batches, *, target_rate: float | None = None) -> float:
        rate = self.calibration_target if target_rate is None else target_rate
        return super().fit_values(raw_batches, target_rate=rate)


def _configure(model, targets: dict[str, float], *, f2_steps: int | None = None) -> None:
    # v1 classifiers expose a single step count. Rebuild f2's nonpersistent
    # power levels here as well, so the five-level preset works on both heads.
    missing = set(targets)
    for name, q in list(model.named_modules()):
        if not isinstance(q, PolarSpikeQuantizer) or q.mode == "continuous":
            continue
        site = _SITES[name.split(".")[-1]]
        steps = f2_steps if site == "f2" and f2_steps is not None else q.steps
        if site in targets or steps != q.steps:
            model.set_submodule(name, _SiteQuantizer(q, targets.get(site, q.rate_target), steps))
            missing.discard(site)
    if missing:
        raise ValueError(f"no spiking quantizer for sites: {sorted(missing)}")
    model.site_rate_targets = targets


class PolarRWKV7LM(v1.PolarRWKV7LM):
    """v1 LM with optional per-site loss targets shared across layers."""

    def __init__(self, *, site_rate_targets: Mapping[str, float] | None = None, **kwargs):
        super().__init__(**kwargs)
        _configure(self, _targets(site_rate_targets))


class PolarRWKV7Classifier(v1.PolarRWKV7Classifier):
    """v1 classifier with the same presets as the language model."""

    def __init__(self, *, site_rate_targets: Mapping[str, float] | None = None,
                 f2_steps: int | None = None, **kwargs):
        super().__init__(**kwargs)
        _configure(self, _targets(site_rate_targets), f2_steps=f2_steps)
