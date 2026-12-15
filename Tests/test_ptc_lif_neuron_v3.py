"""Unit tests for PolarLIF v3 surrogate gradients, reset decoupling, and v2 bit-exact compatibility."""

import math
import unittest

import torch

from PolarLIF.v2.neuron import PolarLIFV2
from PolarLIF.v3.neuron import (
    PolarLIFV3,
    V3_RESETS,
    V3_SURROGATES,
    signed_event,
    signed_spike,
    surrogate_event_grad,
    surrogate_spike_grad,
)


def _smooth_spike_primitive(u: torch.Tensor, surrogate: str, alpha: float) -> torch.Tensor:
    """Exact analytic antiderivative of surrogate_spike_grad for finite-diff verification."""
    zp = u - 1.0
    zn = u + 1.0
    if surrogate == "atan":
        return (torch.atan(alpha * zp) + torch.atan(alpha * zn)) / math.pi
    if surrogate == "fast_sigmoid":
        return 0.5 * (alpha * zp / (1.0 + alpha * zp.abs()) + alpha * zn / (1.0 + alpha * zn.abs()))
    raise ValueError(surrogate)


def _smooth_event_primitive(u: torch.Tensor, surrogate: str, alpha: float) -> torch.Tensor:
    """Exact analytic antiderivative of surrogate_event_grad for finite-diff verification."""
    zp = u - 1.0
    zn = u + 1.0
    if surrogate == "atan":
        return 1.0 + (torch.atan(alpha * zp) - torch.atan(alpha * zn)) / math.pi
    if surrogate == "fast_sigmoid":
        return 1.0 + 0.5 * (alpha * zp / (1.0 + alpha * zp.abs()) - alpha * zn / (1.0 + alpha * zn.abs()))
    raise ValueError(surrogate)


class PolarLIFV3Test(unittest.TestCase):
    def test_surrogate_integral_areas_and_support(self) -> None:
        # Wide grid in float64 to integrate both positive and negative peaks numerically.
        u = torch.linspace(-200.0, 200.0, 400001, dtype=torch.float64)
        du = float(u[1] - u[0])

        # Total integral of g_pos + g_neg across both thresholds: 2.0 for unit-area kernels, 1.0 for tri_raw.
        expected_total = {"tri_raw": 1.0, "tri_unit": 2.0, "atan": 2.0, "fast_sigmoid": 2.0}
        for surr, exp_area in expected_total.items():
            g = surrogate_spike_grad(u, surrogate=surr, alpha=2.0)
            area = float(torch.trapezoid(g, dx=du).item())
            self.assertAlmostEqual(area, exp_area, places=2, msg=f"integral mismatch for {surr}: {area}")

        # Full-support check at polarity watershed U = 0 and overshoot |U| = 2.0.
        probe = torch.tensor([-2.0, -0.25, 0.0, 0.25, 2.0], dtype=torch.float64)
        for surr in ("atan", "fast_sigmoid"):
            g_spk = surrogate_spike_grad(probe, surrogate=surr, alpha=2.0)
            self.assertTrue((g_spk > 0.0).all(), f"{surr} must be strictly positive everywhere")
            g_ev = surrogate_event_grad(probe, surrogate=surr, alpha=2.0)
            self.assertAlmostEqual(float(g_ev[2].item()), 0.0, places=12)
            self.assertTrue((g_ev[3:] > 0.0).all())
            self.assertTrue((g_ev[:2] < 0.0).all())

        # Baseline tri_raw has zero dead zone at U=0 and |U|=2.0.
        g_tri = surrogate_spike_grad(probe, surrogate="tri_raw", alpha=2.0)
        self.assertTrue(torch.equal(g_tri, torch.zeros_like(probe)))

    def test_smooth_surrogate_matches_finite_difference_of_primitive(self) -> None:
        u0 = torch.tensor([-2.3, -1.2, -0.7, -0.1, 0.0, 0.35, 0.85, 1.15, 2.7], dtype=torch.float64)
        eps = 1e-6
        for surr in ("atan", "fast_sigmoid"):
            for alpha in (1.5, 2.0, 4.0):
                u_spk = u0.clone().requires_grad_(True)
                s = signed_spike(u_spk, surrogate=surr, alpha=alpha)
                # Forward output is strictly exact ternary {-1, 0, +1}.
                exp_s = (u0 >= 1.0).double() - (u0 <= -1.0).double()
                self.assertTrue(torch.equal(s.detach(), exp_s))
                s.sum().backward()
                fd_spk = (
                    _smooth_spike_primitive(u0 + eps, surr, alpha)
                    - _smooth_spike_primitive(u0 - eps, surr, alpha)
                ) / (2.0 * eps)
                self.assertTrue(
                    torch.allclose(u_spk.grad, fd_spk, atol=1e-6, rtol=1e-5),
                    f"spike grad mismatch for {surr} alpha={alpha}",
                )

                u_ev = u0.clone().requires_grad_(True)
                e = signed_event(u_ev, surrogate=surr, alpha=alpha)
                exp_e = ((u0 >= 1.0) | (u0 <= -1.0)).double()
                self.assertTrue(torch.equal(e.detach(), exp_e))
                e.sum().backward()
                fd_ev = (
                    _smooth_event_primitive(u0 + eps, surr, alpha)
                    - _smooth_event_primitive(u0 - eps, surr, alpha)
                ) / (2.0 * eps)
                self.assertTrue(
                    torch.allclose(u_ev.grad, fd_ev, atol=1e-6, rtol=1e-5),
                    f"event grad mismatch for {surr} alpha={alpha}",
                )

    def test_bit_exact_compatibility_with_v2(self) -> None:
        torch.manual_seed(42)
        currents = torch.randn(16, 4, 8) * 1.1
        knee = torch.linspace(0.2, 1.2, 8)
        for variant in ("shared", "polarity", "magnitude_pwl", "event", "polarity_latch", "magnitude_pwl_latch"):
            v2 = PolarLIFV2(8, variant, reset="soft", knee_m=knee)
            v3 = PolarLIFV3(8, variant, reset="soft", surrogate="tri_raw", knee_m=knee)
            with torch.no_grad():
                v2.a.uniform_(-1.0, 1.5)
                v3.a.copy_(v2.a)
                if v2.d is not None:
                    v2.d.uniform_(-0.7, 0.7)
                    assert v3.d is not None
                    v3.d.copy_(v2.d)
                if v2.f is not None:
                    v2.f.uniform_(-0.5, 0.5)
                    assert v3.f is not None
                    v3.f.copy_(v2.f)

            c2 = currents.clone().requires_grad_(True)
            c3 = currents.clone().requires_grad_(True)
            o2 = v2(c2)
            o3 = v3(c3)
            self.assertTrue(torch.equal(o2.pre_reset, o3.pre_reset), f"{variant} pre_reset mismatch")
            self.assertTrue(torch.equal(o2.post_reset, o3.post_reset), f"{variant} post_reset mismatch")
            self.assertTrue(torch.equal(o2.spikes, o3.spikes), f"{variant} spikes mismatch")

            w = torch.randn_like(o2.spikes)
            (o2.spikes * w).sum().backward()
            (o3.spikes * w).sum().backward()
            self.assertTrue(torch.equal(c2.grad, c3.grad), f"{variant} input grad mismatch")
            self.assertTrue(torch.equal(v2.a.grad, v3.a.grad), f"{variant} a grad mismatch")
            if v2.d is not None:
                assert v3.d is not None
                self.assertTrue(torch.equal(v2.d.grad, v3.d.grad), f"{variant} d grad mismatch")
            if v2.f is not None:
                assert v3.f is not None
                self.assertTrue(torch.equal(v2.f.grad, v3.f.grad), f"{variant} f grad mismatch")

    def test_d_zero_reduces_exactly_to_shared_across_all_surrogates_and_resets(self) -> None:
        torch.manual_seed(7)
        currents = torch.randn(12, 3, 6) * 0.9
        knee = torch.linspace(0.3, 1.0, 6)
        w = torch.randn(12, 3, 6)
        for surr in V3_SURROGATES:
            for reset in V3_RESETS:
                base = PolarLIFV3(6, "shared", reset=reset, surrogate=surr)
                with torch.no_grad():
                    base.a.uniform_(-0.5, 1.5)
                for variant in ("polarity", "magnitude_pwl"):
                    mod = PolarLIFV3(6, variant, reset=reset, surrogate=surr, knee_m=knee)
                    with torch.no_grad():
                        mod.a.copy_(base.a)
                        assert mod.d is not None
                        mod.d.zero_()
                    c_ref = currents.clone().requires_grad_(True)
                    c_mod = currents.clone().requires_grad_(True)
                    base.zero_grad(set_to_none=True)
                    o_ref = base(c_ref)
                    o_mod = mod(c_mod)
                    self.assertTrue(torch.allclose(o_ref.pre_reset, o_mod.pre_reset, atol=1e-6))
                    self.assertTrue(torch.allclose(o_ref.post_reset, o_mod.post_reset, atol=1e-6))
                    self.assertTrue(torch.equal(o_ref.spikes, o_mod.spikes))
                    (o_ref.spikes * w).sum().backward()
                    (o_mod.spikes * w).sum().backward()
                    self.assertTrue(torch.allclose(c_ref.grad, c_mod.grad, atol=1e-6))
                    self.assertTrue(torch.allclose(base.a.grad, mod.a.grad, atol=1e-6))

    def test_magnitude_pwl_strictly_odd_symmetric_reset_free(self) -> None:
        torch.manual_seed(11)
        currents = torch.randn(20, 3, 5) * 1.2
        mod = PolarLIFV3(5, "magnitude_pwl", reset="none", surrogate="atan", knee_m=0.6)
        with torch.no_grad():
            mod.a.uniform_(0.0, 1.5)
            assert mod.d is not None
            mod.d.uniform_(-1.2, -0.2)  # soft-clamping regime: beta_hi < beta_lo
        o_pos = mod(currents)
        o_neg = mod(-currents)
        self.assertTrue(torch.allclose(o_pos.pre_reset, -o_neg.pre_reset, atol=1e-6))
        self.assertTrue(torch.equal(o_pos.pre_reset, o_pos.post_reset))
        self.assertTrue(torch.equal(o_pos.spikes, -o_neg.spikes))

    def test_reset_free_long_horizon_boundedness_and_exact_state_bptt(self) -> None:
        torch.manual_seed(19)
        # 1. Long-horizon boundedness (T=256) under strong sustained + random inputs.
        for variant in ("shared", "polarity", "magnitude_pwl"):
            mod = PolarLIFV3(16, variant, reset="none", surrogate="atan", init_beta=0.8, knee_m=0.5)
            with torch.no_grad():
                mod.a.fill_(math.log(0.8 / 0.2))
                if mod.d is not None:
                    mod.d.fill_(-0.8)  # soft-clamping beta_hi < beta_lo for mag_pwl
            x_const = torch.ones(256, 2, 16)
            out_c = mod(x_const)
            self.assertTrue(out_c.pre_reset.isfinite().all())
            self.assertTrue(torch.equal(out_c.pre_reset, out_c.post_reset))
            b1, b2 = mod.branch_retentions()
            b_max = float(torch.maximum(b1, b2).max().item())
            theoretical_bound = 1.0 / (1.0 - b_max) + 1e-4
            self.assertLessEqual(float(out_c.pre_reset.abs().max().item()), theoretical_bound)

            x_rand = torch.randn(256, 4, 16)
            out_r = mod(x_rand)
            self.assertTrue(out_r.pre_reset.isfinite().all())
            out_r.spikes.pow(2).mean().backward()
            self.assertTrue(mod.a.grad is not None and mod.a.grad.isfinite().all())
            if mod.d is not None:
                self.assertTrue(mod.d.grad is not None and mod.d.grad.isfinite().all())

        # 2. Exact unbiased BPTT on continuous state H_t (no detached reset discontinuities).
        for variant in ("polarity", "magnitude_pwl"):
            mod = PolarLIFV3(4, variant, reset="none", surrogate="atan", knee_m=0.45).double()
            with torch.no_grad():
                mod.a.copy_(torch.tensor([0.3, 0.9, -0.2, 1.1], dtype=torch.float64))
                assert mod.d is not None
                mod.d.copy_(torch.tensor([-0.4, 0.5, -0.7, 0.3], dtype=torch.float64))
            inp = (torch.randn(10, 2, 4, dtype=torch.float64) * 0.8 + 0.15).requires_grad_(True)
            out = mod(inp)
            loss = (out.post_reset.square()).sum()
            loss.backward()
            grad_a = mod.a.grad.clone()
            grad_d = mod.d.grad.clone()
            eps = 1e-6
            for ch in range(4):
                for param, analytic in ((mod.a, grad_a), (mod.d, grad_d)):
                    with torch.no_grad():
                        orig = float(param[ch].item())
                        param[ch] = orig + eps
                        lp = float(mod(inp.detach()).post_reset.square().sum().item())
                        param[ch] = orig - eps
                        lm = float(mod(inp.detach()).post_reset.square().sum().item())
                        param[ch] = orig
                    fd = (lp - lm) / (2.0 * eps)
                    self.assertAlmostEqual(float(analytic[ch].item()), fd, places=5)


if __name__ == "__main__":
    unittest.main()
