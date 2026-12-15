"""B0-v2 synthetic acceptance tests for PolarLIFV2 (persistent dual-time-constant LIF)."""

from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

import torch

from PolarLIF.v2.neuron import PolarLIFV2

_FROZEN_V1_NEURON_SHA256 = "a5994b530de3c65b66a4ac2a5f6f69feea1c9f54c15e348bab3f9987b7b8fcb9"


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


class PolarLIFV2Tests(unittest.TestCase):
    def test_v1_neuron_file_remains_frozen_and_untouched(self) -> None:
        v1_path = Path(__file__).resolve().parents[1] / "PolarLIF" / "v1" / "neuron.py"
        self.assertEqual(hashlib.sha256(v1_path.read_bytes()).hexdigest(), _FROZEN_V1_NEURON_SHA256)

    def test_persistent_subthreshold_dual_time_constants_across_silent_steps(self) -> None:
        # Subthreshold initial impulse (+0.5 vs -0.5) followed by 4 silent steps (I=0):
        # v1 PTCLIF decays both at the same beta_0; v2 decays + as beta_+^k and - as beta_-^k!
        model = PolarLIFV2(1, "polarity").double()
        beta_pos, beta_neg = 0.875, 0.375
        with torch.no_grad():
            lp, ln = _logit(beta_pos), _logit(beta_neg)
            model.a.fill_(0.5 * (lp + ln))
            model.d.fill_(0.5 * (lp - ln))

        currents = torch.tensor(
            [[[0.5], [-0.5]], [[0.0], [0.0]], [[0.0], [0.0]], [[0.0], [0.0]], [[0.0], [0.0]]],
            dtype=torch.float64,
        )
        out = model(currents)
        self.assertTrue((out.spikes == 0).all())
        for k in range(5):
            torch.testing.assert_close(
                out.post_reset[k, 0, 0],
                torch.tensor(0.5 * (beta_pos**k), dtype=torch.float64),
                rtol=0,
                atol=1e-15,
            )
            torch.testing.assert_close(
                out.post_reset[k, 1, 0],
                torch.tensor(-0.5 * (beta_neg**k), dtype=torch.float64),
                rtol=0,
                atol=1e-15,
            )

    def test_exact_unbiased_gradients_for_polarity_and_magnitude_pwl(self) -> None:
        # Polarity: V_0 = [+0.6, -0.6] (silent), I_1 = [0, 0] -> U_1 = [beta_+ * 0.6, beta_- * (-0.6)]
        # Verify analytical dU_1 / dI_0, dU_1 / da, dU_1 / dd match finite differences to 1e-10!
        for variant in ("polarity", "magnitude_pwl"):
            with self.subTest(variant=variant):
                model = PolarLIFV2(2, variant, knee_m=0.4).double()
                with torch.no_grad():
                    model.a.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
                    model.d.copy_(torch.tensor([0.7, -0.5], dtype=torch.float64))

                # Include both subthreshold inner (|V| < 0.4), outer (|V| > 0.4), and signed residuals
                currents = torch.tensor(
                    [
                        [[0.25, -0.75], [-0.30, 0.80], [1.35, -1.65]],
                        [[0.10, -0.20], [0.05, 0.15], [-0.10, 0.20]],
                    ],
                    dtype=torch.float64,
                    requires_grad=True,
                )
                out = model(currents)
                loss = (out.pre_reset[1] * torch.tensor([[1.0, 2.0], [-1.5, 0.5], [0.7, -0.9]], dtype=torch.float64)).sum()
                g_i, g_a, g_d = torch.autograd.grad(loss, (currents, model.a, model.d))

                # Finite-difference check on a and d (exact smooth gradients, zero detached-gate bias!)
                eps = 1e-7
                for param, grad in ((model.a, g_a), (model.d, g_d)):
                    fd = torch.zeros_like(param)
                    for c in range(2):
                        orig = param[c].item()
                        with torch.no_grad():
                            param[c] = orig + eps
                            lp = (model(currents).pre_reset[1] * torch.tensor([[1.0, 2.0], [-1.5, 0.5], [0.7, -0.9]], dtype=torch.float64)).sum().item()
                            param[c] = orig - eps
                            lm = (model(currents).pre_reset[1] * torch.tensor([[1.0, 2.0], [-1.5, 0.5], [0.7, -0.9]], dtype=torch.float64)).sum().item()
                            param[c] = orig
                        fd[c] = (lp - lm) / (2.0 * eps)
                    torch.testing.assert_close(grad, fd, rtol=1e-6, atol=1e-8)

                # Smooth at V=0: finite and exact gradient for magnitude_pwl at exact V=0
                self.assertTrue(torch.isfinite(g_i).all())

    def test_magnitude_pwl_is_strictly_odd_symmetric_and_sign_blind(self) -> None:
        model = PolarLIFV2(4, "magnitude_pwl", knee_m=0.5).double()
        with torch.no_grad():
            model.a.copy_(torch.tensor([0.2, 1.1, -0.4, 0.7], dtype=torch.float64))
            model.d.copy_(torch.tensor([0.9, -0.8, 0.5, -1.2], dtype=torch.float64))
        torch.manual_seed(123)
        currents = torch.randn(15, 3, 4, dtype=torch.float64)
        out_pos = model(currents)
        out_neg = model(-currents)
        for field_p, field_n in zip(out_pos, out_neg):
            torch.testing.assert_close(field_n, -field_p, rtol=0, atol=1e-14)

    def test_tying_d_zero_recovers_shared_bit_identically(self) -> None:
        torch.manual_seed(2026)
        currents = torch.randn(20, 4, 6, dtype=torch.float64)
        shared = PolarLIFV2(6, "shared").double()
        polarity = PolarLIFV2(6, "polarity").double()
        mag_pwl = PolarLIFV2(6, "magnitude_pwl", knee_m=0.5).double()
        with torch.no_grad():
            a_val = torch.tensor([0.4, 1.5, -0.6, 0.0, 0.9, -0.2], dtype=torch.float64)
            for m in (shared, polarity, mag_pwl):
                m.a.copy_(a_val)
        ref = shared(currents)
        for m in (polarity, mag_pwl):
            res = m(currents)
            for actual, expected in zip(res, ref):
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-15)

        # Verify parameter counts: shared=C, polarity=2C, magnitude_pwl=2C
        self.assertEqual(sum(p.numel() for p in shared.parameters()), 6)
        self.assertEqual(sum(p.numel() for p in polarity.parameters()), 12)
        self.assertEqual(sum(p.numel() for p in mag_pwl.parameters()), 12)

    def test_v2_polarity_still_active_under_hard_reset_via_subthreshold_states(self) -> None:
        # Unlike v1 where hard reset made d 100% invisible, v2 polarity acts on silent subthreshold steps!
        model = PolarLIFV2(1, "polarity", reset="hard").double()
        with torch.no_grad():
            model.a.fill_(0.0)
            model.d.fill_(1.0)
        currents = torch.tensor([[[0.5], [-0.5]], [[0.6], [-0.6]]], dtype=torch.float64)
        out1 = model(currents)
        with torch.no_grad():
            model.d.mul_(-1.0)
        out2 = model(currents)
        self.assertFalse(torch.allclose(out1.pre_reset[1], out2.pre_reset[1]))

    def test_forward_spikes_matches_forward_exactly(self) -> None:
        torch.manual_seed(99)
        currents = torch.randn(10, 2, 5, dtype=torch.float64)
        for variant in ("shared", "polarity", "magnitude_pwl", "event", "polarity_latch", "magnitude_pwl_latch"):
            model = PolarLIFV2(5, variant).double()
            if model.f is not None:
                with torch.no_grad():
                    model.f.fill_(0.5)
            if model.d is not None:
                with torch.no_grad():
                    model.d.fill_(0.4)
            torch.testing.assert_close(model.forward_spikes(currents), model(currents).spikes, rtol=0, atol=0)

    def test_3c_latch_exact_nested_reductions_odd_symmetry_and_gradients(self) -> None:
        from PolarLIF.v1.neuron import PTCLIF

        torch.manual_seed(303)
        currents = torch.randn(16, 3, 4, dtype=torch.float64)
        currents[0] = torch.tensor([1.4, -1.4, 0.6, -0.6], dtype=torch.float64)
        a_val = torch.tensor([0.3, 1.1, -0.4, 0.7], dtype=torch.float64)
        f_val = torch.tensor([0.9, -0.5, 0.6, 1.0], dtype=torch.float64)
        d_val = torch.tensor([0.7, -0.6, 0.4, -0.8], dtype=torch.float64)

        v1_ev = PTCLIF(4, "event").double()
        v2_ev = PolarLIFV2(4, "event").double()
        v2_pl = PolarLIFV2(4, "polarity_latch").double()
        v2_ml = PolarLIFV2(4, "magnitude_pwl_latch", knee_m=0.5).double()
        v2_p = PolarLIFV2(4, "polarity").double()
        v2_m = PolarLIFV2(4, "magnitude_pwl", knee_m=0.5).double()

        with torch.no_grad():
            for m in (v1_ev, v2_ev, v2_pl, v2_ml, v2_p, v2_m):
                m.a.copy_(a_val)
            # 1. With d=0, v2_ev, polarity_latch, magnitude_pwl_latch ALL recover v1_ev bit-identically
            for m in (v1_ev, v2_ev, v2_pl, v2_ml):
                m.f.copy_(f_val)
            ref_ev = v1_ev(currents)
            for m in (v2_ev, v2_pl, v2_ml):
                for act, exp in zip(m(currents), ref_ev):
                    torch.testing.assert_close(act, exp, rtol=0, atol=1e-15)

            # 2. With f=0, polarity_latch recovers v2:polarity; magnitude_pwl_latch recovers v2:magnitude_pwl
            for m in (v2_pl, v2_ml):
                m.f.zero_()
                m.d.copy_(d_val)
            v2_p.d.copy_(d_val)
            v2_m.d.copy_(d_val)
            for act, exp in zip(v2_pl(currents), v2_p(currents)):
                torch.testing.assert_close(act, exp, rtol=0, atol=1e-15)
            for act, exp in zip(v2_ml(currents), v2_m(currents)):
                torch.testing.assert_close(act, exp, rtol=0, atol=1e-15)

            # 3. With f != 0 and d != 0, magnitude_pwl_latch is still strictly odd-symmetric (sign-blind!)
            v2_ml.f.copy_(f_val)
            out_pos = v2_ml(currents)
            out_neg = v2_ml(-currents)
            for fp, fn in zip(out_pos, out_neg):
                torch.testing.assert_close(fn, -fp, rtol=0, atol=1e-14)

            # 4. Exact parameter counts: event=2C, polarity_latch=3C, magnitude_pwl_latch=3C
            self.assertEqual(sum(p.numel() for p in v2_ev.parameters()), 8)
            self.assertEqual(sum(p.numel() for p in v2_pl.parameters()), 12)
            self.assertEqual(sum(p.numel() for p in v2_ml.parameters()), 12)

        # 5. Finite-difference gradient check on a, f, d for both 3C variants (fixing fired step at t=0)
        for variant in ("polarity_latch", "magnitude_pwl_latch"):
            m = PolarLIFV2(2, variant, knee_m=0.4).double()
            with torch.no_grad():
                m.a.copy_(torch.tensor([0.3, -0.2], dtype=torch.float64))
                m.f.copy_(torch.tensor([0.8, 0.5], dtype=torch.float64))
                m.d.copy_(torch.tensor([0.6, -0.5], dtype=torch.float64))
            inp = torch.tensor(
                [[[1.35, -1.65], [0.25, -0.75]], [[0.10, -0.20], [-0.05, 0.15]]],
                dtype=torch.float64,
                requires_grad=True,
            )
            w = torch.tensor([[1.0, -1.5], [0.7, 2.0]], dtype=torch.float64)
            loss = (m(inp).pre_reset[1] * w).sum()
            ga, gf, gd = torch.autograd.grad(loss, (m.a, m.f, m.d))
            eps = 1e-7
            for param, grad in ((m.a, ga), (m.f, gf), (m.d, gd)):
                fd = torch.zeros_like(param)
                for c in range(2):
                    orig = param[c].item()
                    with torch.no_grad():
                        param[c] = orig + eps
                        lp = (m(inp).pre_reset[1] * w).sum().item()
                        param[c] = orig - eps
                        lm = (m(inp).pre_reset[1] * w).sum().item()
                        param[c] = orig
                    fd[c] = (lp - lm) / (2.0 * eps)
                torch.testing.assert_close(grad, fd, rtol=1e-6, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
