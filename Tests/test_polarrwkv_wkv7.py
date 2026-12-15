"""Mathematical & numerical unit tests for PolarRWKV WKV-7 Generalized Delta-Rule operator."""

from __future__ import annotations

import unittest

import torch

from PolarRWKV.v1.wkv7 import unit_norm_vec, wkv7_recurrence


class TestWKV7Math(unittest.TestCase):
    def test_exact_delta_overwrite_and_orthogonal_preservation_with_ternary_spikes(self) -> None:
        # Construct two strictly orthogonal ternary spike keys in R^4:
        # k1 = [+1, +1,  0,  0], k2 = [ 0,  0, +1, -1]
        k1 = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
        k2 = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
        v1 = torch.tensor([1.0, -1.0, 0.0, 1.0], dtype=torch.float64)
        v2 = torch.tensor([-1.0, 0.0, 1.0, -1.0], dtype=torch.float64)
        v3 = torch.tensor([0.0, 1.0, -1.0, 0.0], dtype=torch.float64)

        # Sequence of 5 steps:
        # t=0: write (k1, v1)
        # t=1: write (k2, v3)
        # t=2: overwrite (k1, v2)
        # t=3: query k1 (zero write via a=0) -> should recall exact v2 (NOT v1+v2!)
        # t=4: query k2 (zero write via a=0) -> should recall exact v3 untouched
        k = torch.stack([k1, k2, k1, k1, k2])[None, :, None, :]  # [1, 5, 1, 4]
        r = torch.stack([k1, k2, k1, k1, k2])[None, :, None, :]
        v = torch.stack([v1, v3, v2, torch.zeros_like(v1), torch.zeros_like(v1)])[None, :, None, :]
        w = torch.ones((1, 5, 1, 4), dtype=torch.float64)
        a = torch.tensor([[[1.0], [1.0], [1.0], [0.0], [0.0]]], dtype=torch.float64)
        bonus = torch.zeros((1, 4), dtype=torch.float64)
        vm = torch.ones((1, 5), dtype=torch.bool)

        y_delta, _ = wkv7_recurrence(r, k, v, k, w, a, bonus, vm, use_delta=True, is_spike=True, write_scale="iclr")
        # Exact overwrite at t=2 and t=3 recalls v2; orthogonal key k2 recalls exact v3
        torch.testing.assert_close(y_delta[0, 2, 0], v2, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y_delta[0, 3, 0], v2, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y_delta[0, 4, 0], v3, atol=1e-6, rtol=1e-6)

        # Additive baseline (use_delta=False) suffers collision v1 + v2 at t=2
        y_add, _ = wkv7_recurrence(r, k, v, k, w, a, bonus, vm, use_delta=False, is_spike=True)
        torch.testing.assert_close(y_add[0, 2, 0], v1 + v2, atol=1e-6, rtol=1e-6)

    def test_negative_eigenvalue_state_sign_flip(self) -> None:
        # With a_t = 1.8 in (1, 2), eigenvalue along kappa_hat is 1 - 1.8 = -0.8 (sign flip!)
        k1 = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
        v1 = torch.tensor([1.0, 0.0, -1.0, 1.0], dtype=torch.float64)
        k = torch.stack([k1, k1])[None, :, None, :]
        r = torch.stack([k1, k1])[None, :, None, :]
        v = torch.stack([v1, torch.zeros_like(v1)])[None, :, None, :]
        w = torch.ones((1, 2, 1, 4), dtype=torch.float64)
        a = torch.tensor([[[1.0], [1.8]]], dtype=torch.float64)
        bonus = torch.zeros((1, 4), dtype=torch.float64)
        vm = torch.ones((1, 2), dtype=torch.bool)

        y, stats = wkv7_recurrence(
            r, k, v, k, w, a, bonus, vm, use_delta=True, is_spike=True, return_state_stats=True
        )
        torch.testing.assert_close(y[0, 0, 0], v1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y[0, 1, 0], -0.8 * v1, atol=1e-6, rtol=1e-6)
        assert stats is not None
        self.assertAlmostEqual(stats["a_neg_eig_frac"], 0.5, places=6)

    def test_long_horizon_spectral_boundedness_and_zero_spike_safety(self) -> None:
        torch.manual_seed(123)
        B, L, H, dh = 2, 256, 4, 16
        # Sparse ternary spikes including deliberately injected all-zero silent steps
        r = torch.sign(torch.randn(B, L, H, dh)) * (torch.rand(B, L, H, dh) < 0.2).float()
        k = torch.sign(torch.randn(B, L, H, dh)) * (torch.rand(B, L, H, dh) < 0.2).float()
        v = torch.sign(torch.randn(B, L, H, dh)) * (torch.rand(B, L, H, dh) < 0.2).float()
        k[:, 10:15] = 0.0  # all-zero silent keys
        w = torch.full((B, L, H, dh), 0.95)
        a = torch.full((B, L, H), 1.95)  # extreme negative-eigenvalue regime
        bonus = torch.full((H, dh), 0.1)
        vm = torch.ones((B, L), dtype=torch.bool)

        r.requires_grad_(True)
        k.requires_grad_(True)
        v.requires_grad_(True)
        w.requires_grad_(True)
        a.requires_grad_(True)
        y, stats = wkv7_recurrence(
            r, k, v, k, w, a, bonus, vm, use_delta=True, is_spike=True, return_state_stats=True
        )
        assert stats is not None
        self.assertTrue(y.isfinite().all())
        self.assertLess(stats["state_abs_max"], 25.0)
        y.pow(2).mean().backward()
        for t in (r, k, v, w, a):
            assert t.grad is not None
            self.assertTrue(t.grad.isfinite().all(), "non-finite gradient detected")

    def test_unit_norm_vec_spike_vs_continuous_finite_diff(self) -> None:
        x = torch.tensor([1.0, 0.0, -1.0, 1.0], dtype=torch.float64, requires_grad=True)
        u = unit_norm_vec(x, is_spike=True)
        self.assertAlmostEqual(float(u.norm().item()), 1.0, places=10)
        z = torch.zeros(4, dtype=torch.float64, requires_grad=True)
        uz = unit_norm_vec(z, is_spike=True)
        self.assertTrue(torch.equal(uz.detach(), torch.zeros_like(z)))
        uz.sum().backward()
        assert z.grad is not None
        torch.testing.assert_close(z.grad, torch.ones_like(z), atol=1e-12, rtol=0)

    def test_chunkwise_wy_matches_step_by_step_forward_and_backward(self) -> None:
        torch.manual_seed(99)
        B, L, H, dh = 3, 37, 4, 16  # non-multiple of chunk_size=16 with partial padding tail
        r = torch.randn(B, L, H, dh)
        k = torch.randn(B, L, H, dh)
        v = torch.randn(B, L, H, dh)
        w = torch.sigmoid(torch.randn(B, L, H, dh))
        a = 2.0 * torch.sigmoid(torch.randn(B, L, H))
        bonus = torch.full((H, dh), 0.1)
        vm = torch.ones(B, L, dtype=torch.bool)
        vm[0, -5:] = False
        g_out = torch.randn(B, L, H, dh)

        for use_delta in (True, False):
            r1, k1, v1, w1, a1 = [t.clone().detach().requires_grad_(True) for t in (r, k, v, w, a)]
            r2, k2, v2, w2, a2 = [t.clone().detach().requires_grad_(True) for t in (r, k, v, w, a)]
            y_step, _ = wkv7_recurrence(r1, k1, v1, k1, w1, a1, bonus, vm, use_delta=use_delta, chunk_size=1)
            y_chunk, _ = wkv7_recurrence(r2, k2, v2, k2, w2, a2, bonus, vm, use_delta=use_delta, chunk_size=16)
            torch.testing.assert_close(y_chunk, y_step, atol=1e-5, rtol=1e-4)
            (y_step * g_out).sum().backward()
            (y_chunk * g_out).sum().backward()
            for t1, t2 in ((r1, r2), (k1, k2), (v1, v2), (w1, w2)):
                torch.testing.assert_close(t2.grad, t1.grad, atol=5e-5, rtol=1e-4)
            if use_delta:
                torch.testing.assert_close(a2.grad, a1.grad, atol=5e-5, rtol=1e-4)

    def test_chunkwise_wy_decoupled_matches_step_by_step_forward_and_backward(self) -> None:
        torch.manual_seed(1234)
        B, L, H, dh = 3, 37, 4, 16
        r = torch.randn(B, L, H, dh)
        k = torch.randn(B, L, H, dh)
        kap = torch.randn(B, L, H, dh)
        v = torch.randn(B, L, H, dh)
        w = torch.sigmoid(torch.randn(B, L, H, dh))
        a = 2.0 * torch.sigmoid(torch.randn(B, L, H))
        bonus = torch.full((H, dh), 0.1)
        vm = torch.ones(B, L, dtype=torch.bool)
        vm[0, -5:] = False
        g_out = torch.randn(B, L, H, dh)

        r1, k1, kap1, v1, w1, a1 = [t.clone().detach().requires_grad_(True) for t in (r, k, kap, v, w, a)]
        r2, k2, kap2, v2, w2, a2 = [t.clone().detach().requires_grad_(True) for t in (r, k, kap, v, w, a)]
        y_step, _ = wkv7_recurrence(r1, k1, v1, kap1, w1, a1, bonus, vm, use_delta=True, chunk_size=1)
        y_chunk, _ = wkv7_recurrence(r2, k2, v2, kap2, w2, a2, bonus, vm, use_delta=True, chunk_size=16)
        torch.testing.assert_close(y_chunk, y_step, atol=1e-5, rtol=1e-4)
        (y_step * g_out).sum().backward()
        (y_chunk * g_out).sum().backward()
        for t1, t2 in ((r1, r2), (k1, k2), (kap1, kap2), (v1, v2), (w1, w2), (a1, a2)):
            torch.testing.assert_close(t2.grad, t1.grad, atol=5e-5, rtol=1e-4)

    def test_single_step_fast_path_matches_step_by_step_forward_and_backward(self) -> None:
        torch.manual_seed(2026)
        B, L, H, dh = 4, 1, 3, 12
        for use_delta in (True, False):
            for decouple in (False, True):
                if (not use_delta) and decouple:
                    continue
                for has_init in (False, True):
                    for all_valid in (True, False):
                        r = torch.randn(B, L, H, dh)
                        k = torch.randn(B, L, H, dh)
                        kap = torch.randn(B, L, H, dh) if decouple else k
                        v = torch.randn(B, L, H, dh)
                        w = torch.sigmoid(torch.randn(B, L, H, dh))
                        a = 2.0 * torch.sigmoid(torch.randn(B, L, H))
                        bonus = torch.randn(H, dh)
                        init_s = torch.randn(B, H, dh, dh) if has_init else None
                        vm = torch.ones((B, L), dtype=torch.bool)
                        if not all_valid:
                            vm[1, 0] = False
                        gy = torch.randn(B, L, H, dh)
                        gs = torch.randn(B, H, dh, dh)

                        # Reference via step-by-step (force via return_state_stats=False, write_scale check or direct math)
                        r1, k1, v1, w1, a1, b1 = [t.clone().detach().requires_grad_(True) for t in (r, k, v, w, a, bonus)]
                        kap1 = kap.clone().detach().requires_grad_(True) if decouple else k1
                        s1 = init_s.clone().detach().requires_grad_(True) if init_s is not None else None

                        r2, k2, v2, w2, a2, b2 = [t.clone().detach().requires_grad_(True) for t in (r, k, v, w, a, bonus)]
                        kap2 = kap.clone().detach().requires_grad_(True) if decouple else k2
                        s2 = init_s.clone().detach().requires_grad_(True) if init_s is not None else None

                        y_fast, _, st_fast = wkv7_recurrence(
                            r1, k1, v1, kap1, w1, a1, b1, vm,
                            use_delta=use_delta, is_spike=False, chunk_size=16,
                            init_state=s1, return_final_state=True, all_valid=all_valid,
                        )
                        # Compare against return_state_stats=True which always executes the canonical step loop
                        y_ref, _, st_ref = wkv7_recurrence(
                            r2, k2, v2, kap2, w2, a2, b2, vm,
                            use_delta=use_delta, is_spike=False, chunk_size=1,
                            return_state_stats=True, init_state=s2, return_final_state=True,
                        )
                        torch.testing.assert_close(y_fast, y_ref, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(st_fast, st_ref, atol=1e-5, rtol=1e-5)

                        (y_fast * gy).sum().add((st_fast * gs).sum()).backward()
                        (y_ref * gy).sum().add((st_ref * gs).sum()).backward()
                        pairs = [(r1, r2), (k1, k2), (v1, v2), (b1, b2)]
                        if has_init:
                            pairs.extend([(w1, w2), (s1, s2)])
                        if use_delta:
                            pairs.append((a1, a2))
                        if decouple:
                            pairs.append((kap1, kap2))
                        for t1, t2 in pairs:
                            g1 = torch.zeros_like(t1) if t1.grad is None else t1.grad
                            g2 = torch.zeros_like(t2) if t2.grad is None else t2.grad
                            torch.testing.assert_close(g1, g2, atol=2e-5, rtol=1e-4)

    def test_batched_wy_non_divisible_lengths_with_padding_and_init_state(self) -> None:
        torch.manual_seed(777)
        B, H, dh = 3, 2, 12
        for L in (7, 16, 17, 37):
            vm = torch.ones((B, L), dtype=torch.bool)
            if L > 3:
                vm[0, -3:] = False
            if L > 18:
                vm[2, -19:] = False
            for use_delta, decouple in ((True, False), (False, False), (True, True)):
                r = torch.randn(B, L, H, dh)
                k = torch.randn(B, L, H, dh)
                kap = torch.randn(B, L, H, dh) if decouple else k
                v = torch.randn(B, L, H, dh)
                w = torch.sigmoid(torch.randn(B, L, H, dh) + 0.5)
                a = 2.0 * torch.sigmoid(torch.randn(B, L, H))
                bonus = torch.randn(H, dh)
                init_s = torch.randn(B, H, dh, dh)
                gy = torch.randn(B, L, H, dh)
                gs = torch.randn(B, H, dh, dh)

                r1, k1, v1, w1, a1, b1, s1 = [t.clone().detach().requires_grad_(True) for t in (r, k, v, w, a, bonus, init_s)]
                kap1 = kap.clone().detach().requires_grad_(True) if decouple else k1
                r2, k2, v2, w2, a2, b2, s2 = [t.clone().detach().requires_grad_(True) for t in (r, k, v, w, a, bonus, init_s)]
                kap2 = kap.clone().detach().requires_grad_(True) if decouple else k2

                y_wy, _, st_wy = wkv7_recurrence(
                    r1, k1, v1, kap1, w1, a1, b1, vm,
                    use_delta=use_delta, is_spike=False, chunk_size=16,
                    init_state=s1, return_final_state=True,
                )
                y_seq, _, st_seq = wkv7_recurrence(
                    r2, k2, v2, kap2, w2, a2, b2, vm,
                    use_delta=use_delta, is_spike=False, chunk_size=1,
                    init_state=s2, return_final_state=True,
                )
                torch.testing.assert_close(y_wy, y_seq, atol=2e-5, rtol=1e-4)
                torch.testing.assert_close(st_wy, st_seq, atol=2e-5, rtol=1e-4)

                (y_wy * gy).sum().add((st_wy * gs).sum()).backward()
                (y_seq * gy).sum().add((st_seq * gs).sum()).backward()
                pairs = [(r1, r2), (k1, k2), (v1, v2), (w1, w2), (b1, b2), (s1, s2)]
                if use_delta:
                    pairs.append((a1, a2))
                if decouple:
                    pairs.append((kap1, kap2))
                for t1, t2 in pairs:
                    torch.testing.assert_close(t1.grad, t2.grad, atol=8e-5, rtol=2e-4)

    def test_vectorized_mstep_surrogate_and_fast_rate_loss_match_reference(self) -> None:
        from PolarRWKV.v1.quantizer import (
            PolarSpikeQuantizer,
            _MultiBinarySpikeAndEventV3,
            _MultiSignedSpikeAndEventV3,
            _pos_kernel,
            rate_loss,
        )

        torch.manual_seed(314)
        u0 = torch.randn(4, 12, 16) * 2.5
        gc = torch.randn_like(u0)
        ge = torch.randn_like(u0)

        for steps in (1, 2, 4):
            for surr in ("atan", "fast_sigmoid", "tri_unit", "tri_raw"):
                # Signed multi-step backward vs explicit sum over m
                u = u0.clone().detach().requires_grad_(True)
                sp, ev = _MultiSignedSpikeAndEventV3.apply(u, steps, surr, 2.0)
                (sp * gc + ev * ge).sum().backward()
                g_sum = torch.zeros_like(u0)
                g_diff = torch.zeros_like(u0)
                for m in range(steps):
                    gp = _pos_kernel(u0 - float(m + 1), surr, 2.0)
                    gn = _pos_kernel(-u0 - float(m + 1), surr, 2.0)
                    g_sum = g_sum + gp + gn
                    g_diff = g_diff + gp - gn
                ref_g = gc * g_sum + (ge / float(steps)) * g_diff
                torch.testing.assert_close(u.grad, ref_g, atol=1e-5, rtol=1e-5)

                # Binary & binary_sq multi-step backward vs explicit sum over m
                for squared in (False, True):
                    ub = u0.clone().detach().requires_grad_(True)
                    cb, eb = _MultiBinarySpikeAndEventV3.apply(ub, steps, squared, surr, 2.0)
                    (cb * gc + eb * ge).sum().backward()
                    g_c = torch.zeros_like(u0)
                    g_e = torch.zeros_like(u0)
                    for m in range(steps):
                        gp = _pos_kernel(u0 - float(m + 1), surr, 2.0)
                        g_e = g_e + gp
                        g_c = g_c + (float(2 * m + 1) if squared else 1.0) * gp
                    ref_gb = gc * g_c + (ge / float(steps)) * g_e
                    torch.testing.assert_close(ub.grad, ref_gb, atol=1e-5, rtol=1e-5)

        # Quantizer + rate_loss fast paths vs masked reference (padded & all-valid)
        B, L, H, dh = 3, 10, 2, 8
        for all_valid in (True, False):
            vm = torch.ones((B, L), dtype=torch.bool)
            if not all_valid:
                vm[0, -4:] = False
                vm[2, -2:] = False
            inv_mask = None if all_valid else ~vm[:, :, None, None]
            inv_tok = None if all_valid else vm.sum().clamp_min(1).float().reciprocal()
            for mode in ("signed", "binary", "binary_sq", "magnitude"):
                for ch_bal in (0.0, 1.0):
                    q = PolarSpikeQuantizer(
                        mode, steps=4, param_shape=(H, dh), use_center_bias=True, surrogate="mode_matched", norm="std"
                    )
                    x1 = torch.randn(B, L, H, dh, requires_grad=True)
                    x2 = x1.detach().clone().requires_grad_(True)
                    g_codes = torch.randn(B, L, H, dh)

                    q.zero_grad(set_to_none=True)
                    c1, e1, _ = q(x1, vm, all_valid=all_valid, invalid_mask=inv_mask)
                    rl1 = rate_loss(
                        e1, vm, ch_balance_weight=ch_bal,
                        all_valid=all_valid, inv_valid_tokens=inv_tok, events_already_masked=True,
                    )
                    ((c1 * g_codes).sum() + rl1).backward()
                    gx1 = x1.grad.clone()
                    grho1 = q.rho.grad.clone()
                    gcb1 = q.center_bias.grad.clone()

                    q.zero_grad(set_to_none=True)
                    c2, e2, _ = q(x2, vm, all_valid=False)
                    rl2 = rate_loss(e2, vm, ch_balance_weight=ch_bal)
                    ((c2 * g_codes).sum() + rl2).backward()

                    torch.testing.assert_close(c1, c2, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(e1, e2, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(rl1, rl2, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(gx1, x2.grad, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(grho1, q.rho.grad, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(gcb1, q.center_bias.grad, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
