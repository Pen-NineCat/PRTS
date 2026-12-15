"""PA0 analytical/operator tests on synthetic data only."""

import math
import unittest

import torch
from PolarAttention.v1.attention import HardQuantizer, PolarAttention, check_mask, weight_rows


class QuantizerTests(unittest.TestCase):
    def test_hard_codes_strict_ties_and_raw_tails(self):
        for mode, expected in (
            ("binary", [0, 0, 0, 0, 1]),
            ("magnitude", [1, 0, 0, 0, 1]),
            ("signed", [-1, 0, 0, 0, 1]),
        ):
            with self.subTest(mode=mode):
                quantizer = HardQuantizer((1,), mode)
                theta = quantizer.theta.detach().item()
                u = torch.tensor([[[[-2., -theta, 0., theta, 2.], [-4., -4., 4., 4., 4.]]]])
                mask = torch.tensor([[True, False]])
                codes, events, stats = quantizer(u, mask, diagnostics=True)
                torch.testing.assert_close(codes[0, 0, 0], torch.tensor(expected, dtype=u.dtype), rtol=0, atol=0)
                self.assertTrue(torch.equal(codes[:, :, 1], torch.zeros_like(codes[:, :, 1])))
                self.assertTrue(torch.equal(events, codes.abs()))
                counts = {key: stats[key].item() for key in stats if key not in ("theta", "window")}
                self.assertEqual(counts, {
                    "pos": 1, "neg": 1, "event": 1 if mode == "binary" else 2,
                    "near_pos": 1, "near_neg": 1, "tie_pos": 1, "tie_neg": 1, "denominator": 5,
                })
                for key in counts:
                    self.assertEqual(stats[key].dtype, torch.int64)
                self.assertTrue(all(not t.requires_grad for t in stats.values()))

    def test_analytic_vjp_code_and_event_branches(self):
        alpha, beta = 2., 3.
        for mode in ("binary", "magnitude", "signed"):
            with self.subTest(mode=mode):
                quantizer = HardQuantizer((1,), mode).double()
                with torch.no_grad():
                    quantizer.window.fill_(0.75)
                t = quantizer.theta.detach().item()
                h = quantizer.window.item()
                u = torch.tensor([[[[-t - .25, -t + .125, 0., t - .25, t + .125],
                                    [t, t, t, -t, -t]]]], dtype=torch.float64, requires_grad=True)
                mask = torch.tensor([[True, False]])
                codes, events, _ = quantizer(u, mask)
                g_pos = (1 - (u.detach() - t).abs() / h).clamp_min(0) / h
                g_neg = (1 - (u.detach() + t).abs() / h).clamp_min(0) / h
                g_pos[:, :, 1] = g_neg[:, :, 1] = 0
                for dcode, devent in ((alpha, 0.), (0., beta), (alpha, beta)):
                    du, drho = torch.autograd.grad(
                        dcode * codes.sum() + devent * events.sum(), (u, quantizer.rho), retain_graph=True,
                    )
                    pos = (dcode + devent) * g_pos
                    neg_weight = {"binary": 0., "magnitude": dcode + devent, "signed": devent - dcode}[mode]
                    neg = neg_weight * g_neg
                    torch.testing.assert_close(du, pos - neg, atol=1e-12, rtol=1e-10)
                    dtheta = -(pos + neg).sum()
                    torch.testing.assert_close(drho, dtheta * quantizer.rho.sigmoid(), atol=1e-12, rtol=1e-10)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_fp32_signed_vjp_and_mask(self):
        quantizer = HardQuantizer((1, 1), "signed").cuda()
        u = torch.tensor([-.875, 1.125, -.875, 1.125], device="cuda")
        u = u.reshape(1, 1, 1, 2, 2).requires_grad_()
        mask = torch.tensor([[True, False]], device="cuda")
        codes, events, _ = quantizer(u, mask)
        (codes.sum() + 2 * events.sum()).backward()
        # g_pos = g_neg = (1 - .125 / .5) / .5 = 1.5 for their
        # respective entries. The upstream negative-tail factor is 2 - 1.
        torch.testing.assert_close(u.grad.detach().cpu().flatten(), torch.tensor([-1.5, 4.5, 0., 0.]),
                                   atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(quantizer.rho.grad, -6 * quantizer.rho.detach().sigmoid(),
                                   atol=1e-5, rtol=1e-5)

    def test_calibration_reference_and_slot_head_layout(self):
        scale = torch.tensor([[1., 2.], [3., 4.]])
        values = scale[..., None] * torch.tensor([-2., -1., 0., 1., 1.])
        reference = (2 * scale)[..., None].expand(-1, -1, 3)
        mq = HardQuantizer((2, 2), "magnitude")
        sq = HardQuantizer((2, 2), "signed")
        fit = sq.fit_values(values, reference=reference)
        mq.fit_values(values, reference=reference)
        torch.testing.assert_close(sq.theta, scale * 1.2)
        self.assertTrue(torch.equal(mq.theta, sq.theta))
        self.assertTrue(torch.equal(sq.window, scale))
        self.assertTrue(torch.equal(fit["denominator"], torch.full((2, 2), 5)))
        self.assertTrue(torch.equal(fit["neg"], torch.ones((2, 2), dtype=torch.int64)))

        theta = sq.theta.detach()
        # B != T and B != H; nonuniform activations catch a transposition that
        # might otherwise pass even with distinct thresholds.
        u = (theta[..., None] * torch.tensor([[[.5, 2.], [-2., -.5]],
                                               [[2., -2.], [.5, -.5]]])).reshape(2, 1, 2, 1, 2)
        u = u.expand(2, 3, 2, 2, 2).clone().requires_grad_()
        mask = torch.tensor([[True, True], [True, False], [False, True]])
        s, events, stats = sq(u, mask, diagnostics=True)
        m, m_events, _ = mq(u, mask)
        expected = torch.tensor([[[0., 1.], [-1., 0.]], [[1., -1.], [0., 0.]]])
        expected = expected[:, None, :, None, :] * mask[None, :, None, :, None]
        self.assertTrue(torch.equal(s, expected))
        self.assertTrue(torch.equal(m, s.abs()))
        self.assertTrue(torch.equal(m_events, events))
        self.assertTrue(torch.equal(stats["event"], torch.tensor([[4, 4], [8, 0]])))
        self.assertTrue(torch.equal(stats["denominator"], torch.full((2, 2), 8)))

        binary = HardQuantizer((1,), "binary")
        report = binary.fit_values(torch.full((1, 6), -3.))
        self.assertGreaterEqual(binary.theta.item(), torch.tensor(0.002).item())
        self.assertEqual(report["event"].item(), 0)
        self.assertEqual(binary.window.item(), 1.5)
        with self.assertRaisesRegex(ValueError, "detached"):
            binary.fit_values(torch.zeros(1, 6, requires_grad=True))
        with self.assertRaisesRegex(ValueError, "finite"):
            binary.fit_values(torch.tensor([[float("nan")]]))


class WeightRowsTests(unittest.TestCase):
    def test_integer_rounding_and_stop_gradient(self):
        a = torch.tensor([[1., -1.], [-2., -1.], [2., 2.], [2., 3.], [0., 0.]], requires_grad=True)
        expected = torch.tensor([[.5, -.5], [-.5, -.25], [.5, .5], [.25, .375], [0., 0.]])
        w = weight_rows(a, torch.ones_like(a, dtype=torch.bool), "pow2_l1", 4)
        self.assertTrue(torch.equal(w, expected))
        w.sum().backward()
        self.assertTrue(torch.equal(a.grad, torch.tensor([[.5], [.25], [.25], [.125], [1.]]).expand_as(a)))

    def test_valid_zero_empty_and_illegal_nonfinite(self):
        for mapping, expected in (
            ("pow2_l1", [[-.5, -.25], [.5, .5], [0., 0.], [0., 0.]]),
            ("max_gap2", [[.25, .5], [.5, .5], [.5, .5], [0., 0.]]),
            ("softmax", [[1 / (1 + math.exp(.5)), 1 / (1 + math.exp(-.5))],
                         [.5, .5], [.5, .5], [0., 0.]]),
        ):
            with self.subTest(mapping=mapping):
                a = torch.tensor([[-2., -1., float("nan")], [2., 2., float("inf")],
                                  [0., 0., -1e38], [float("nan"), float("inf"), -float("inf")]],
                                 requires_grad=True)
                legal = torch.tensor([[True, True, False]]).expand_as(a).clone()
                legal[-1] = False
                w = weight_rows(a, legal, mapping, 4)
                torch.testing.assert_close(w[:, :2], torch.tensor(expected), rtol=1e-6, atol=0)
                self.assertEqual(w[~legal].count_nonzero().item(), 0)
                grad, = torch.autograd.grad(w.square().sum(), (a,))
                self.assertTrue(torch.isfinite(grad).all().item())
                self.assertEqual(grad[~legal].count_nonzero().item(), 0)
                with self.assertRaisesRegex(ValueError, "finite"):
                    weight_rows(a, torch.ones_like(legal), mapping, 4)

    def test_tie_maximum_splits_its_gradient(self):
        a = torch.tensor([2., 2., 100.], dtype=torch.float64, requires_grad=True)
        w = weight_rows(a, torch.tensor([True, True, False]), "max_gap2", 2)
        (w[0] * 3 + w[1]).backward()
        torch.testing.assert_close(a.grad, torch.tensor([.5, -.5, 0.], dtype=a.dtype) * math.log(2),
                                   atol=1e-12, rtol=1e-10)

    def test_unsupported_ranges(self):
        legal = torch.ones(2, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "accumulator"):
            weight_rows(torch.zeros(2, dtype=torch.float64), legal, "pow2_l1", 2**53)
        with self.assertRaisesRegex(ValueError, "subnormal"):
            weight_rows(torch.zeros(2), legal, "max_gap2", 63)
        with self.assertRaisesRegex(ValueError, "score domain"):
            weight_rows(torch.tensor([.1, 0.]), legal, "pow2_l1", 4)
        w = weight_rows(torch.tensor([-32., 32.]), legal, "max_gap2", 32)
        self.assertTrue(torch.equal(w, torch.tensor([2.**-65, .5])))


def _scalar_mix(q, k, v, valid, causal, mapping):
    """Independent Python scalar oracle: omit illegal pairs from each row."""
    scores, weights, context = [], [], []
    for i, query in enumerate(q):
        keys = [j for j, active in enumerate(valid) if valid[i] and active and (not causal or j <= i)]
        row = [sum(a * b for a, b in zip(query, k[j], strict=True)) for j in keys]
        if not row:
            w = []
        elif mapping == "pow2_l1":
            denominator = 1 << (max(1, int(sum(abs(a) for a in row))) - 1).bit_length()
            w = [x / denominator for x in row]
        elif mapping == "max_gap2":
            w = [2.**(x - max(row) - 1) for x in row]
        else:
            masses = [math.exp((x - max(row)) / math.sqrt(len(query))) for x in row]
            w = [x / sum(masses) for x in masses]
        expand = dict(zip(keys, zip(row, w, strict=True), strict=True))
        scores.append([expand.get(j, (0., 0.))[0] for j in range(len(valid))])
        weights.append([expand.get(j, (0., 0.))[1] for j in range(len(valid))])
        context.append([sum(wi * v[j][c] for wi, j in zip(w, keys, strict=True)) for c in range(len(query))])
    return scores, weights, context


class AttentionTests(unittest.TestCase):
    def test_scalar_oracle_over_modes_mappings_and_causal(self):
        backends = [("cpu", torch.float64), ("cpu", torch.float32)]
        if torch.cuda.is_available():
            backends.append(("cuda", torch.float32))
        mask_cpu = torch.tensor([[True, False, True, True], [False, True, True, False]])
        for device, dtype in backends:
            torch_dev = torch.device(device)
            generator = torch.Generator().manual_seed(29)
            shape = (2, 2, 2, 4, 3)
            u_q, u_k, v = [torch.randn(shape, generator=generator, dtype=dtype) for _ in range(3)]
            for mode, mapping in [(mode, mapping) for mode in ("binary", "magnitude", "signed")
                                  for mapping in ("pow2_l1", "max_gap2", "softmax")] + [("continuous", "softmax")]:
                def code(x):
                    if mode == "continuous":
                        return x
                    if mode == "binary":
                        return (x > .5).to(dtype)
                    active = (x.abs() > .5).to(dtype)
                    return x.sign() * active if mode == "signed" else active

                q, k = code(u_q), code(u_k)
                a = PolarAttention(6, 2, 2, qk_mode=mode, mapping=mapping).to(device=torch_dev, dtype=dtype)
                for causal in (False, True):
                    with self.subTest(device=device, dtype=dtype, mode=mode, mapping=mapping, causal=causal):
                        c, d = a.mix(q.to(torch_dev), k.to(torch_dev), v.to(torch_dev), mask_cpu.to(torch_dev),
                                     causal=causal, diagnostics=True)
                        for t in range(shape[0]):
                            for b, mask in enumerate(mask_cpu.tolist()):
                                for h in range(shape[2]):
                                    idx = (t, b, h)
                                    expected = _scalar_mix(q[idx].tolist(), k[idx].tolist(), v[idx].tolist(),
                                                           mask, causal, mapping)
                                    for i, (actual, ref) in enumerate(zip(
                                        (d["scores"][idx], d["weights"][idx], c[idx]), expected, strict=True,
                                    )):
                                        atol, rtol = ((1e-12, 1e-10) if dtype == torch.float64 else (1e-5, 1e-5))
                                        if mode != "continuous" and (i == 0 or (i == 1 and mapping == "pow2_l1")):
                                            atol = rtol = 0
                                        torch.testing.assert_close(actual.cpu(), torch.tensor(ref, dtype=dtype),
                                                                   atol=atol, rtol=rtol)

    def test_signed_products_and_folded_products_are_not_abs_scores(self):
        a = PolarAttention(2, 1, 1, qk_mode="signed", mapping="pow2_l1")
        m = PolarAttention(2, 1, 1, qk_mode="magnitude", mapping="pow2_l1")
        q = torch.tensor([1., 1., 1., 1.]).reshape(1, 1, 1, 2, 2)
        k = torch.tensor([1., -1., -1., -1.]).reshape_as(q)
        valid = torch.ones((1, 2), dtype=torch.bool)
        _, signed = a.mix(q, k, k, valid, causal=False, diagnostics=True)
        _, folded = m.mix(q.abs(), k.abs(), k, valid, causal=False, diagnostics=True)
        self.assertTrue(torch.equal(signed["scores"].flatten(), torch.tensor([0., -2., 0., -2.])))
        self.assertTrue(torch.equal(folded["scores"].flatten(), torch.tensor([2., 2., 2., 2.])))
        self.assertEqual(signed["same_products"].item(), 2)
        self.assertEqual(signed["opposite_products"].item(), 6)
        self.assertEqual(signed["coactive_pairs"].item(), 4)
        self.assertEqual(signed["coactive_products"].item(), 8)
        self.assertEqual(signed["legal_pairs"].item(), 4)
        self.assertEqual(signed["legal_product_coordinates"].item(), 8)
        self.assertIsNone(folded["same_products"])
        self.assertIsNone(folded["opposite_products"])
        self.assertEqual(folded["coactive_products"].item(), 8)
        flip = torch.tensor([-1., 1.])
        _, both = a.mix(q * flip, k * flip, k, valid, causal=False, diagnostics=True)
        _, one = a.mix(q * flip, k, k, valid, causal=False, diagnostics=True)
        self.assertTrue(torch.equal(both["scores"], signed["scores"]))
        self.assertFalse(torch.equal(one["scores"], signed["scores"]))

    def test_fixed_projection_label_mechanism_and_cancellation(self):
        for mode, labels in (("signed", [1., 1., -1., -1.]), ("magnitude", [0., 0., 0., 0.])):
            with self.subTest(mode=mode):
                a = PolarAttention(1, 1, 1, qk_mode=mode, mapping="pow2_l1")
                q = torch.ones(1, 2, 1, 2, 1)
                v = torch.tensor([1., -1., 1., -1.]).reshape_as(q)
                k = torch.tensor([1., -1., -1., 1.]).reshape_as(q)
                if mode == "magnitude":
                    k = k.abs()
                out, d = a.mix(q, k, v, torch.ones(2, 2, dtype=torch.bool), causal=False, diagnostics=True)
                self.assertTrue(torch.equal(out.flatten(), torch.tensor(labels)))
                bucket = d["buckets"]["2-7"]
                self.assertEqual(bucket["l1_sum"].item(), 4.)
                self.assertEqual(bucket["cancellation_sum"].item(), 4. if mode == "signed" else 0.)
                self.assertEqual(bucket["context_rms_sum"].item(), 4. if mode == "signed" else 0.)

    def test_legal_key_buckets_and_empty_vs_valid_zero(self):
        a = PolarAttention(1, 1, 1, qk_mode="signed", mapping="pow2_l1")
        u = torch.zeros(1, 1, 1, 34, 1)
        mask = torch.ones(1, 34, dtype=torch.bool)
        mask[0, 3] = False
        _, d = a.mix(u, u, u, mask, causal=True, diagnostics=True)
        self.assertEqual(d["legal_pairs"].item(), 33 * 34 // 2)
        self.assertEqual(d["empty_rows"].item(), 1)
        self.assertEqual(d["zero_score_rows"].item(), 33)
        self.assertEqual(d["valid_rows"].item(), 33)
        for stats, n_rows in zip(d["buckets"].values(), (1, 6, 24, 2), strict=True):
            self.assertEqual(stats["rows"].item(), n_rows)
            self.assertEqual(stats["zero_score_rows"].item(), n_rows)
            self.assertEqual(stats["nonzero_weight_rows"].item(), 0)

    def test_output_bias_pad_strict_input_and_continuous_rate(self):
        a = PolarAttention(2, 1, 1, qk_mode="signed", mapping="pow2_l1")
        with torch.no_grad():
            a.qkv.weight.zero_()
            a.qkv.bias.zero_()
            a.out.weight.fill_(1.)
            a.out.bias.copy_(torch.tensor([.4, -.5]))
        x = torch.ones(1, 1, 2, 2, requires_grad=True)
        mask = torch.tensor([[True, False]])
        out, rate, d = a(x, mask, diagnostics=True)
        self.assertTrue(torch.equal(out[0, 0, 0], a.out.bias))
        self.assertEqual(out[:, :, 1].count_nonzero().item(), 0)
        self.assertEqual(d["context"].count_nonzero().item(), 0)
        self.assertTrue(rate.requires_grad)
        self.assertEqual(d["mixing"]["empty_rows"].item(), 1)
        self.assertEqual(d["mixing"]["zero_score_rows"].item(), 1)
        out.sum().backward()
        self.assertTrue(torch.equal(a.out.bias.grad, torch.ones(2)))
        for bad in (mask[None], mask.long(), torch.zeros_like(mask), mask.to(device="meta")):
            with self.assertRaises(ValueError):
                check_mask(bad, 1, 2, x.device)
        with self.assertRaises(ValueError):
            a(x.float().squeeze(0), mask)
        with self.assertRaises(ValueError):
            a(x.double(), mask)
        with self.assertRaisesRegex(ValueError, "finite.*PAD"):
            a(x.masked_fill(~mask[..., None], float("nan")), mask)
        with self.assertRaisesRegex(ValueError, "requires softmax"):
            PolarAttention(2, 1, 1, qk_mode="continuous", mapping="pow2_l1")
        continuous = PolarAttention(2, 1, 1, qk_mode="continuous", mapping="softmax")
        _, rate, d = continuous(x, mask, diagnostics=True)
        self.assertEqual(rate.item(), 0)
        self.assertIsNone(d["q_stats"])
        self.assertIsNone(d["k_stats"])
        self.assertIsNone(continuous.q_quantizer)
        self.assertIsNone(continuous.k_quantizer)

    def test_pairing_calibration_replay_pad_invariance_and_causal_prefix(self):
        mask = torch.tensor([[True, False, True], [True, True, True]])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(89)
            a = PolarAttention(4, 2, 2, qk_mode="signed", mapping="max_gap2")
            torch.manual_seed(89)
            m = PolarAttention(4, 2, 2, qk_mode="magnitude", mapping="max_gap2")
            torch.manual_seed(89)
            c = PolarAttention(4, 2, 2, qk_mode="continuous", mapping="softmax")
            x = torch.randn(2, 2, 3, 4)
        for name, param in c.named_parameters():
            self.assertTrue(torch.equal(param, a.get_parameter(name)))
            self.assertTrue(torch.equal(param, m.get_parameter(name)))
        uq, uk, _ = a.project(x, mask)
        q, k = (u.detach().transpose(1, 2)[:, :, mask].flatten(2).cpu() for u in (uq, uk))
        fits, fitm = a.fit_calibration(q, k), m.fit_calibration(q, k)
        for site in ("q", "k"):
            self.assertTrue(torch.equal(fits[site]["theta"], fitm[site]["theta"]))
            self.assertTrue(torch.equal(fits[site]["window"], fitm[site]["window"]))

        rng = torch.random.get_rng_state()
        reference, rate, d = a(x, mask, causal=True, diagnostics=True)
        plain, plain_rate, absent = a(x, mask, causal=True)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))
        self.assertTrue(torch.equal(reference, plain))
        self.assertTrue(torch.equal(rate, plain_rate))
        self.assertIsNone(absent)
        for key in ("q", "k", "v", "context"):
            self.assertFalse(d[key].requires_grad)
        replay, _ = a.mix(d["q"], d["k"], d["v"], mask, causal=True)
        self.assertTrue(torch.equal(replay, d["context"]))
        x = x.requires_grad_()
        out, rate, _ = a(x, mask, causal=True)
        (out.square().sum() + rate).backward()
        self.assertEqual(x.grad[:, 0, 1].count_nonzero().item(), 0)
        for quant in (a.q_quantizer, a.k_quantizer):
            self.assertGreater(quant.rho.grad.abs().sum().item(), 0)

        changed = torch.nn.functional.pad(x.detach().masked_fill(~mask[..., None], 1e15),
                                          (0, 0, 0, 1), value=1e12)
        _, b, length, width = changed.shape
        extended_mask = torch.cat((mask, torch.zeros((b, 1), dtype=torch.bool)), dim=1)
        combined = torch.cat((changed, torch.zeros((2, 1, length, width))), dim=1)
        batch_mask = torch.cat((extended_mask, torch.ones((1, length), dtype=torch.bool)), dim=0)
        variant, _, _ = a(combined, batch_mask, causal=True)
        torch.testing.assert_close(variant[:, :b, :3], reference, atol=1e-5, rtol=1e-5)
        future = x.detach().clone()
        future[:, :, -1] += 2
        test, _, _ = a(future, mask, causal=True)
        prefix, _, _ = a(x.detach()[:, :, :2], mask[:, :2], causal=True)
        torch.testing.assert_close(test[:, :, :2], reference[:, :, :2], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(prefix, reference[:, :, :2], atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
