"""PE0 model acceptance on synthetic arrays only (unittest, no SST-2 data)."""

import copy
import io
import math
import os
import unittest
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from PolarEncoder.v0.model import PolarClassifier, PolarEncoder, quantize


MODES = ("binary", "magnitude", "signed")
TEST_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def setUpModule():
    global _settings
    _settings = (
        torch.get_num_threads(), torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(), torch.get_float32_matmul_precision(),
        torch.backends.cudnn.allow_tf32,
    )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def tearDownModule():
    threads, deterministic, warn, precision, tf32 = _settings
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic, warn_only=warn)
    torch.set_float32_matmul_precision(precision)
    torch.backends.cudnn.allow_tf32 = tf32


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def fixture(device="cpu"):
    ids = torch.tensor([[1, 2, 3, 0], [6, 0, 0, 0], [2, 3, 2, 5], [2, 7, 0, 0], [4, 7, 3, 0]], device=device)
    return ids, ids != 0


def tiny(embed="binary", deep="binary"):
    return PolarClassifier(9, embed, deep, steps=2, width=8, max_len=8, heads=2, ff_width=12)


def fixed_encoder(mode, device, steps=1):
    model = PolarEncoder(1, 1, steps=steps, mode=mode).to(device)
    with torch.no_grad():
        model.projection.weight.fill_(1)
        model.projection.bias.zero_()
    return model


class OperatorTests(unittest.TestCase):
    def test_exact_fp32_threshold_and_adjacent_values(self):
        # Include the adjacent representable numbers. Using >=, or performing
        # the hard threshold on a rounded surrogate value, fails these probes.
        pos_inside = float(np.nextafter(np.float32(1), np.float32(0)))
        pos_outside = float(np.nextafter(np.float32(1), np.float32(2)))
        raw = [-2, -pos_outside, -1, -pos_inside, 0, pos_inside, 1, pos_outside, 2]
        expected = {
            "binary": [0, 0, 0, 0, 0, 0, 0, 1, 1],
            "magnitude": [1, 1, 0, 0, 0, 0, 0, 1, 1],
            "signed": [-1, -1, 0, 0, 0, 0, 0, 1, 1],
        }
        for device in TEST_DEVICES:
            for mode in MODES:
                with self.subTest(device=device, mode=mode):
                    u = torch.tensor(raw, device=device, dtype=torch.float32).view(1, 1, -1, 1).expand(2, 2, -1, 1)
                    mask = torch.ones_like(u[0, :, :, 0], dtype=torch.bool)
                    mask[1, 0] = False
                    theta = torch.ones(2, device=device)
                    s, f = quantize(u, mask, theta, theta * .5, mode)
                    target = torch.tensor(expected[mode], device=device, dtype=u.dtype).view(1, 1, -1, 1)
                    exact(s, target.expand_as(s) * mask[None, :, :, None])
                    exact(f, s.abs())

    def test_random_magnitude_and_tied_asymmetric_reduce_to_symmetric(self):
        rng = torch.Generator().manual_seed(479)
        u0 = torch.randn(3, 2, 5, 4, generator=rng)
        mask0 = torch.rand(2, 5, generator=rng) > .25
        mask0[:, 0] = True
        for device in TEST_DEVICES:
            for mode in ("magnitude", "signed"):
                with self.subTest(device=device, mode=mode):
                    u = u0.to(device).requires_grad_()
                    theta = torch.tensor([.375, .5, .75], device=device, requires_grad=True)
                    window = torch.full_like(theta, .5)
                    mask = mask0.to(device)
                    s, f = quantize(u, mask, theta, window, mode)
                    mag, _ = quantize(u, mask, theta, window, "magnitude")
                    exact(mag, s.abs())
                    shared = torch.stack((theta, theta))  # Separate branch inputs, one physical parameter.
                    a, af = quantize(u, mask, shared[0], window, mode, negative_theta=shared[1])
                    exact(a, s)
                    exact(af, f)
                    for left, right in zip(torch.autograd.grad((a + .2 * af).sum(), (u, theta)),
                                           torch.autograd.grad((s + .2 * f).sum(), (u, theta)), strict=True):
                        exact(left, right)

    def test_analytic_proxy_for_output_event_physical_and_raw_threshold(self):
        for device in TEST_DEVICES:
            for mode in MODES:
                with self.subTest(device=device, mode=mode):
                    # Two examples; second is PAD except its central zero. Include
                    # dead zone, both boundaries, and edges of both proxy windows.
                    raw = [-2., -1.5, -1.25, -1., -.75, -.5, 0., .5, .75, 1., 1.25, 1.5, 2.]
                    u = torch.tensor(raw, device=device, dtype=torch.float64).repeat(2).reshape(1, 2, -1, 1)
                    u.requires_grad_()
                    mask = torch.ones((2, len(raw)), device=device, dtype=torch.bool)
                    mask[1] = False
                    mask[1, 6] = True
                    rho = torch.tensor([math.log(math.expm1(1 - .001))], dtype=u.dtype, device=device, requires_grad=True)
                    theta = .001 + F.softplus(rho)
                    h = torch.full_like(theta, .5)
                    gp = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0], device=device, dtype=u.dtype)
                    gn = gp.flip(0) if mode != "binary" else torch.zeros_like(gp)
                    # Nonconstant incoming adjoint gives the two tails different weights.
                    weights = torch.arange(1, len(raw) + 1, device=device, dtype=u.dtype)
                    for i, output in enumerate(quantize(u, mask, theta, h, mode)):
                        sign = -1 if i == 0 and mode == "signed" else 1
                        expected_u = (gp - sign * gn) * weights
                        expected_theta = (-(gp + sign * gn) * weights).sum().view(1)
                        expected_rho = expected_theta * rho.sigmoid()
                        du, dtheta, drho = torch.autograd.grad((output * weights[None, None, :, None]).sum(),
                                                              (u, theta, rho), retain_graph=i == 0)
                        torch.testing.assert_close(du[0, 0, :, 0], expected_u, atol=1e-12, rtol=0)
                        exact(du[0, 1, :, 0], torch.zeros_like(expected_u))
                        torch.testing.assert_close(dtheta, expected_theta, atol=1e-12, rtol=0)
                        torch.testing.assert_close(drho, expected_rho, atol=1e-12, rtol=0)

    def test_signed_negative_event_rate_has_the_opposite_derivative(self):
        for device in TEST_DEVICES:
            with self.subTest(device=device):
                u = torch.tensor([[[[-1.25], [0.0]]]], requires_grad=True, device=device)
                theta = torch.ones(1, requires_grad=True, device=device)
                s, f = quantize(u, torch.ones((1, 2), dtype=torch.bool, device=device), theta, theta.detach() * .5, "signed")
                output_grad, output_threshold = torch.autograd.grad(s.sum(), (u, theta), retain_graph=True)
                event_grad, event_threshold = torch.autograd.grad((f.mean() - .20).abs(), (u, theta))
                exact(output_grad.flatten(), u.new_tensor([1., 0.]))
                exact(event_grad.flatten(), u.new_tensor([-.5, 0.]))
                exact(output_threshold, theta.new_tensor([1.]))
                exact(event_threshold, theta.new_tensor([-.5]))

    def test_slots_repeat_and_permute_with_complete_slot_state(self):
        for device in TEST_DEVICES:
            with self.subTest(device=device):
                enc = fixed_encoder("signed", device, steps=3)
                with torch.no_grad():
                    enc.projection.weight[:, 0] = enc.projection.weight.new_tensor([1., 3., -2.])
                    enc.projection.bias[:] = enc.projection.bias.new_tensor([0., -1.25, .75])
                    enc.quantizer.rho[:] += enc.quantizer.rho.new_tensor([-.2, 0., .2])
                    enc.window[:] = enc.window.new_tensor([.5, .25, .125])
                x = torch.tensor([[[-2.], [0.], [2.]], [[2.], [-2.], [0.]]], device=device)
                mask = torch.tensor([[True, True, True], [True, False, True]], device=device)
                codes, stats = enc.encode(x, mask, diagnostics=True)
                self.assertFalse(torch.equal(codes[0], codes[1]))
                exact(codes, enc.encode(x, mask))
                exact(codes, enc.encode(x, mask))
                perm = [2, 0, 1]
                with torch.no_grad():
                    for field in (enc.projection.weight, enc.projection.bias, enc.quantizer.rho, enc.window):
                        field.copy_(field[perm])
                rotated, rotated_stats = enc(x, mask, diagnostics=True)
                exact(rotated, codes[perm])
                for key in ("pos", "neg", "event", "near_pos", "near_neg", "theta", "window"):
                    exact(rotated_stats[key], stats[key][perm])

    def test_standalone_validation_padding_and_unfolded_counts(self):
        enc = fixed_encoder("magnitude", "cpu")
        x = torch.tensor([[[-2.], [-1.], [1.25], [2.]], [[-2.], [1.], [.75], [2.]]], requires_grad=True)
        mask = torch.tensor([[True, True, True, False], [False, True, True, False]])
        codes, stats = enc(x, mask, diagnostics=True)
        self.assertEqual(int(stats["denominator"]), 5)
        for key, count in {"pos": 1, "neg": 1, "event": 2, "near_pos": 3, "near_neg": 1}.items():
            exact(stats[key], torch.tensor([[count]]))
        codes.sum().backward()
        exact(x.grad[~mask], torch.zeros_like(x.grad[~mask]))
        for bad_mask in (mask.long(), mask[:, :2], torch.zeros_like(mask), torch.empty((2, 0), dtype=torch.bool)):
            with self.assertRaises(ValueError):
                enc(x[:, :0] if bad_mask.shape[1] == 0 else x, bad_mask)
        for bad in (float("inf"), float("nan")):
            corrupted = x.detach().clone()
            corrupted[0, -1, 0] = bad  # Even a non-finite padded input is not silently ignored.
            with self.assertRaisesRegex(ValueError, "finite"):
                enc(corrupted, mask)


class FixedProjectionTests(unittest.TestCase):
    @staticmethod
    def _accuracy_ceiling(codes, labels):
        buckets = {}
        for c, label in zip(codes.tolist(), labels.tolist(), strict=True):
            buckets.setdefault(c, Counter())[label] += 1
        return sum(max(h.values()) for h in buckets.values()) / len(labels)

    def test_binary_and_three_class_affine_readout_and_negative_control(self):
        for device in TEST_DEVICES:
            for mode in MODES:
                with self.subTest(device=device, mode=mode):
                    enc = fixed_encoder(mode, device)
                    enc.requires_grad_(False)
                    u = torch.tensor([-2., 0., 2.], device=device).view(1, 3, 1)
                    s = enc(u, torch.ones_like(u[..., 0], dtype=torch.bool)).flatten()
                    two = s[[0, 2]]
                    two_y = torch.arange(2, device=device)
                    self.assertEqual(self._accuracy_ceiling(two, two_y), .5 if mode == "magnitude" else 1.)
                    if mode != "magnitude":
                        center = .5 if mode == "binary" else 0.
                        exact((two - center > 0).long(), two_y)
                    three_y = torch.arange(3, device=device)
                    self.assertEqual(self._accuracy_ceiling(s, three_y), 1. if mode == "signed" else 2 / 3)
                    if mode == "signed":
                        # Affine scores for classes U=-2, U=0, U=2 respectively.
                        scores = s[:, None] * s.new_tensor([-1., 0., 1.]) + s.new_tensor([0., .5, 0.])
                        exact(scores.argmax(dim=1), three_y)
                    positive = torch.tensor([[[2.], [3.]]], device=device)
                    collision = enc(positive, torch.ones((1, 2), device=device, dtype=torch.bool)).flatten()
                    self.assertEqual(self._accuracy_ceiling(collision, two_y), .5)

    def test_duplicated_slot_yields_one_slots_joint_entropy(self):
        enc = fixed_encoder("signed", "cpu", steps=2)
        x = torch.tensor([[[-2.], [0.], [2.]]])
        s = enc(x, torch.ones((1, 3), dtype=torch.bool)).reshape(2, 3).to(torch.int64) + 1
        exact(s[0], s[1])
        joint = torch.bincount(3 * s[0] + s[1], minlength=9).reshape(3, 3)
        exact(joint, torch.eye(3, dtype=torch.int64))

        def entropy(counts):
            p = counts[counts > 0].to(torch.float64) / counts.sum()
            return float(-(p * p.log2()).sum())

        self.assertAlmostEqual(entropy(joint), math.log2(3))
        self.assertLess(entropy(joint), entropy(joint.sum(0)) + entropy(joint.sum(1)))


class ClassifierTests(unittest.TestCase):
    def test_paired_initialization_strict_state_load_and_optimizer_groups(self):
        states = []
        for arm in MODES:
            torch.manual_seed(500)
            model = tiny(arm)
            states.append(model.state_dict())
            model.load_state_dict(states[0], strict=True)
            self.assertEqual((model.embed.mode, model.deep.mode), (arm, "binary"))
            by_id = {id(p): name for name, p in model.named_parameters()}
            weight, other = model.optimizer_groups()
            self.assertEqual([weight["weight_decay"], other["weight_decay"]], [.01, 0.])
            self.assertEqual(len(weight["params"]) + len(other["params"]), len(by_id))
            self.assertEqual({by_id[id(p)] for p in weight["params"]}, {
                "token_embedding.weight", "position_embedding.weight", "embed.projection.weight", "deep_projection.weight",
                "block.qkv.weight", "block.out.weight", "block.fc1.weight", "block.fc2.weight", "head.weight",
            })
        for state in states[1:]:
            for k, v in states[0].items():
                exact(state[k], v)

    def test_sequential_calibration_and_shared_windows(self):
        for device in TEST_DEVICES:
            with self.subTest(device=device):
                torch.manual_seed(218)
                ids, mask = fixture()
                x, m = ids.to(device), mask.to(device)
                # SS also exercises dual-tail calibration at the latter site.
                models = [tiny(arm, "signed" if arm == "signed" else "binary").to(device) for arm in MODES]
                shared = copy.deepcopy(models[0].state_dict())
                reports = []
                for model in models:
                    model.load_state_dict(shared, strict=True)
                    reports.append(model.calibrate(ids, mask, batch_size=2))
                with torch.no_grad():
                    embed_u = torch.cat([models[0]._embed_u(a, b)[:, b] for a, b in zip(x.split(2), m.split(2), strict=True)], dim=1)
                    ref_deep = torch.cat([models[0]._deep_u(models[0].embed_spikes(a, b), b)[:, b]
                                          for a, b in zip(x.split(2), m.split(2), strict=True)], dim=1)
                    for model, report in zip(models, reports, strict=True):
                        for k, p in model.named_parameters():
                            if not k.endswith(".rho"):
                                exact(p, shared[k])
                        deep_u = torch.cat([model._deep_u(model.embed_spikes(a, b), b)[:, b]
                                            for a, b in zip(x.split(2), m.split(2), strict=True)], dim=1)
                        for site, u, ref in (("embed", embed_u, embed_u), ("deep", deep_u, ref_deep)):
                            stats = report[site]
                            mode = getattr(model, site).mode
                            arr = u.cpu().numpy().astype(np.float64).reshape(model.steps, -1)
                            scores = arr if mode == "binary" else np.abs(arr)
                            q = np.maximum(.002, np.quantile(scores, .8, axis=1, method="linear"))
                            np.testing.assert_allclose(stats["theta"].numpy(), q, rtol=2e-7, atol=1e-7)
                            ref_rms = ref.square().mean(dim=(1, 2)).sqrt().cpu()
                            torch.testing.assert_close(stats["window"], ref_rms.clamp_min(.01) * .5)
                            self.assertEqual(stats["denominator"], int(mask.sum()) * model.width)
                            counts = {k: torch.zeros(model.steps, dtype=torch.long) for k in ("pos", "neg", "event")}
                            for a, b in zip(x.split(2), m.split(2), strict=True):
                                _, _, info = model(a, b, details=True)
                                for k in counts:
                                    counts[k] += info[site][k].sum(dim=1).cpu()
                            for k in counts:
                                exact(stats[k], counts[k])
                            theta = stats["theta"].numpy()[:, None]
                            exact(stats["tie_pos"], torch.from_numpy((arr == theta).sum(axis=1)))
                            neg_ties = (arr == -theta).sum(axis=1) if mode != "binary" else np.zeros(model.steps, dtype=np.int64)
                            exact(stats["tie_neg"], torch.from_numpy(neg_ties))
                for site in ("embed", "deep"):
                    for candidate in reports[1:]:
                        exact(candidate[site]["window"], reports[0][site]["window"])
                exact(reports[1]["embed"]["theta"], reports[2]["embed"]["theta"])

    def test_calibration_ties_stay_silent_and_minimum_is_applied(self):
        ids, mask = fixture()
        for device in TEST_DEVICES:
            with self.subTest(device=device):
                model = tiny("signed").to(device)
                with torch.no_grad():
                    p = model.embed.projection
                    p.weight.zero_()
                    p.bias[:model.width].fill_(1.)
                    p.bias[1:model.width:2].fill_(-1.)
                    p.bias[model.width:].zero_()
                    model.deep_projection.weight.zero_()
                    model.deep_projection.bias.zero_()
                report = model.calibrate(ids, mask, batch_size=2)
                slot_ties = int(mask.sum()) * model.width // 2
                self.assertEqual(report["embed"]["tie_pos"].tolist(), [slot_ties, 0])
                self.assertEqual(report["embed"]["tie_neg"].tolist(), [slot_ties, 0])
                self.assertEqual(report["embed"]["event"].tolist(), [0, 0])
                torch.testing.assert_close(report["embed"]["theta"], torch.tensor([1., .002]))
                torch.testing.assert_close(report["deep"]["theta"], torch.full((2,), .002))

    def test_diagnostics_and_replay_are_forward_equivalent_and_ignore_padding(self):
        for device in TEST_DEVICES:
            with self.subTest(device=device):
                torch.manual_seed(74)
                model = tiny("magnitude", "signed").to(device)
                cpu_ids, cpu_mask = fixture()
                model.calibrate(cpu_ids, cpu_mask, batch_size=2)
                ids, mask = cpu_ids.to(device), cpu_mask.to(device)
                rng_cpu = torch.random.get_rng_state()
                rng_gpu = torch.cuda.get_rng_state() if device == "cuda" else None
                logits, rate, stats = model(ids, mask, details=True)
                exact(torch.random.get_rng_state(), rng_cpu)
                if rng_gpu is not None:
                    exact(torch.cuda.get_rng_state(), rng_gpu)
                plain_logits, plain_rate = model(ids, mask)
                exact(logits, plain_logits)
                exact(rate, plain_rate)
                codes = model.embed_spikes(ids, mask)
                exact(codes, stats["embed"]["codes"])
                exact(model.from_embed(codes, mask), logits)
                deep = model.deep_spikes(codes, mask)
                exact(deep, stats["deep"]["codes"])
                exact(model.from_deep(deep, mask), logits)
                # Invalid code slots are ignored at both replay boundaries.
                valid = mask[None, :, :, None]
                exact(model.deep_spikes(codes.masked_fill(~valid, -1), mask), deep)
                exact(model.from_deep(deep.masked_fill(~valid, 1), mask), logits)
                u_ref = {"embed": model._embed_u(ids, mask), "deep": model._deep_u(codes, mask)}
                # Out-of-range PAD IDs are never looked up or used as keys.
                ids2 = F.pad(ids, (0, 2), value=100000)
                mask2 = F.pad(mask, (0, 2), value=False)
                logits2, rate2, stats2 = model(ids2, mask2, details=True)
                exact(logits2, logits)
                exact(rate2, rate)
                denom = mask.sum() * model.width
                expected_rate = 0.
                for site, info in stats.items():
                    exact(info["denominator"], mask.sum())
                    t, h = (info[k].view(-1, 1, 1, 1) for k in ("theta", "window"))
                    u, m = u_ref[site], mask[None, :, :, None]
                    expected = {
                        "pos": u > t, "neg": u < -t, "event": u.abs() > t,
                        "near_pos": (u - t).abs() < h, "near_neg": (u + t).abs() < h,
                    }
                    for k, pred in expected.items():
                        exact(info[k], (pred & m).sum(dim=(1, 2)))
                        exact(info[k], stats2[site][k])
                    exact(info["event"], (info["codes"] != 0).sum(dim=(1, 2)))
                    self.assertEqual(int(torch.count_nonzero(info["codes"][:, ~mask])), 0)
                    self.assertTrue(all(not a.requires_grad for a in info.values()))
                    expected_rate += (info["event"].sum(1) / denom - .2).abs().mean()
                exact(rate, expected_rate)
                (logits.square().sum() + rate).backward()
                exact(model.token_embedding.weight.grad[0], torch.zeros(model.width, device=device))
                exact(model.position_embedding.weight.grad[ids.shape[1]:], torch.zeros((4, model.width), device=device))

    def test_shared_block_float_values_agree_on_cpu_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        torch.manual_seed(42)
        cpu = tiny("signed")
        gpu = copy.deepcopy(cpu).cuda()
        ids, mask = fixture()
        # Compare continuous tensors before the discontinuity, not exact codes
        # from matmuls that happen to land close to a learned threshold.
        raw = torch.randint(-1, 2, (cpu.steps, *ids.shape, cpu.width)).float()
        raw.masked_fill_(~mask[None, :, :, None], 0)
        for actual, ref in ((gpu._embed_u(ids.cuda(), mask.cuda()), cpu._embed_u(ids, mask)),
                            (gpu._deep_u(raw.cuda(), mask.cuda()), cpu._deep_u(raw, mask))):
            torch.testing.assert_close(actual.cpu(), ref, rtol=2e-5, atol=2e-6)
        # Code slots cannot interact: applying the block one slot at a time agrees.
        separate = torch.cat([cpu._deep_u(z[None], mask) for z in raw])
        torch.testing.assert_close(separate, cpu._deep_u(raw, mask), rtol=2e-5, atol=2e-6)

    def test_model_and_adamw_state_resume_identical_training(self):
        for device in TEST_DEVICES:
            with self.subTest(device=device):
                torch.manual_seed(54)
                ids, mask = fixture()
                net = tiny("signed").to(device)
                net.calibrate(ids, mask, batch_size=3)
                labels = torch.tensor([1, 1, 0, 0, 1], device=device)
                ids, mask = ids.to(device), mask.to(device)

                def optimizer(m):
                    return torch.optim.AdamW(m.optimizer_groups(), lr=3e-4, foreach=False, fused=False)

                def train_step(m, opt, rows):
                    opt.zero_grad(set_to_none=True)
                    logits, r = m(ids[rows], mask[rows])
                    loss = F.cross_entropy(logits, labels[rows]) + .05 * r
                    loss.backward()
                    for p in m.parameters():
                        self.assertIsNotNone(p.grad)
                        self.assertTrue(torch.isfinite(p.grad).all().item())
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1., error_if_nonfinite=True)
                    opt.step()
                    return loss.detach()

                opt = optimizer(net)
                train_step(net, opt, [0, 1, 2])
                buffer = io.BytesIO()
                torch.save({"model": net.state_dict(), "adamw": opt.state_dict()}, buffer)
                uninterrupted = [train_step(net, opt, rows) for rows in ([3, 4], [4, 2, 1])]
                buffer.seek(0)
                restored = torch.load(buffer, map_location="cpu", weights_only=True)
                resumed = tiny("signed").to(device)
                resumed.load_state_dict(restored["model"], strict=True)
                resumed_opt = optimizer(resumed)
                resumed_opt.load_state_dict(restored["adamw"])
                for rows, expected in zip(([3, 4], [4, 2, 1]), uninterrupted, strict=True):
                    exact(train_step(resumed, resumed_opt, rows), expected)
                for k, v in net.state_dict().items():
                    exact(resumed.state_dict()[k], v)
                exact(net.token_embedding.weight[0], torch.zeros(net.width, device=device))


if __name__ == "__main__":
    unittest.main()
