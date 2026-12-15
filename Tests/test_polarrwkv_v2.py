import unittest
from types import SimpleNamespace

import torch

from PolarRWKV.v1.model import PolarRWKV7LM as LegacyLM
from PolarRWKV.v2 import PolarRWKV7Classifier, PolarRWKV7LM, rwkv7_config


SHAPE = dict(vocab_size=32, n_layers=2, heads=2, width=32, ff_width=64, seed=7)


class SiteTargetsTest(unittest.TestCase):
    def setUp(self):
        self.ids = torch.arange(1, 25).reshape(3, 8)
        self.mask = torch.ones_like(self.ids, dtype=torch.bool)
        self.split = SimpleNamespace(inputs=self.ids, valid_mask=self.mask)

    def test_budget_matches_post_calibration_policy(self):
        original = LegacyLM(**SHAPE, embed_mode="stateless", mode="spot", r_mode="binary",
                            k_mode="binary", rk_steps=4, default_steps=4, f2_mode="pot",
                            f2_steps=5, surrogate="mode_matched")
        model = PolarRWKV7LM(**SHAPE, **rwkv7_config("K4_budget"))
        original.calibrate(self.split)
        model.calibrate(self.split)
        model.calibrate(self.split)
        for name, param in original.state_dict().items():
            self.assertTrue(torch.equal(param, model.state_dict()[name]), name)
        original.embed_quant.rate_target = 0.528
        original.deep_quant.rate_target = 0.495
        for block in original.blocks:
            block.wkv.v_quant.rate_target = 0.500
            block.wkv.o_quant.rate_target = 0.412
            block.ffn_mid_quant.rate_target = 0.359
        self.assertEqual(model.site_rate_targets, {
            "E": 0.528, "in": 0.4, "v": 0.5, "o": 0.412, "f1": 0.4, "f2": 0.359, "D": 0.495,
        })
        self.assertEqual(model.blocks[0].wkv.r_quant.rate_target, 0.2)
        self.assertEqual(model.blocks[0].wkv.k_quant.rate_target, 0.2)
        self.assert_same_training(original, model)

    def assert_same_training(self, original, model):
        model.load_state_dict(original.state_dict(), strict=True)
        outputs = []
        for net in (original, model):
            net.train()
            logits, rate = net(self.ids, self.mask)
            (logits.square().mean() + 0.5 * rate).backward()
            outputs.append((logits, rate))
        for old, new in zip(*outputs):
            torch.testing.assert_close(old, new, atol=0, rtol=0)
        for name, p in original.named_parameters():
            torch.testing.assert_close(p.grad, model.get_parameter(name).grad, atol=0, rtol=0, msg=name)

    def test_t4_unchanged(self):
        original = LegacyLM(**SHAPE, mode="signed", r_mode="binary", k_mode="binary",
                            f2_mode="binary_sq", default_steps=4, surrogate="mode_matched")
        self.assert_same_training(original, PolarRWKV7LM(**SHAPE, **rwkv7_config("T4")))

    def test_partial_targets_and_classifier(self):
        cfg = rwkv7_config("K4_budget", site_rate_targets={"v": 0.31})
        model = PolarRWKV7Classifier(**SHAPE, pair_mode=False, **cfg)
        cfg["site_rate_targets"]["v"] = 0.05
        model.calibrate_rows(self.ids, self.mask)
        for block in model.blocks:
            self.assertEqual(block.wkv.v_quant.rate_target, 0.31)
            self.assertEqual(block.ffn_mid_quant.rate_target, 0.359)
            self.assertEqual(block.ffn_mid_quant.steps, 5)
        logits, rate = model(self.ids, self.mask)
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(rate))
        self.assertEqual(rwkv7_config("K4_budget")["site_rate_targets"]["v"], 0.5)
        self.assertEqual(rwkv7_config("T4")["site_rate_targets"], {})

    def test_reject_invalid_or_inactive_targets(self):
        for rate in (False, -0.2, 0, 1, float("inf"), float("nan"), "0.5"):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                rwkv7_config("K4_budget", site_rate_targets={"in": rate})
        with self.assertRaises(ValueError):
            rwkv7_config("K4_budget", site_rate_targets={"V": 0.5})
        with self.assertRaises(ValueError):
            PolarRWKV7LM(**SHAPE, embed_mode="continuous", site_rate_targets={"E": 0.3})
        with self.assertRaises(ValueError):
            PolarRWKV7LM(**SHAPE, site_rate_targets={"kap": 0.3})
