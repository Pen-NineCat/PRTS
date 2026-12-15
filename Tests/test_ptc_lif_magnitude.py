"""Synthetic trajectory and gradient checks for the magnitude control."""

import math
import unittest

import torch

from PolarLIF.v1.neuron import PTCLIF


def _magnitude(*, reset="soft"):
    model = PTCLIF(1, "magnitude", reset=reset).double()
    with torch.no_grad():
        model.a.zero_()
        model.f.fill_(-math.log(2))
        model.d.fill_(2 * math.log(2))
    return model


class MagnitudeNeuronTests(unittest.TestCase):
    def test_manual_unsaturated_and_saturated_mirrors(self):
        currents = torch.tensor(
            [[1.25, -1.25, 2.25, -2.25], [0, 0, 0, 0]], dtype=torch.float64
        ).unsqueeze(-1)
        output = _magnitude()(currents)
        # Residual magnitudes 1/4 and 5/4 give gates -1/2 and 1, hence
        # logits -2*log(2) and log(2) and retentions 1/5 and 2/3.
        expected_v = currents.new_tensor(
            [[1 / 4, -1 / 4, 5 / 4, -5 / 4], [1 / 20, -1 / 20, 5 / 6, -5 / 6]]
        ).unsqueeze(-1)
        expected_u = torch.stack((currents[0], expected_v[1]))
        expected_spikes = currents.new_tensor([[1, -1, 1, -1], [0, 0, 0, 0]]).unsqueeze(-1)
        torch.testing.assert_close(output.pre_reset, expected_u, rtol=0, atol=1e-15)
        torch.testing.assert_close(output.post_reset, expected_v, rtol=0, atol=1e-15)
        torch.testing.assert_close(output.spikes, expected_spikes, rtol=0, atol=0)
        for field in output:
            torch.testing.assert_close(field[:, ::2], -field[:, 1::2], rtol=0, atol=0)

    def test_silence_uses_only_a_even_with_nonzero_residual(self):
        currents = torch.tensor(
            [[5 / 8, -5 / 8], [0, 0], [0, 0]], dtype=torch.float64
        ).unsqueeze(-1)
        # At |V|=5/8 the shape function alone is 1/4, but a zero spike
        # must disable both firing offsets so the retention stays at 1/2.
        output = _magnitude()(currents)
        expected = currents.new_tensor(
            [[5 / 8, -5 / 8], [5 / 16, -5 / 16], [5 / 32, -5 / 32]]
        ).unsqueeze(-1)
        for field in (output.pre_reset, output.post_reset):
            torch.testing.assert_close(field, expected, rtol=0, atol=0)
        torch.testing.assert_close(output.spikes, torch.zeros_like(currents), rtol=0, atol=0)

    @torch.no_grad()
    def test_zero_offsets_recover_event_and_shared_exactly(self):
        generator = torch.Generator().manual_seed(2026)
        currents = torch.randn((12, 2, 3, 4), generator=generator)
        currents[0] = currents.new_tensor([1.25, -2.25, 0.75, -0.3])
        shared, event, magnitude = (PTCLIF(4, variant) for variant in ("shared", "event", "magnitude"))
        for model in (shared, event, magnitude):
            model.a.copy_(currents.new_tensor([0.4, 1.6, -0.8, -0.1]))
        baseline = shared(currents)
        for actual, expected in zip(magnitude(currents), baseline):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        event.f.copy_(currents.new_tensor([-0.7, 0.35, 0.85, -0.5]))
        magnitude.f.copy_(event.f)
        reference = event(currents)
        self.assertFalse(torch.equal(reference.pre_reset[1], baseline.pre_reset[1]))
        for actual, expected in zip(magnitude(currents), reference):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_parameter_count_shape_and_initialization_match_polarity(self):
        channels = 4
        for variant in ("polarity", "magnitude"):
            with self.subTest(variant=variant):
                parameters = dict(PTCLIF(channels, variant).named_parameters())
                self.assertEqual(set(parameters), {"a", "f", "d"})
                self.assertEqual(
                    sum(p.numel() for p in parameters.values() if p.requires_grad), 3 * channels
                )
                for name, value in (("a", math.log(4)), ("f", 0), ("d", 0)):
                    parameter = parameters[name]
                    self.assertEqual(parameter.shape, (channels,))
                    torch.testing.assert_close(
                        parameter, torch.full_like(parameter, value), rtol=0, atol=0
                    )

    def test_hard_reset_makes_d_invisible(self):
        currents = torch.tensor(
            [[1.25, -2.25], [0.75, -0.75], [0, 0], [-1.25, 1.5], [0.25, 0]],
            dtype=torch.float64,
        ).unsqueeze(-1)
        model = _magnitude(reset="hard")
        output = model(currents)
        self.assertTrue((output.spikes[0, :, 0] == currents.new_tensor([1, -1])).all())
        self.assertTrue((output.post_reset[output.spikes != 0] == 0).all())
        (grad_d,) = torch.autograd.grad(output.pre_reset.sum(), model.d)
        torch.testing.assert_close(grad_d, torch.zeros_like(model.d), rtol=0, atol=0)
        with torch.no_grad():
            model.d.zero_()
            for actual, expected in zip(model(currents), output):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_backward_holds_gate_and_reset_fixed_but_trains_decay(self):
        model = _magnitude()
        currents = torch.tensor(
            [[1.25, -1.25, 0.75], [0, 0, 0]], dtype=torch.float64, requires_grad=True
        ).unsqueeze(-1)
        weights = currents.new_tensor([[1], [2], [1]])
        loss = (weights * model(currents).pre_reset[1]).sum()
        di, da, df, dd = torch.autograd.grad(loss, (currents, model.a, model.f, model.d))
        # Every first-step potential has a nonzero spike surrogate derivative.
        # Only the main voltage path should contribute, with retentions 1/5,
        # 1/5, and 1/2; neither the gate inputs nor reset spike send gradients.
        expected_di = currents.new_tensor([[1 / 5, 2 / 5, 1 / 2], [1, 2, 1]]).unsqueeze(-1)
        torch.testing.assert_close(di, expected_di, rtol=0, atol=1e-15)
        # Weighted dL/d(logit) = weight * V * beta * (1 - beta)
        # gives [1/25, -2/25, 3/16]. f takes the fired terms only;
        # d scales those by the fixed gate, -1/2.
        for gradient, expected in ((da, 59 / 400), (df, -1 / 25), (dd, 1 / 50)):
            torch.testing.assert_close(gradient, currents.new_tensor([expected]), rtol=0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
