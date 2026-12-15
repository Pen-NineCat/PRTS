"""B0 acceptance tests: exact trajectories, finite-grid capacity, and BPTT."""

import math
import unittest
from fractions import Fraction

import torch
from torch import nn

from PolarLIF.v1.neuron import PTCLIF


_POLARITY_RATES = (Fraction(7, 8), Fraction(3, 8), Fraction(5, 8))
_CONTEXTS = (1.5, -1.5, 0.5, -0.5)
_GRID = tuple(range(32, 57))
_GROUPS = {
    "shared": ((0, 1, 2, 3),),
    "event": ((0, 1), (2, 3)),
    "polarity": ((0,), (1,), (2, 3)),
}


def _logit(rate):
    return math.log(float(rate / (1 - rate)))


def _neuron(variant, rates, *, reset="soft"):
    plus, minus, silent = map(_logit, rates)
    model = PTCLIF(1, variant, reset=reset).double()
    with torch.no_grad():
        model.a.fill_(silent)
        if model.f is not None:
            model.f.fill_((plus + minus) / 2 - silent)
        if model.d is not None:
            model.d.fill_((plus - minus) / 2)
    return model


def _two_step_currents():
    # Batch layout: [initial context, q index, channel]. Each row is a sample.
    first = [[context] * len(_GRID) for context in _CONTEXTS]
    second = [[math.copysign(j / 64, context) for j in _GRID] for context in _CONTEXTS]
    return torch.tensor([first, second], dtype=torch.float64).unsqueeze(-1)


def _exact_labels(rates):
    plus, minus, silent = rates
    # All four residual magnitudes are 1/2. Derive each cutoff without
    # re-running a neuron or rounding a sigmoid logit.
    cutoffs = tuple(1 - beta / 2 for beta in (plus, minus, silent, silent))
    return tuple(tuple(Fraction(j, 64) >= q for j in _GRID) for q in cutoffs)


def _grid_optimum(variant, labels):
    """Enumerate distinct deterministic predictions on each tied group."""
    score = 0
    rates = [None] * len(_CONTEXTS)
    # At j=32 no exact beta in (0, 1) can fire. Even if float sigmoid
    # saturates to 1, a cut there only loses matches (all labels at j=32
    # are false). Cuts 33..56 are attainable; cut 57 means all silent.
    for group in _GROUPS[variant]:
        matches, cut = max(
            (
                sum((j >= cut) == label for c in group for j, label in zip(_GRID, labels[c])),
                cut,
            )
            for cut in range(33, 58)
        )
        score += matches
        # Pick the midpoint of a matching beta interval, off the boundary.
        for c in group:
            rates[c] = Fraction(129 - 2 * cut, 64)
    return score, tuple(rates[:3])


class NeuronTrajectoryTests(unittest.TestCase):
    def test_mirrored_soft_reset_and_silent_rate_one_step_later(self):
        currents = torch.tensor([[1.5, -1.5], [0, 0], [0, 0]], dtype=torch.float64)
        currents = currents.unsqueeze(-1)
        model = _neuron("polarity", _POLARITY_RATES)
        baseline = model(currents)
        expected_v = torch.tensor(
            [[0.5, -0.5], [7 / 16, -3 / 16], [35 / 128, -15 / 128]], dtype=torch.float64
        ).unsqueeze(-1)
        expected_spike = torch.tensor(
            [[1, -1], [0, 0], [0, 0]], dtype=torch.float64
        ).unsqueeze(-1)
        expected_u = expected_v.clone()
        expected_u[0] = currents[0]
        torch.testing.assert_close(baseline.pre_reset, expected_u, rtol=0, atol=1e-15)
        torch.testing.assert_close(baseline.post_reset, expected_v, rtol=0, atol=1e-15)
        torch.testing.assert_close(baseline.spikes, expected_spike, rtol=0, atol=0)

        # Change only the effective silent branch: compensate a in f.
        with torch.no_grad():
            model.f.add_(model.a - _logit(Fraction(1, 2)))
            model.a.fill_(0)
        changed = model(currents)
        torch.testing.assert_close(changed.pre_reset[:2], baseline.pre_reset[:2], rtol=0, atol=1e-15)
        torch.testing.assert_close(changed.post_reset[:2], baseline.post_reset[:2], rtol=0, atol=1e-15)
        torch.testing.assert_close(changed.spikes, expected_spike, rtol=0, atol=0)
        changed_v3 = torch.tensor([[7 / 32], [-3 / 32]], dtype=torch.float64)
        for field in (changed.pre_reset, changed.post_reset):
            torch.testing.assert_close(field[2], changed_v3, rtol=0, atol=1e-15)

    def test_inclusive_thresholds_without_firing_at_adjacent_interior_values(self):
        edges = torch.tensor([1.0, -1.0], dtype=torch.float64)
        inside = torch.nextafter(edges, torch.zeros_like(edges))
        currents = torch.stack(
            (torch.cat((edges, inside)), edges.new_tensor([.25, -.25, 0, 0]))
        ).unsqueeze(-1)
        model = _neuron("polarity", _POLARITY_RATES)
        baseline = model(currents)
        torch.testing.assert_close(baseline.pre_reset[0], currents[0], rtol=0, atol=0)
        torch.testing.assert_close(
            baseline.spikes[0, :, 0], edges.new_tensor([1, -1, 0, 0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            baseline.post_reset[0, :2], torch.zeros_like(currents[0, :2]), rtol=0, atol=0
        )
        with torch.no_grad():
            model.d.mul_(-1)
        changed = model(currents)
        for field, baseline_field in zip(changed, baseline):
            torch.testing.assert_close(field, baseline_field, rtol=0, atol=0)
        torch.testing.assert_close(changed.pre_reset[1, :2], currents[1, :2], rtol=0, atol=0)

    def test_hard_reset_makes_changing_only_d_invisible(self):
        currents = torch.tensor(
            [[1.5, -1.5], [.875, -.875], [.5, -.5], [-1.25, 1.25], [.2, -.2]],
            dtype=torch.float64,
        ).unsqueeze(-1)
        for reset in ("hard", "soft"):
            with self.subTest(reset=reset):
                model = _neuron("polarity", _POLARITY_RATES, reset=reset)
                before = model(currents)
                with torch.no_grad():
                    model.d.mul_(-1)
                after = model(currents)
                if reset == "hard":
                    fired = before.spikes != 0
                    self.assertTrue((before.spikes == 1).any())
                    self.assertTrue((before.spikes == -1).any())
                    self.assertTrue((~fired).any())
                    self.assertTrue((before.post_reset[fired] == 0).all())
                    torch.testing.assert_close(before.post_reset[~fired], before.pre_reset[~fired], rtol=0, atol=0)
                    for a, b in zip(before, after):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                else:
                    # Same change is observable with signed soft-reset residuals.
                    torch.testing.assert_close(
                        before.pre_reset[1] - after.pre_reset[1],
                        currents.new_tensor([[.25], [.25]]), rtol=0, atol=1e-15,
                    )

    def test_parameter_counts_initialization_and_tied_variants(self):
        channels = 4
        models = {variant: PTCLIF(channels, variant) for variant in _GROUPS}
        for variant, names in zip(_GROUPS, (("a",), ("a", "f"), ("a", "f", "d"))):
            with self.subTest(variant=variant):
                model = models[variant]
                self.assertIsInstance(model, nn.Module)
                params = dict(model.named_parameters())
                self.assertEqual(set(params), set(names))
                self.assertEqual(sum(p.numel() for p in params.values() if p.requires_grad), channels * len(names))
                for name, parameter in params.items():
                    self.assertEqual(parameter.shape, (channels,))
                    expected = math.log(4) if name == "a" else 0
                    torch.testing.assert_close(parameter, torch.full_like(parameter, expected), rtol=0, atol=0)

        generator = torch.Generator().manual_seed(2026)
        currents = torch.randn((19, 2, 3, channels), generator=generator)
        currents[0] = currents.new_tensor([1.5, -1.5, 0.5, -1.25])
        shared, event, polarity = (models[variant] for variant in _GROUPS)
        with torch.no_grad():
            a = currents.new_tensor([.4, 1.6, -.8, -.1])
            for model in models.values():
                model.a.copy_(a)
            reference = shared(currents)
            for model in (event, polarity):
                self._assert_same_steps(model(currents), reference)

            event.f.copy_(currents.new_tensor([-.7, .35, .85, -.5]))
            polarity.f.copy_(event.f)
            event_result = event(currents)
            self.assertFalse(torch.equal(event_result.pre_reset[1], reference.pre_reset[1]))
            self._assert_same_steps(polarity(currents), event_result)

    def _assert_same_steps(self, result, expected):
        for name, field, target in zip(("pre_reset", "post_reset", "spikes"), result, expected):
            self.assertEqual(field.shape, target.shape)
            for t in range(field.shape[0]):
                with self.subTest(field=name, t=t):
                    torch.testing.assert_close(field[t], target[t], rtol=0, atol=0)

    def test_shape_and_fresh_state_across_samples_and_calls(self):
        model = PTCLIF(2)
        currents = torch.tensor(
            [[[1.5, -1.25], [.5, -.25]], [[.5, 0], [0, 0]]], dtype=torch.float64
        )
        result = model(currents)
        for i in range(currents.shape[1]):
            separate = model(currents[:, i])
            for actual, expected in zip(result, separate):
                self.assertEqual(actual.shape, currents.shape)
                self.assertEqual(actual.dtype, currents.dtype)
                torch.testing.assert_close(actual[:, i], expected, rtol=0, atol=0)
        zeros = torch.zeros_like(currents)
        for field in model(zeros):
            torch.testing.assert_close(field, zeros, rtol=0, atol=0)
        for field in model(zeros[:0]):
            self.assertEqual(field.shape, (0, 2, 2))


class TwoStepCapacityTests(unittest.TestCase):
    def _check_capacity(self, labels, scores, *, mirror_score=None):
        currents = _two_step_currents()
        label_tensor = torch.tensor(labels)
        for variant, expected in scores.items():
            with self.subTest(variant=variant):
                optimum, rates = _grid_optimum(variant, labels)
                self.assertEqual(optimum, expected)
                model = _neuron(variant, rates)
                predicted = model(currents).spikes[1, :, :, 0] != 0
                self.assertTrue(torch.equal(predicted, torch.tensor(_exact_labels(rates))))
                self.assertEqual((predicted == label_tensor).sum().item(), expected)
                if mirror_score is not None and variant in ("shared", "event"):
                    self.assertTrue(torch.equal(predicted[0], predicted[1]))
                    self.assertEqual((predicted[:2] == label_tensor[:2]).sum().item(), mirror_score)

    def _check_teacher_rates(self, variant, rates, labels):
        # Keep the exact labels, nudge the tested beta slightly upward so the
        # inclusive threshold survives logit/sigmoid rounding in float64, and
        # verify that the actual beta cannot move a cutoff to an adjacent bin.
        shift = Fraction(1, 2**20)
        model = _neuron(variant, tuple(beta + shift for beta in rates))
        with torch.no_grad():
            fired = model.a if model.f is None else model.a + model.f
            plus = fired if model.d is None else fired + model.d
            minus = fired if model.d is None else fired - model.d
            for logit, rate in zip((plus, minus, model.a), rates):
                expected_q = 1 - rate / 2
                actual_q = 1 - Fraction.from_float(logit.sigmoid().item()) / 2
                self.assertGreater(actual_q, expected_q - Fraction(1, 64))
                self.assertLessEqual(actual_q, expected_q)
            predicted = model(_two_step_currents()).spikes[1, :, :, 0] != 0
        self.assertTrue(torch.equal(predicted, torch.tensor(labels)))

    def test_polarity_teacher_mirror_disagreement_and_attainable_bounds(self):
        labels = _exact_labels(_POLARITY_RATES)
        self.assertEqual(next(j for j, label in zip(_GRID, labels[0]) if label), 36)
        self.assertEqual(next(j for j, label in zip(_GRID, labels[1]) if label), 52)
        disagreements = sum(pos != neg for pos, neg in zip(labels[0], labels[1]))
        self.assertEqual((disagreements, len(_GRID)), (16, 25))
        # A sign-blind unit loses exactly one row per disagreeing mirror pair
        # at best; the finite-grid check confirms this ceiling is achievable.
        self.assertEqual(2 * len(_GRID) - disagreements, 34)
        self._check_capacity(labels, {"shared": 84, "event": 84, "polarity": 100}, mirror_score=34)
        self._check_teacher_rates("polarity", _POLARITY_RATES, labels)

    def test_shared_teacher_representable_by_all_three(self):
        rates = (Fraction(5, 8),) * 3
        labels = _exact_labels(rates)
        self.assertTrue(all(row == tuple(j >= 44 for j in _GRID) for row in labels))
        self._check_capacity(labels, dict.fromkeys(_GROUPS, 100))
        for variant in _GROUPS:
            with self.subTest(variant=variant):
                self._check_teacher_rates(variant, rates, labels)

    def test_event_teacher_needs_firing_gate_not_polarity(self):
        rates = (Fraction(7, 8), Fraction(7, 8), Fraction(3, 8))
        labels = _exact_labels(rates)
        self.assertEqual(labels[:2], (tuple(j >= 36 for j in _GRID),) * 2)
        self.assertEqual(labels[2:], (tuple(j >= 52 for j in _GRID),) * 2)
        self._check_capacity(labels, {"shared": 68, "event": 100, "polarity": 100})
        for variant in ("event", "polarity"):
            with self.subTest(variant=variant):
                self._check_teacher_rates(variant, rates, labels)


class NeuronGradientTests(unittest.TestCase):
    def test_signed_spikes_have_two_positive_unit_peak_triangles(self):
        currents = torch.tensor(
            [[-1.5, -1.25, -1, -.75, -.5, 0, .5, .75, 1, 1.25, 1.5]],
            dtype=torch.float64, requires_grad=True,
        )
        for variant in _GROUPS:
            with self.subTest(variant=variant):
                model = PTCLIF(currents.shape[-1], variant).double()
                result = model(currents)
                expected_spikes = currents.new_tensor([[-1, -1, -1, 0, 0, 0, 0, 0, 1, 1, 1]])
                expected_grad = currents.new_tensor([[0, .5, 1, .5, 0, 0, 0, .5, 1, .5, 0]])
                torch.testing.assert_close(result.spikes, expected_spikes, rtol=0, atol=0)
                (grad,) = torch.autograd.grad(result.spikes.sum(), currents)
                torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)

    def test_reset_term_isolated_without_detaching_residual(self):
        currents = torch.tensor([[1.25, -1.25, .75, -.75]], requires_grad=True)
        for reset, expected in (("soft", [1, 1, 1, 1]), ("hard", [0, 0, 1, 1])):
            with self.subTest(reset=reset):
                model = PTCLIF(4, reset=reset)
                (grad,) = torch.autograd.grad(model(currents).post_reset.sum(), currents)
                torch.testing.assert_close(grad, currents.new_tensor([expected]), rtol=0, atol=0)

    def test_future_potential_trains_beta_but_not_the_gate_signal(self):
        model = _neuron("polarity", _POLARITY_RATES)
        currents = torch.tensor(
            [[1.25, -1.25, .75], [0, 0, 0]], dtype=torch.float64, requires_grad=True
        ).unsqueeze(-1)
        result = model(currents)
        di, da, df, dd = torch.autograd.grad(
            result.pre_reset[1].sum(), (currents, model.a, model.f, model.d)
        )
        # Positive, negative and silent contexts are each in surrogate support
        # at step 1. Step 2's loss sees beta times the residual gradient only:
        # no route via d(beta) / d(previous spike), nor via the reset spike.
        expected_di = currents.new_tensor([[7 / 8, 3 / 8, 5 / 8], [1, 1, 1]]).unsqueeze(-1)
        torch.testing.assert_close(di, expected_di, rtol=0, atol=1e-15)
        # d(logit) is residual * beta * (1 - beta), with gate held fixed.
        for grad, numerator in ((da, 37), (df, -8), (dd, 22)):
            torch.testing.assert_close(grad, currents.new_tensor([numerator / 256]), rtol=0, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
