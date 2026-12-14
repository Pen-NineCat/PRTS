"""Validation-only exposure and gate-swap measurements for frozen B5 models."""

import torch


SCHEMA = 1
MIN_CELL_COUNT = 128
DISCORDANCE_RANGE = (0.2, 0.8)
MIN_SIGN_MASS_COVERAGE = 0.8
# Absolute distances to the nearer of ±1, in units of the unit threshold.
THRESHOLD_BANDWIDTHS = (1 / 64, 1 / 16, 1 / 4)

_CELLS = ('negative_negative', 'negative_positive', 'positive_negative', 'positive_positive')
_NEGATIVE, _POSITIVE = (0, 1), (2, 3)
_SAME_SIGN, _SILENT, _ZERO = (0, 3), (4, 5), (5, 6, 7)
_ALL = tuple(range(8))
_SWAP = {'spike_sign': 'residual_sign', 'residual_sign': 'spike_sign'}
_SIGNS = (-1, 0, 1)
# Bound temporary grouped reductions independently of the trajectory length.
_REDUCTION_POSITIONS = 1 << 18


def _ratio(num, den):
    return num / den if den else None


def _group_masks(spikes, voltage):
    """Four nonzero firing cells, silent nonzero/zero, fired zero negative/positive."""
    neg, pos = spikes == -1, spikes == 1
    below, above, zero = voltage < 0, voltage > 0, voltage == 0
    silent = spikes == 0
    return torch.stack((neg & below, neg & above, pos & below, pos & above,
                        silent & (below | above), silent & zero, neg & zero, pos & zero))


def _group_sum(groups, values):
    # No scatter with floating weights: deterministic CUDA and FP64 sums.
    return torch.where(groups, values, 0).sum(dim=(1, 2), dtype=torch.float64)


def _band_report(width, positions, count, mass, near_mass, effective_count, effective_mass):
    return {'bandwidth': width, 'positions': count, 'position_fraction': _ratio(count, positions),
            'mass': near_mass, 'mass_fraction': _ratio(near_mass, mass),
            'effective_channel_positions': effective_count, 'effective_channel_mass': effective_mass,
            'effective_channel_position_fraction': _ratio(effective_count, count),
            'effective_channel_mass_fraction': _ratio(effective_mass, near_mass)}


class _Exposure:
    def __init__(self, device, channels):
        shape = (len(THRESHOLD_BANDWIDTHS) + 1, len(_ALL), channels)
        self.counts = torch.zeros(shape, device=device, dtype=torch.int64)
        self.masses = torch.zeros(shape, device=device, dtype=torch.float64)

    def update(self, groups, abs_voltage, successor_margin):
        self.counts[0] += groups.sum(dim=(1, 2))
        self.masses[0] += _group_sum(groups, abs_voltage)
        for i, width in enumerate(THRESHOLD_BANDWIDTHS, start=1):
            near = groups & (successor_margin <= width)
            self.counts[i] += near.sum(dim=(1, 2))
            self.masses[i] += _group_sum(near, abs_voltage)

    def report(self, *, expected_positions, final_positions):
        counts, masses = self.counts[0].tolist(), self.masses[0].tolist()
        per_channel = []
        low, high = DISCORDANCE_RANGE
        for i in range(self.counts.shape[-1]):
            cell_counts = [row[i] for row in counts[:4]]
            cell_masses = [row[i] for row in masses[:4]]
            by_sign = {}
            for sign, pair, discordant in (('negative', _NEGATIVE, 1), ('positive', _POSITIVE, 2)):
                by_sign[sign] = {
                    'discordant_count_fraction': _ratio(cell_counts[discordant], sum(cell_counts[j] for j in pair)),
                    'discordant_mass_fraction': _ratio(cell_masses[discordant], sum(cell_masses[j] for j in pair)),
                }
            effective = (min(cell_counts) >= MIN_CELL_COUNT
                         and all(fraction is not None and low <= fraction <= high
                                 for row in by_sign.values() for fraction in row.values()))
            per_channel.append({'channel': i, 'counts': dict(zip(_CELLS, cell_counts, strict=True)),
                                'masses': dict(zip(_CELLS, cell_masses, strict=True)),
                                'positions_with_successors': sum(row[i] for row in counts),
                                'silent': sum(counts[j][i] for j in _SILENT),
                                'zero_residual': sum(counts[j][i] for j in _ZERO),
                                'fired_zero_residual': {'negative': counts[6][i], 'positive': counts[7][i]},
                                'by_spike_sign': by_sign, 'effective': effective})

        effective = [row['effective'] for row in per_channel]
        effective_mask = torch.tensor(effective, device=self.counts.device)
        total_counts = self.counts.sum(dim=-1).tolist()
        total_masses = self.masses.sum(dim=-1).tolist()
        effective_counts = (self.counts * effective_mask).sum(dim=-1).tolist()
        effective_masses = (self.masses * effective_mask).sum(dim=-1).tolist()

        def report_group(indices):
            def subtotal(rows, i):
                return sum(rows[i][j] for j in indices)

            positions, mass = subtotal(total_counts, 0), subtotal(total_masses, 0)
            bands = [_band_report(width, positions, subtotal(total_counts, i), mass,
                                  subtotal(total_masses, i), subtotal(effective_counts, i),
                                  subtotal(effective_masses, i))
                     for i, width in enumerate(THRESHOLD_BANDWIDTHS, start=1)]
            return {'positions': positions, 'mass': mass, 'threshold_neighborhood': bands}

        mass_coverage = {}
        by_spike_sign = {}
        for sign, indices in (('negative', _NEGATIVE), ('positive', _POSITIVE)):
            by_spike_sign[sign] = report_group(indices)
            mass = by_spike_sign[sign]['mass']
            effective_mass = sum(effective_masses[0][j] for j in indices)
            mass_coverage[sign] = {'effective_mass': effective_mass, 'total_mass': mass,
                                   'fraction': _ratio(effective_mass, mass)}

        all_positions = sum(total_counts[0])
        if all_positions != expected_positions:
            raise ValueError('exposure groups did not partition the positions with successors')
        silent = sum(total_counts[0][j] for j in _SILENT)
        return {
            'passed': all(row['fraction'] is not None and row['fraction'] >= MIN_SIGN_MASS_COVERAGE
                          for row in mass_coverage.values()),
            'criteria': {'min_count_per_cell': MIN_CELL_COUNT, 'discordance_range': list(DISCORDANCE_RANGE),
                         'min_mass_coverage_per_spike_sign': MIN_SIGN_MASS_COVERAGE},
            'denominators': {'positions_with_successors': all_positions,
                             'positions_without_successors': final_positions,
                             'fired': all_positions - silent, 'silent': silent,
                             'nonzero_fired': sum(total_counts[0][:4]),
                             'zero_residual': sum(total_counts[0][j] for j in _ZERO),
                             'fired_zero_residual': {'negative': total_counts[0][6],
                                                     'positive': total_counts[0][7]}},
            'threshold_neighborhood_definition': 'abs(abs(factual successor pre_reset) - 1) <= bandwidth',
            'threshold_bandwidths': list(THRESHOLD_BANDWIDTHS),
            'all_positions': report_group(_ALL),
            'cells': {name: report_group((i,)) for i, name in enumerate(_CELLS)},
            'by_spike_sign': by_spike_sign,
            'effective_channels': sum(effective), 'mass_coverage': mass_coverage,
            'per_channel': per_channel,
        }


def _potential_spikes(potential):
    return (potential >= 1).to(torch.int64) - (potential <= -1).to(torch.int64)


def _rates(neuron, spikes, voltage, gate):
    # On CPU a different vector length can change which sigmoid elements use
    # the scalar tail. Match the actual per-time-step shape to reproduce U.
    if voltage.device.type == 'cpu':
        return torch.stack([neuron.retention(s, v, gate=gate)
                            for s, v in zip(spikes, voltage, strict=True)])
    return neuron.retention(spikes, voltage, gate=gate)


_MEASURES = ('delta_u', 'abs_delta_u', 'retained_delta_u', 'abs_retained_delta_u',
             'beta_plus_minus', 'abs_beta_plus_minus', 'delta_beta', 'abs_delta_beta',
             'baseline_threshold_margin', 'swapped_threshold_margin')


class _FixedReplay:
    def __init__(self, neuron, device, dtype, swapped_gate):
        self.swapped_gate = swapped_gate
        a, f, d = (getattr(neuron, name).to(dtype=dtype) for name in ('a', 'f', 'd'))
        self.beta_plus, self.beta_minus = (a + f + d).sigmoid(), (a + f - d).sigmoid()
        self.beta_gap = self.beta_plus - self.beta_minus
        self.transitions = torch.zeros((9, len(_ALL)), device=device, dtype=torch.int64)
        self.changes = torch.zeros((2, len(_ALL)), device=device, dtype=torch.int64)
        self.sums = torch.zeros((len(_MEASURES), len(_ALL)), device=device, dtype=torch.float64)
        self.reconstructed = torch.ones((), device=device, dtype=torch.bool)

    def update(self, neuron, groups, voltage, spikes, current, factual, factual_spikes, margin):
        on = _rates(neuron, spikes, voltage, neuron.gate)
        swap = _rates(neuron, spikes, voltage, self.swapped_gate)
        on_retained, swap_retained = on * voltage, swap * voltage
        alternate = swap_retained + current
        original_spikes = _potential_spikes(factual)
        self.reconstructed &= ((on_retained + current == factual).all()
                               & (original_spikes == factual_spikes).all())
        transition = (original_spikes + 1) * 3 + _potential_spikes(alternate) + 1
        for i in range(9):
            self.transitions[i] += (groups & (transition == i)).sum(dim=(1, 2, 3))
        delta_u = alternate - factual
        delta_retained = swap_retained - on_retained
        delta_beta = swap - on
        self.changes[0] += (groups & (delta_u != 0)).sum(dim=(1, 2, 3))
        self.changes[1] += (groups & (delta_beta != 0)).sum(dim=(1, 2, 3))
        measures = (delta_u, delta_u.abs(), delta_retained, delta_retained.abs(), self.beta_gap,
                    self.beta_gap.abs(), delta_beta, delta_beta.abs(), margin, (alternate.abs() - 1).abs())
        for i, values in enumerate(measures):
            self.sums[i] += torch.where(groups, values, 0).sum(dim=(1, 2, 3), dtype=torch.float64)

    def report(self):
        if not self.reconstructed.item():
            raise ValueError('fixed-state replay failed to reconstruct the baseline successor exactly')
        transitions, changes, sums = self.transitions.tolist(), self.changes.tolist(), self.sums.tolist()

        def row(indices):
            def reduce(values):
                return sum(values[j] for j in indices)

            matrix = [[reduce(transitions[3 * i + j]) for j in range(3)] for i in range(3)]
            n = sum(map(sum, matrix))
            result = {name: {'sum': reduce(sums[i]), 'mean': _ratio(reduce(sums[i]), n)}
                      for i, name in enumerate(_MEASURES)}
            result.update(positions=n, potential_changes=reduce(changes[0]), beta_changes=reduce(changes[1]),
                          spike_changes=n - sum(matrix[i][i] for i in range(3)), transitions=matrix)
            return result

        controls = {'same_sign': row(_SAME_SIGN), 'silent': row(_SILENT), 'zero_residual': row(_ZERO)}
        # `zero_residual` intentionally also covers the zero-voltage part of silence.
        for name, control in controls.items():
            if (any(control[k] for k in ('spike_changes', 'potential_changes', 'beta_changes'))
                    or control['abs_retained_delta_u']['sum'] != 0):
                raise ValueError(f'nonzero gate-swap effect in the {name} control')
        return {'delta_direction': 'swapped minus baseline',
                'threshold_margin_definition': 'abs(abs(successor pre_reset) - 1)',
                'transition_order': list(_SIGNS), 'transition_axes': ['baseline', 'swapped'],
                'beta_plus_by_channel': self.beta_plus.tolist(), 'beta_minus_by_channel': self.beta_minus.tolist(),
                'beta_plus_minus_by_channel': self.beta_gap.tolist(),
                'cells': {name: row((i,)) for i, name in enumerate(_CELLS)}, 'controls': controls}


def _score_margins(logits, labels):
    other = logits.scatter(1, labels[:, None], -float('inf')).amax(dim=1)
    target = logits.gather(1, labels[:, None]).squeeze(1)
    top_two = logits.topk(2, dim=1).values.double()
    return torch.stack((target.double() - other.double(), top_two[:, 0] - top_two[:, 1]))


class _ClosedLoop:
    def __init__(self, device):
        self.counts = torch.zeros(5, device=device, dtype=torch.int64)
        self.margins = torch.zeros((4, 2), device=device, dtype=torch.float64)

    def update(self, baseline, swapped, labels, baseline_pred):
        swapped_pred = swapped.argmax(dim=1)
        correct, swap_correct = baseline_pred == labels, swapped_pred == labels
        self.counts += torch.stack((correct & swap_correct, correct & ~swap_correct,
                                    ~correct & swap_correct, ~correct & ~swap_correct,
                                    baseline_pred != swapped_pred)).sum(dim=1)
        original, alternate = _score_margins(baseline, labels), _score_margins(swapped, labels)
        shift = alternate - original
        self.margins += torch.stack((original, alternate, shift, shift.abs())).sum(dim=-1)

    def report(self, n):
        both, base_only, swap_only, neither, flips = self.counts.tolist()
        return {'n': n, 'baseline_correct': both + base_only, 'swapped_correct': both + swap_only,
                'both_correct': both, 'baseline_only_correct': base_only, 'swapped_only_correct': swap_only,
                'neither_correct': neither, 'prediction_flips': flips,
                'score_margins': {name: {kind: {'sum': values[i], 'mean': values[i] / n}
                                         for kind, values in zip(('baseline', 'swapped', 'shift', 'abs_shift'),
                                                                 self.margins.tolist(), strict=True)}
                                  for i, name in enumerate(('true_class_minus_best_other', 'top1_minus_top2'))}}


@torch.no_grad()
def audit(model, batches, *, replay=False):
    """Consume an iterable of on-device (inputs, labels, mask) batches once.

    Model traces are time-major. Only source states at t=0,...,T-2 enter
    exposure or fixed-state replay; t=T-1 is still a valid successor and all
    steps enter both readouts. B5-G applies only to the two signed gates.
    This function neither opens datasets nor mutates the model or its mode.
    """
    neuron = model.neuron
    if replay and neuron.gate not in _SWAP:
        raise ValueError('gate-swap replay requires spike_sign or residual_sign')
    exposure = fixed = closed = None
    n = expected_positions = final_positions = 0
    for inputs, labels, mask in batches:
        currents, trace = model.trace(inputs, mask)
        if (currents.ndim != 3 or min(currents.shape) == 0 or currents.shape[-1] != neuron.channels
                or any(x.shape != currents.shape for x in (trace.pre_reset, trace.post_reset, trace.spikes))):
            raise ValueError('expected nonempty time-major currents and trace with matching shapes')
        steps, batch_size, channels = currents.shape
        if labels.shape != (batch_size,) or labels.dtype != torch.long or labels.device != currents.device:
            raise ValueError('expected one on-device int64 label per sample')
        if exposure is None:
            device = currents.device
            exposure = _Exposure(device, channels)
            correct = torch.zeros((), device=device, dtype=torch.int64)
            valid = torch.ones((), device=device, dtype=torch.bool)
            if replay:
                fixed = _FixedReplay(neuron, device, currents.dtype, _SWAP[neuron.gate])
                closed = _ClosedLoop(device)
        elif currents.device != device:
            raise ValueError('all audit batches must be on the same device')
        n += batch_size
        final_positions += batch_size * channels
        expected_positions += (steps - 1) * batch_size * channels

        logits = model.head(trace.spikes.mean(dim=0))
        if logits.ndim != 2 or logits.shape[0] != batch_size or logits.shape[1] < 2:
            raise ValueError('expected classifier scores [batch, classes] with at least two classes')
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum()
        valid &= (torch.isfinite(logits).all() & torch.isfinite(trace.pre_reset).all()
                  & torch.isfinite(trace.post_reset).all() & ((0 <= labels) & (labels < logits.shape[1])).all())

        chunk_steps = max(1, _REDUCTION_POSITIONS // (batch_size * channels))
        for start in range(0, steps - 1, chunk_steps):
            stop = min(start + chunk_steps, steps - 1)
            voltage, spikes = trace.post_reset[start:stop], trace.spikes[start:stop]
            successor = trace.pre_reset[start + 1:stop + 1]
            groups, margin = _group_masks(spikes, voltage), (successor.abs() - 1).abs()
            exposure.update(groups, voltage.abs(), margin)
            if replay:
                fixed.update(neuron, groups, voltage, spikes, currents[start + 1:stop + 1], successor,
                             trace.spikes[start + 1:stop + 1], margin)
            del voltage, spikes, successor, groups, margin

        if replay:
            swapped = model(inputs, mask, gate=fixed.swapped_gate)
            valid &= torch.isfinite(swapped).all()
            closed.update(logits, swapped, labels, pred)
        del currents, trace

    if exposure is None:
        raise ValueError('audit requires at least one batch')
    if not valid.item():
        raise ValueError('audit encountered nonfinite states/scores or out-of-range labels')
    return {'schema': SCHEMA, 'baseline': {'correct': correct.item(), 'n': n},
            'exposure': exposure.report(expected_positions=expected_positions, final_positions=final_positions),
            'replay': {'baseline_gate': neuron.gate, 'swapped_gate': fixed.swapped_gate,
                       'fixed_state': fixed.report(), 'closed_loop': closed.report(n)} if replay else None}
