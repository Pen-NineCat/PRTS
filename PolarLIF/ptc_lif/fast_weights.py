"""Independent, untrained fast-weight recall for the A0 probes."""

import torch


def _encode_and_normalize(
    raw: torch.Tensor, encoding: str, dtype: torch.dtype
) -> torch.Tensor:
    if encoding == "binary":
        encoded = raw > 0
    elif encoding == "ternary":
        encoded = raw.sign()
    elif encoding == "unsigned":
        encoded = raw.sign().ne(0)  # The magnitude of the sign, without its polarity.
    else:
        raise ValueError(f"Unknown fast-weight encoding: {encoding!r}")

    encoded = encoded.to(dtype=dtype)
    norms = torch.linalg.vector_norm(encoded, dim=-1, keepdim=True)
    # Use a unit denominator only for zero rows, leaving those rows zero.
    return encoded / norms.masked_fill(norms == 0, 1)


def recall(
    keys: torch.Tensor,
    values: torch.Tensor,
    queries: torch.Tensor,
    *,
    encoding: str,
    rule: str,
) -> torch.Tensor:
    """Write one episode in order and independently read from its final weights.

    The inputs have shapes (writes, d_key), (writes, d_value), and
    (queries, d_key) on the same device. The output has shape
    (queries, d_value) and uses the floating-point dtype of values.
    Binary encodes positive events only; ternary retains signs; unsigned
    retains event positions without signs and is an exploratory control.
    Both add and delta use unit write steps and L2-normalized keys/queries.
    """
    if keys.ndim != 2 or values.ndim != 2 or queries.ndim != 2:
        raise ValueError("keys, values, and queries must be matrices")
    if keys.shape[0] != values.shape[0]:
        raise ValueError("keys and values must have the same number of writes")
    if keys.shape[1] != queries.shape[1]:
        raise ValueError("keys and queries must have the same width")
    if keys.device != values.device or queries.device != values.device:
        raise ValueError("keys, values, and queries must be on the same device")
    if not values.is_floating_point():
        raise TypeError("values must have a floating-point dtype")
    if rule not in ("add", "delta"):
        raise ValueError(f"Unknown fast-weight write rule: {rule!r}")

    # Preserve the caller's values dtype even under ambient autocast.
    with torch.autocast(device_type=values.device.type, enabled=False):
        keys = _encode_and_normalize(keys, encoding, values.dtype)
        queries = _encode_and_normalize(queries, encoding, values.dtype)
        nonzero_keys = keys.ne(0).any(dim=-1)
        weights = values.new_zeros((values.shape[1], keys.shape[1]))
        for key, value in zip(keys[nonzero_keys], values[nonzero_keys], strict=True):
            correction = value - weights @ key if rule == "delta" else value
            weights = weights + torch.outer(correction, key)

        predictions = queries @ weights.T
        return predictions.masked_fill(~queries.ne(0).any(dim=-1, keepdim=True), 0)
