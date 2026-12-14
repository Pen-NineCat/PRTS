"""A1 批量快权重写入与读回，各情节的权重状态互相独立。"""

import torch

from .fast_weights import _encode_and_normalize


def recall_batched(
    keys: torch.Tensor,
    values: torch.Tensor,
    queries: torch.Tensor,
    *,
    encoding: str,
    rule: str,
) -> torch.Tensor:
    """从零写入一批情节，再从各自的最终权重读回。

    输入形状依次为 [B, writes, d_key]、[B, writes, d_value]、
    [B, queries, d_key]，输出为 [B, queries, d_value]。
    沿用 A0 的编码、单位化和零键／零查询约定，精度由 values 决定。
    """
    if keys.ndim != 3 or values.ndim != 3 or queries.ndim != 3:
        raise ValueError("keys, values, and queries must be rank-3 tensors")
    if keys.shape[0] != values.shape[0] or keys.shape[0] != queries.shape[0]:
        raise ValueError("keys, values, and queries must have the same batch size")
    if keys.shape[1] != values.shape[1]:
        raise ValueError("keys and values must have the same number of writes")
    if keys.shape[2] != queries.shape[2]:
        raise ValueError("keys and queries must have the same width")
    if keys.device != values.device or queries.device != values.device:
        raise ValueError("keys, values, and queries must be on the same device")
    if not values.is_floating_point():
        raise TypeError("values must have a floating-point dtype")
    if rule not in ("add", "delta"):
        raise ValueError(f"Unknown fast-weight write rule: {rule!r}")

    with torch.autocast(device_type=values.device.type, enabled=False):
        keys = _encode_and_normalize(keys, encoding, values.dtype)
        queries = _encode_and_normalize(queries, encoding, values.dtype)
        skipped = ~keys.ne(0).any(dim=-1, keepdim=True)
        if rule == "add":
            # 跳过的值可能含 NaN 或 Inf，必须先屏蔽再乘以键。
            weights = torch.bmm(values.masked_fill(skipped, 0).transpose(1, 2), keys)
        else:
            weights = values.new_zeros((keys.shape[0], values.shape[2], keys.shape[2]))
            for step in range(keys.shape[1]):
                key = keys[:, step, :].unsqueeze(-1)
                estimate = torch.bmm(weights, key).squeeze(-1)
                correction = (values[:, step, :] - estimate).masked_fill(
                    skipped[:, step, :], 0
                )
                weights = weights + correction.unsqueeze(-1) * key.transpose(1, 2)

        predictions = torch.bmm(queries, weights.transpose(1, 2))
        return predictions.masked_fill(~queries.ne(0).any(dim=-1, keepdim=True), 0)


def append_readout(
    predictions: torch.Tensor,
    similarities: torch.Tensor,
    probe_index: torch.Tensor,
    probe_values: torch.Tensor,
    *,
    rule: str,
) -> torch.Tensor:
    """用秩一更新读回追加一次写入后的预测，不重建权重。

    predictions 为原读回 [B, N, V]；similarities 为各单位化查询和
    单位化探针键的点积 [B, N]；probe_values 为新值 [B, V]。
    probe_index [B] 指向各情节中与探针键相同的查询，以取 delta 用的旧预测。
    对正常写入，秩一恒等式以有限值为前提；零探针始终跳过，即使新值非有限。
    """
    if predictions.ndim != 3:
        raise ValueError("predictions must have shape [B, N, V]")
    batch, queries, width = predictions.shape
    if similarities.shape != (batch, queries):
        raise ValueError("similarities must have shape [B, N]")
    if probe_index.shape != (batch,) or probe_values.shape != (batch, width):
        raise ValueError("probe_index and probe_values must have shapes [B] and [B, V]")
    if any(
        tensor.device != predictions.device
        for tensor in (similarities, probe_index, probe_values)
    ):
        raise ValueError("all inputs must be on the same device")
    if not predictions.is_floating_point() or any(
        tensor.dtype != predictions.dtype for tensor in (similarities, probe_values)
    ):
        raise TypeError("predictions, similarities, and probe_values need the same floating dtype")
    if probe_index.dtype not in (torch.int32, torch.int64):
        raise TypeError("probe_index must have an integer index dtype")
    if rule not in ("add", "delta"):
        raise ValueError(f"Unknown fast-weight write rule: {rule!r}")

    index = probe_index.to(dtype=torch.long).unsqueeze(-1)
    correction = probe_values
    if rule == "delta":
        prior = predictions.gather(1, index.unsqueeze(-1).expand(-1, 1, width))
        correction = correction - prior.squeeze(1)
    # 只有零探针的自相似度为零；跳过它，包括可能非有限的新值。
    correction = correction.masked_fill(similarities.gather(1, index) == 0, 0)
    return predictions + similarities.unsqueeze(-1) * correction.unsqueeze(1)
