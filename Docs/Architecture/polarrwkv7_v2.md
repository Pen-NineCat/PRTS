# PolarRWKV-7 v2

The [v2 models](../../PolarRWKV/v2/model.py) reuse the [v1](polarrwkv7.md) blocks, recurrence and quantizers. Use the same preset for the language model and classifier.

```python
from PolarRWKV.v2 import PolarRWKV7LM, rwkv7_config

baseline = PolarRWKV7LM(**rwkv7_config("T4"))
cfg = rwkv7_config("K4_budget", site_rate_targets={"v": 0.48})
model = PolarRWKV7LM(**cfg, n_layers=4, width=128, heads=4, ff_width=256)
```

## Presets

Both presets use stateless embeddings, the delta rule and mode-matched surrogate gradients. The table lists the default training targets. Each target is shared across layers at that site.

| Site | Location | T4 mode / target | K4_budget mode / target |
|---|---|---|---|
| `E` | Embedding | signed 4 / 0.20 | SPoT 4 / 0.528 |
| `in` | Time-mixing input | signed 4 / 0.20 | SPoT 4 / 0.400 |
| `r`, `k` | Receptance and key | binary 4 / 0.20 | binary 4 / 0.20 |
| `v` | Value | signed 4 / 0.20 | SPoT 4 / 0.500 |
| `o` | Recurrence output | signed 4 / 0.20 | SPoT 4 / 0.412 |
| `f1` | Feed-forward input | signed 4 / 0.20 | SPoT 4 / 0.400 |
| `f2` | Feed-forward hidden activation | binary_sq 4 / 0.20 | PoT 5 / 0.359 |
| `D` | Readout input | signed 4 / 0.20 | SPoT 4 / 0.495 |

Power modes regularize the fraction of nonzero events (first threshold crossed). Count modes regularize the average number of threshold crossings divided by the step count. These are soft objectives. Realized rates and hardware costs depend on the data and model.

## Configuration and compatibility

- `rwkv7_config` returns fresh constructor arguments. Partial overrides retain the other preset targets. Direct model construction without a preset uses v1 defaults for unspecified sites.
- Rates must be finite numbers strictly between zero and one. Site names are case-sensitive. The optional `kap` site requires a decoupled spiking key in the LM. Inactive sites are rejected.
- `calibrate` and `calibrate_rows` retain the native v1 calibration rates of 0.40 for power modes and 0.20 for count modes, even on repeated calls. The per-site overrides apply to the training loss.
- Save the resolved constructor arguments alongside the checkpoint. Targets and codebooks are configuration, so a strict state-dict load checks tensor compatibility only. Reconstruct the same preset, shape and overrides before loading.
