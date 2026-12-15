![PRTS — Polarity-Recurrent Temporal Spiking Architecture](assets/prts-banner.svg)

# Polarity-Recurrent Temporal Spiking Architecture (PRTSA)

Welcome to the PRTS repository.

PRTSA (Polarity-Recurrent Temporal Spiking Architecture) is a language model architecture built on the RWKV-8 backbone or newer. This project investigates its fusion capabilities in multimodal tasks, as well as how to efficiently perform deployment, training, and inference on compute servers and edge devices.

This repository contains the reference implementations of the PRTSA architecture components and their supporting modules. Study-specific experiment protocols, runs, diagnostics and result notes are kept in separate experiment repositories.

## Architectures

Each architecture keeps its versions as sibling directories. A version directory contains its model code and the numerical operators it uses; older versions are not modified when a new version is added.

| Architecture | Versions | Code | Design notes | Status |
|---|---|---|---|---|
| PolarLIF / PTC-LIF | v1, v2, v3 | [`PolarLIF/`](PolarLIF/) | [lineage](Docs/Architecture/polarlif_variants.md), [v3](Docs/Architecture/polarlif_v3.md) | Working |
| PolarAttention | v1, v2 | [`PolarAttention/`](PolarAttention/) | [v1](Docs/Architecture/polarattn.md), [v2](Docs/Architecture/polarattn_v2.md) | Working |
| PolarEncoder | v0 | [`PolarEncoder/`](PolarEncoder/) | [design](Docs/Architecture/polarenc.md) | Working |
| PolarRWKV | v7 | [`PolarRWKV/`](PolarRWKV/) | [design](Docs/Architecture/polarrwkv7.md) | Working |

[`Common/`](Common/) contains version-independent support modules that do not define model behavior.

## Experiments

- [PolarRWKV](https://github.com/Pen-NineCat/PolarRWKV) — experiments for the PolarRWKV-7 architecture.

## Development

Versioned implementations live on the default branch. Fixed whole-repository snapshots are identified by Git commits and tags; experiment repositories record the PRTS commit they used.

```powershell
uv sync --locked --offline --no-python-downloads
uv run --locked python -m unittest discover -s Tests
```

## License

This repository is under [MIT](LICENSE.txt) license.

See the [THIRD_PARTY_NOTICE](THIRD_PARTY_NOTICE.txt) for the full license text and attributions.
