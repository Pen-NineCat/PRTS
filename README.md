![PRTS — Polarity-Recurrent Temporal Spiking Architecture](assets/prts-banner.svg)

# Polarity-Recurrent Temporal Spiking Architecture (PRTSA)

Welcome to the PRTS repository.

PRTSA (Polarity-Recurrent Temporal Spiking Architecture) is a language model architecture built on the RWKV-8 backbone or newer. This project investigates its fusion capabilities in multimodal tasks, as well as how to efficiently perform deployment, training, and inference on compute servers and edge devices.

This repository contains the reference implementations of the PRTSA architecture components and their supporting modules. Study-specific experiment protocols, runs, diagnostics and result notes are kept in separate experiment repositories.

## Architectures

| Architecture | Code | Design notes | Status |
|---|---|---|---|
| PolarLIF / PTC-LIF | [`PolarLIF/`](PolarLIF/) | [lineage](docs/architecture/polarlif_variants.md), [v3](docs/architecture/polarlif_v3.md) | Working |
| PolarAttention | [`PolarAttention/`](PolarAttention/) | [v1](docs/architecture/polarattn.md), [v2](docs/architecture/polarattn_v2.md) | Working |
| PolarEncoder | [`PolarEncoder/`](PolarEncoder/) | [design](docs/architecture/polarenc.md) | Working |
| PolarRWKV-7 | [`PolarRWKV/`](PolarRWKV/) | [design](docs/architecture/polarrwkv7.md) | Working |

## Experiments

- [PolarRWKV](https://github.com/Pen-NineCat/PolarRWKV) — experiments for the PolarRWKV-7 architecture.

## Development

The current implementations live on the default branch. Fixed versions are identified by Git commits and tags; experiment repositories record the PRTS commit they used.

```powershell
uv sync --locked --offline --no-python-downloads
uv run --locked python -m unittest discover -s tests
```

## License

This repository is under [MIT](LICENSE.txt) license.

See the [THIRD_PARTY_NOTICE](THIRD_PARTY_NOTICE.txt) for the full license text and attributions.
