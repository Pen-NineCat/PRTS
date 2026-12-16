![PRTS — Polarity-Recurrent Temporal Spiking Architecture](assets/prts-banner.svg)

# Polarity-Recurrent Temporal Spiking Architecture (PRTSA)

Welcome to the PRTS repository.

PRTSA (Polarity-Recurrent Temporal Spiking Architecture) is a language model architecture built on the RWKV-8 backbone or newer. This project investigates its fusion capabilities in multimodal tasks, as well as how to efficiently perform deployment, training, and inference on compute servers and edge devices.

This repository contains the reference implementations of the PRTSA architecture components and their supporting modules. Study-specific experiment protocols, runs, diagnostics and result notes are kept in separate experiment repositories.

## Architectures

Each architecture keeps its versions as sibling directories. A new version can reuse frozen operators from an earlier version. Earlier versions remain unchanged.

### PolarLIF (PTC-LIF)

- Description: Polarity-dependent time-constant leaky integrate-and-fire neuron.
- Experiment Repository: —
- Code: [`PolarLIF/`](PolarLIF/)
- v1
  - Version Description: Baseline PTC-LIF neuron with shared, event, and polarity-dependent decay variants.
  - Status: Working
- v2
  - Version Description: Persistent dual-time-constant polarity-dependent LIF.
  - Status: Working
- v3
  - Version Description: Full-support unit-area surrogate gradients with reset-free continuous-state LIF.
  - Status: Working

### PolarAttention

- Description: Ternary and softmax-free attention.
- Experiment Repository: —
- Code: [`PolarAttention/`](PolarAttention/)
- v1
  - Version Description: Initial ternary attention and weight-mapping implementation.
  - Status: Working
- v2
  - Version Description: Scale-invariant signed sparse attention operator.
  - Status: Working

### PolarEncoder

- Description: Stateless multi-step ternary embedding encoder.
- Experiment Repository: —
- Code: [`PolarEncoder/`](PolarEncoder/)
- v0
  - Version Description: PolarEncoder operators and classification backbone.
  - Status: Working

### PolarRWKV

- Description: Spiking polarity-aware RWKV architecture built on the generalized Delta-Rule 2D matrix state.
- Experiment Repository: [PolarRWKV](https://github.com/Pen-NineCat/PolarRWKV)
- Code: [`PolarRWKV/`](PolarRWKV/)
- [v1](PolarRWKV/v1) - **Experimental baseline**
  - Version Description: PolarRWKV-7 implementation with generalized Delta-Rule state, spiking quantization, and chunkwise WY recurrence.
  - Status: Archived
- [v2](PolarRWKV/v2/) - **Experimental baseline**
  - Version Description: Adds the [T4 and K4_budget presets](Docs/Architecture/polarrwkv7_v2.md) with configurable firing-rate targets at each quantization site.
  - Status: Working

[`Common/`](Common/) contains version-independent support modules that do not define model behavior.

## Development

Versioned implementations live on the default branch. Fixed whole-repository snapshots are identified by Git commits and tags; experiment repositories record the PRTS commit they used.

```powershell
uv sync --locked --offline --no-python-downloads
uv run --locked python -m unittest discover -s Tests
```

## License

This repository is under [Apache-2.0](LICENSE.txt) license.

See the [THIRD_PARTY_NOTICE](THIRD_PARTY_NOTICE.txt) for the full license text and attributions.
