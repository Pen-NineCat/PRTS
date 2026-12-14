# Architecture implementations

This directory collects design notes for the architecture packages in this repository. The documents are copied from the original research workspace; some links may point to experiment documents kept in separate repositories.

| Architecture | Code | Design notes |
|---|---|---|
| PolarLIF / PTC-LIF | [`ptc_lif/`](../../ptc_lif) | [variant lineage](polarlif_variants.md), [v3 design](polarlif_v3.md) |
| PolarAttention | [`polarattn/`](../../polarattn) | [v1 design](polarattn.md), [v2 design](polarattn_v2.md) |
| PolarEncoder | [`polarenc/`](../../polarenc) | [PolarEnc design](polarenc.md) |
| PolarRWKV-7 | [`polarrwkv/`](../../polarrwkv) | [PolarRWKV-7 design](polarrwkv7.md) |

Study-specific experiment protocols, diagnostics and result notes live in the corresponding experiment repositories; the architecture packages retain the reference modules they depend on.
