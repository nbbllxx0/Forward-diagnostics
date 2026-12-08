# Forward diagnostics in agent-guided inverse design

Companion code, physics solvers, independent checks, and deterministic replay records for:

> **When forward diagnostics help language agents hand off verified inverse designs**  
> Shaoliang Yang and Jun Wang, Department of Mechanical Engineering, Santa Clara University  
> Preprint: [arXiv:2612.08265](https://arxiv.org/abs/2612.08265) · DOI: [`10.48550/arXiv.2612.08265`](https://doi.org/10.48550/arXiv.2612.08265)

## Licenses

- **Software (`inverse_repair/`, `heldout/`, `analysis/`, `tools/`):** MIT License (see [`LICENSE`](LICENSE)).
- **Author-generated data records (`data/`):** Creative Commons Attribution 4.0 International (CC BY 4.0; see [`DATA_LICENSE`](DATA_LICENSE)).

## What this repository contains

The study evaluates whether showing forward-solver diagnostics to a language agent improves verified inverse-design delivery under matched end-to-end wall-clock deadlines across **60 held-out targets** (20 airfoils, 20 periodic rib cells, 20 four-bar linkages) and **six configurations from three providers**:

- **OpenAI:** GPT-6.1-Sol (live matched comparison; high effort) and GPT-6-Astra (reconstructed; medium effort)
- **Anthropic:** Claude Opus 5.5 (reconstructed; high effort) and Claude Sonnet 5.5 (reconstructed; high effort)
- **Google:** Gemini 4 Hydrogen (reconstructed; medium effort) and Gemini 4 Neon (reconstructed; low effort)

All comparisons in the manuscript can be reproduced **deterministically with zero model API calls** from the released recorded decisions, physics solvers, and independent checks.

## Layout

| Path | Contents |
|---|---|
| `inverse_repair/` | Forward solvers (Hess-Smith potential-flow panels, 52×52 periodic rib-cell raster, closed-form four-bar kinematics), independent checks (256/384-panel vortex sheet, 24/42-element fitted mesh, full-cycle vector-loop operability), shared numerical repair controller, learned action selector, frozen surrogate/inverse initializers, and decision-record schema (`packet.py`). |
| `heldout/` | Held-out target generation, fixture validation, paired evaluation harness, and scoring (`score.py`). |
| `reference/` | NACA 0012 aerodynamic validation reference tables (`n0012*.dat`). |
| `study.toml` | Registered benchmark tolerances, caps, and domain settings. |
| `data/live_baseline/` | Public live-comparison records (`targets.jsonl`, `witnesses.jsonl`, `starts.jsonl`, `decisions.jsonl`, `handoffs.jsonl`, `ledger.jsonl`, `scores.json`, `replay.jsonl`, `discordance.jsonl`, `manifest.json`) and pilot cost calibration (`results/`). |
| `data/multi_model/` | Six-configuration summary tables (`multi_model_summary.json`, `multi_model_summary.csv`) and compressed archive of all recorded per-target episode JSONs (`episodes.tar.gz`). |
| `data/replays/` | Deterministic replay outputs backing all main and supplementary tables and sensitivity curves (reply-charge, cap-scaling, start-retention, abstention, rib-cell resolution, and runtime crossover). |
| `data/traced_airfoil_requests/` | Exact serialized Decision-1 prompt pair (`decision_1_aware.json`, `decision_1_masked.json`) for the traced airfoil brief. |
| `analysis/` | Zero-API-call replay scripts (`six_model_replay.py`, `worked_case_replay.py`, `revision_analyses_pass1.py`, `revision_analyses_pass2.py`). |
| `tools/` | Helper script (`unpack_episodes.py`) to unpack `data/multi_model/episodes.tar.gz`. |
| `figures/` | Rendered publication PDFs of the manuscript figures (`Fig1.pdf`–`Fig10.pdf`) and graphical abstract. *(Diagram/flowchart generation scripts are intentionally not distributed in this repository.)* |
| `MANIFEST.json` | File inventory with SHA-256 digests and sizes. |

## Installation

Python 3.11+ is recommended:

```bash
python -m pip install -r requirements.txt
```

## Reproducing the reported replays (zero LLM calls)

1. Unpack the recorded multi-model episode logs:

```bash
python tools/unpack_episodes.py
```

2. Run the unified six-configuration replay (reproduces reply-charge, cap-scaling, solver-runtime crossover, abstention, family-yield, and verify-and-retain tables in `data/replays/`):

```bash
python analysis/six_model_replay.py
```

3. Run the worked-case and live start-retention replay (reproduces the `19 vs 19` live start-retention tie, the rib-cell 52×52 probe/resolution forensics, and the four-bar linkage recovery checks):

```bash
python analysis/worked_case_replay.py
```

A fresh live replication requires provider access at the specified reasoning settings; providers may serve different model versions over time under the same model names.
