# Running RD-Agent on macOS (Apple Silicon / Intel)

This guide covers running RD-Agent's `fin_factor` (quant factor mining) scenario
on macOS **without Docker or conda**, using `uv venv` and pre-generated Qlib data.

Tested on: macOS 15 (Sequoia), M-series Apple Silicon, Python 3.11.

---

## Prerequisites

```bash
# 1. Install homebrew packages
brew install coreutils   # provides gtimeout (macOS has no built-in timeout)

# 2. Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Setup

### 1. Create three venvs

RD-Agent needs **three** isolated Python environments on macOS:

| venv | Purpose | Key packages |
|------|---------|-------------|
| `rdagent-env` | RD-Agent main process | `rdagent`, `litellm`, `prefect`, `mlflow` |
| `qlib-env` | Factor code execution | `pyqlib`, `lightgbm`, `catboost`, `xgboost`, `tables` |
| `.venv` | General utilities | `pandas`, `h5py` |

```bash
git clone https://github.com/<your-fork>/RD-Agent.git
cd RD-Agent

# Main env
uv venv rdagent-env --python 3.11
source rdagent-env/bin/activate
uv pip install -e .

# Qlib env (for factor code execution)
uv venv qlib-env --python 3.11
source qlib-env/bin/activate
uv pip install pyqlib lightgbm catboost xgboost tables

deactivate
```

### 2. Configure environment

Create `.env` in the repo root:

```bash
# LLM backend (example: MiniMax)
LITELLM_API_KEY=your-api-key
LITELLM_BASE_URL=https://api.minimaxi.com/v1
LITELLM_MODEL=openai/MiniMax-M3

# Point factor code executor to qlib-env
FACTOR_CoSTEER_PYTHON_BIN=$(pwd)/qlib-env/bin/python

# Use venv instead of conda
VIRTUAL_ENV=$(pwd)/rdagent-env

# Handle reasoning models that emit <think> tags
REASONING_THINK_RM=true

# MLflow file store
MLFLOW_ALLOW_FILE_STORE=true
```

### 3. Pre-generate Qlib data (skip Docker)

The original RD-Agent generates `daily_pv_all.h5` via Docker. On macOS, you can
generate it locally with a Qlib install:

```python
# generate_qlib_data.py
import qlib
import pandas as pd
from pathlib import Path

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
D = qlib.data.D

# Use CSI300 constituents (690 stocks) — full A-share is too slow on macOS
df = D.features(
    instruments="all",
    fields=["$open", "$high", "$low", "$close", "$volume", "$factor"],
    start_time="2010-01-01",
    end_time="2025-01-01",
)

# Format: multi-index (instrument, datetime)
df.index.names = ["instrument", "datetime"]
template_dir = Path("rdagent/scenarios/qlib/experiment/factor_data_template")
df.to_hdf(template_dir / "daily_pv_all.h5", key="data")
```

Place the generated `daily_pv_all.h5` and `daily_pv_debug.h5` in:
```
rdagent/scenarios/qlib/experiment/factor_data_template/
```

The patched code will automatically skip Docker when these files exist.

### 4. Run

```bash
source rdagent-env/bin/activate
rdagent fin_factor --loop-n 1
```

---

## Patches Applied (macos-support branch)

| # | File | Problem | Fix |
|---|------|---------|-----|
| 1 | `utils/env.py` | `CondaConf` hard-requires conda CLI | Detect `VIRTUAL_ENV` and use venv bin path |
| 2 | `utils/env.py` | macOS PATH missing `/opt/homebrew/bin` | Add homebrew paths to LocalEnv PATH |
| 3 | `scenarios/qlib/experiment/utils.py` | `generate_data_folder_from_qlib()` always runs Docker | Skip if h5 files already present |
| 4 | `oai/backend/litellm.py` | No embedding API fallback | Try API first, fall back to local hash embedding |
| 5 | `components/agent/base.py` | Hard import of `MCPServerStreamableHTTP` | Try/except with graceful degradation |

All patches are backward-compatible: they activate only when the original
approach fails (no conda → use venv, no Docker → use existing h5, no embedding
API → use hash fallback).

---

## Known Limitations

- **CSI300 data only**: Full A-share (4800+ stocks) data generation via Qlib's
  `D.features()` can timeout on macOS due to joblib multiprocessing issues.
- **No GPU**: Model training uses CPU (slower but functional).
- **Reasoning models**: Models that emit `<think>...</think>` tags need
  `REASONING_THINK_RM=true` in `.env`.

## Related Issues

- [#1227](https://github.com/microsoft/RD-Agent/issues/1227) — macOS support request
- [#949](https://github.com/microsoft/RD-Agent/issues/949) — daily_pv_all.h5 not generated (Docker)
- [#1276](https://github.com/microsoft/RD-Agent/issues/1276) — timeout/qrun failure
- [PR #1261](https://github.com/microsoft/RD-Agent/pull/1261) — macOS data science scenario support
