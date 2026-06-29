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

> **Homebrew in a non-standard location?** RD-Agent's patched `LocalEnv`
> auto-adds `/opt/homebrew/bin` (Apple Silicon) and `/usr/local/bin`
> (Intel) to `PATH`, but only the actual one of those will exist on your
> machine. If you installed Homebrew to a custom prefix, symlink the bins
> into one of those locations, or set `PATH` in `.env`:
>
> ```bash
> # .env
> PATH=/your/custom/brew/bin:$PATH
> ```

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
# LLM backend (example: MiniMax).
# These names match `LiteLLMSettings` (env_prefix="LITELLM_") so the values
# actually take effect. The shorter names like LITELLM_API_KEY /
# LITELLM_BASE_URL / LITELLM_MODEL are silently ignored.
LITELLM_OPENAI_API_KEY=***
LITELLM_OPENAI_API_BASE=https://api.minimaxi.com/v1
LITELLM_CHAT_MODEL=openai/MiniMax-M3

# Point factor code executor to qlib-env
FACTOR_CoSTEER_PYTHON_BIN=$(pwd)/qlib-env/bin/python

# Use venv instead of conda
VIRTUAL_ENV=$(pwd)/rdagent-env

# Handle reasoning models that emit <think> tags
REASONING_THINK_RM=true

# MLflow file store
MLFLOW_ALLOW_FILE_STORE=true

# Run model training inside the current venv (no Docker / no conda).
# Required on macOS where neither is readily available. Without this,
# RD-Agent will try to start a Docker container and fail.
MODEL_CoSTEER_ENV_TYPE=local
```

### 3. Pre-generate Qlib data (skip Docker)

The original RD-Agent generates `daily_pv_all.h5` via Docker. This fork ships
`generate_local.py`, a Docker-free equivalent that handles three macOS-specific
issues automatically:

1. Downloads qlib A-share data from the qlib release page if
   `~/.qlib/qlib_data/cn_data` is missing.
2. Forces `joblib_backend="threading"` to avoid macOS spawn/pickle crashes
   when child processes re-initialise qlib.
3. Streams instruments in batches (`QLIB_BATCH_SIZE`, default 500) so peak
   memory stays manageable.

```bash
# Use the same qlib-env you created above
source qlib-env/bin/activate
cd rdagent/scenarios/qlib/experiment/factor_data_template
python generate_local.py              # full A-share (~1 h on M-series)
python generate_local.py --market csi300  # ~10 s, useful for first run
deactivate
```

Useful env overrides:

| Variable | Default | Purpose |
|----------|---------|---------|
| `QLIB_PROVIDER_URI` | `~/.qlib/qlib_data/cn_data` | Where to read qlib data from |
| `QLIB_REGION` | `cn` | qlib region |
| `QLIB_BATCH_SIZE` | `500` | Instruments per batch (lower if OOM) |

The script writes `daily_pv_all.h5` and `daily_pv_debug.h5` into the current
directory. Commit them (or symlink) into `factor_data_template/` so RD-Agent
finds them at runtime — the patched code in
`scenarios/qlib/experiment/utils.py` skips Docker generation when both files
are present.

```bash
ls rdagent/scenarios/qlib/experiment/factor_data_template/
# daily_pv_all.h5  daily_pv_debug.h5  generate.py  generate_local.py  ...
```

If you'd rather let RD-Agent auto-generate the files on first run, skip this
step — `generate_data_folder_from_qlib()` will detect Docker absence and fall
back to `generate_local.py` automatically. The first `rdagent fin_factor`
run will then spend most of its time generating data; subsequent runs reuse
the files.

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
| 2 | `utils/env.py` | macOS PATH missing `/opt/homebrew/bin` | Add homebrew paths to `LocalEnv` PATH |
| 3 | `scenarios/qlib/experiment/utils.py` | `generate_data_folder_from_qlib()` always runs Docker | Try Docker first, fall back to local `generate_local.py` |
| 4 | `scenarios/qlib/experiment/workspace.py` | `QlibFBWorkspace.execute()` only knows `docker` / `conda` | Add `local` env_type — runs `qrun` directly in the current venv |
| 5 | `components/coder/model_coder/conf.py` | `ModelCoSTEERSettings.env_type` only accepts `docker` / `conda` | Accept `local`; wire `get_model_env()` to `LocalEnv` |
| 6 | `oai/backend/litellm.py` | No embedding API fallback | Try API first, fall back to local hash embedding |
| 7 | `components/agent/base.py` | Hard import of `MCPServerStreamableHTTP` | Try/except with graceful degradation |
| 8 | `oai/backend/litellm.py` + `llm_conf.py` | Single LLM provider — no failover | Add LiteLLM Router via `LITELLM_ROUTER_CONFIG` (YAML, litellm-Proxy format) |
| 9 | `factor_data_template/generate_local.py` | (new file) Docker-free `daily_pv_all.h5` generator | Forces threading backend, auto-downloads qlib data, batches by instrument |
| 10 | `oai/backend/litellm.py` | Router config was JSON env var | Refactored to standard litellm Proxy `config.yaml` format |

All patches are backward-compatible: they activate only when the original
approach fails (no conda → use venv, no Docker → use existing h5, no embedding
API → use hash fallback, no Docker for `qrun` → use `env_type=local`).

---

## Multi-Provider Fallback (LiteLLM Router)

RD-Agent normally uses a single LLM provider. If you want automatic failover
when a provider hits rate limits (429), runs out of quota, or times out,
configure the LiteLLM Router via a YAML file:

```yaml
# llm_router.yaml — same format as litellm Proxy's config.yaml
model_list:
  - model_name: primary
    litellm_params:
      model: openai/glm-4.5
      api_key: your-zai-key
      api_base: https://open.bigmodel.cn/api/paas/v4
  - model_name: backup
    litellm_params:
      model: openai/MiniMax-M3
      api_key: your-mm-key
      api_base: https://api.minimaxi.com/v1

router_settings:
  fallbacks:
    - primary: [backup]
  num_retries: 2
  cooldown_time: 60
```

```bash
# .env
LITELLM_ROUTER_CONFIG=llm_router.yaml
```

When GLM returns 429/timeout, the Router automatically:
1. Retries GLM up to `num_retries` times
2. Falls over to MiniMax
3. Cools down the GLM deployment for `cooldown_time` seconds

The YAML format is identical to litellm Proxy's config.yaml, so the same
file can also start a standalone proxy server: `litellm --config llm_router.yaml`

Without `LITELLM_ROUTER_CONFIG`, the system uses the original single-model
`litellm.completion()` with zero behavior change.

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
