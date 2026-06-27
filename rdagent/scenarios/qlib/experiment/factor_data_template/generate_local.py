"""Local (Docker-free) generation of daily_pv_all.h5 and daily_pv_debug.h5.

This script is the macOS / Docker-free alternative to ``generate.py``.
It addresses three issues that arise when running outside the original
Docker container:

1. **qlib data download** — automatically downloads CN daily data from
   the qlib release page if ``~/.qlib/qlib_data/cn_data`` is missing.

2. **macOS multiprocessing crash** — qlib uses joblib for parallel data
   loading.  On macOS the default *spawn* start-method breaks because
   child processes cannot re-initialise the qlib runtime after pickle.
   We force ``joblib_backend="threading"`` which is safe here: the
   workload is disk-IO bound (reading ``.bin`` files), so the GIL does
   not bottleneck throughput.

3. **Memory** — pulling 3 800+ stocks × 3 000 days in one shot can
   exceed available RAM.  We load data in instrument batches and
   concatenate.

Usage::

    # full A-share (default)
    python generate_local.py

    # CSI300 only (faster, ~10 s on Apple Silicon)
    python generate_local.py --market csi300

Environment variables
---------------------
QLIB_PROVIDER_URI   default: ~/.qlib/qlib_data/cn_data
QLIB_REGION         default: cn
QLIB_BATCH_SIZE     instruments per batch, default 500
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# ── 1. Configure qlib BEFORE importing qlib.data ───────────────────────────
#     Force threading backend to avoid macOS spawn/pickle crash.
import qlib
from qlib.config import C

C.joblib_backend = "threading"

provider_uri = os.environ.get("QLIB_PROVIDER_URI", "~/.qlib/qlib_data/cn_data")
region = os.environ.get("QLIB_REGION", "cn")

# ── 2. Download qlib data if missing ───────────────────────────────────────
data_path = Path(provider_uri).expanduser()
if not (data_path / "calendars" / "day.txt").exists():
    print(f"[generate_local] qlib data not found at {data_path}, downloading...")
    from qlib.tests.data import GetData

    GetData().qlib_data(
        target_dir=str(data_path),
        region=region,
        interval="1d",
        delete_old=False,
    )
    print("[generate_local] Download complete.")

qlib.init(provider_uri=str(data_path), region=region)

# ── 3. Generate h5 files ───────────────────────────────────────────────────
from qlib.data import D  # noqa: E402

FIELDS = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
BATCH_SIZE = int(os.environ.get("QLIB_BATCH_SIZE", "500"))


def _load_in_batches(instruments_arg, fields, start_time=None, end_time=None):
    """Load D.features in batches to limit peak memory.

    Accepts either a market name (str), an Instruments dict from
    D.instruments(), or a plain list of instrument codes.
    """
    import pandas as pd

    # Normalize instruments_arg to a list of codes
    if isinstance(instruments_arg, str):
        inst_dict = D.instruments(market=instruments_arg)
        inst_list = D.list_instruments(inst_dict, as_list=True)
    elif isinstance(instruments_arg, dict):
        inst_list = D.list_instruments(instruments_arg, as_list=True)
    elif isinstance(instruments_arg, list):
        inst_list = instruments_arg
    else:
        inst_list = D.list_instruments(instruments_arg, as_list=True)

    print(f"[generate_local] {len(inst_list)} instruments resolved.")

    chunks = []
    total = len(inst_list)
    for i in range(0, total, BATCH_SIZE):
        batch = inst_list[i : i + BATCH_SIZE]
        kw = {}
        if start_time:
            kw["start_time"] = start_time
        if end_time:
            kw["end_time"] = end_time
        df = D.features(batch, fields, freq="day", **kw)
        chunks.append(df)
        print(f"  [{min(i + BATCH_SIZE, total)}/{total}] loaded {len(df):,} rows")
    result = pd.concat(chunks).sort_index()
    return result


def main():
    market = "all"
    if "--market" in sys.argv:
        idx = sys.argv.index("--market")
        market = sys.argv[idx + 1]

    # ── daily_pv_all.h5 ──
    print(f"[generate_local] Generating daily_pv_all.h5 (market={market})...")
    data = _load_in_batches(market, FIELDS)
    # Match original format: multi-index (instrument, datetime)
    data = data.swaplevel().sort_index()
    if "2008-12-29" in data.index.get_level_values("datetime"):
        data = data.loc["2008-12-29":]
    data.to_hdf("./daily_pv_all.h5", key="data")
    print(f"[generate_local] daily_pv_all.h5 saved: {data.shape}")

    # ── daily_pv_debug.h5 ──
    print("[generate_local] Generating daily_pv_debug.h5 (100 instruments, 2018-2019)...")
    debug_insts = (
        data.reset_index()["instrument"].unique()[:100].tolist()
    )
    data_debug = _load_in_batches(
        debug_insts, FIELDS, start_time="2018-01-01", end_time="2019-12-31"
    )
    data_debug = data_debug.swaplevel().sort_index()
    data_debug.to_hdf("./daily_pv_debug.h5", key="data")
    print(f"[generate_local] daily_pv_debug.h5 saved: {data_debug.shape}")

    print("[generate_local] Done!")


if __name__ == "__main__":
    main()
