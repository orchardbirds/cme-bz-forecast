#!/usr/bin/env python3
"""
Batch-fetch 5-minute NASA OMNI (OMNI_HRO_5MIN) in-situ solar wind & magnetic
field time series via CDAWeb HAPI for all Wind (L1/Earth) ICMEs in HELIO4CAST
ICMECAT v2.3.

Each event is fetched over [icme_start_time - 6h, mo_end_time + 6h] and cached
as an individual CSV in data/omni_raw/<icmecat_id>.csv so runs are resumable.
"""

from __future__ import annotations

import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import requests

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
ICMECAT_PATH = ROOT / "data" / "HELIO4CAST_ICMECAT_v23.csv"
RAW_DIR = ROOT / "data" / "omni_raw"

HAPI_URL = "https://cdaweb.gsfc.nasa.gov/hapi/data"
DATASET_ID = "OMNI_HRO_5MIN"
# Must strictly match HAPI /info parameter order!
PARAMETERS = (
    "Timeshift,F,BX_GSE,BY_GSE,BZ_GSE,BY_GSM,BZ_GSM,"
    "RMS_SD_B,RMS_SD_fld_vec,flow_speed,Vx,Vy,Vz,"
    "proton_density,T,Pressure,Beta,Mach_num,SYM_H"
)
HEADER_COLS = ["Time"] + PARAMETERS.split(",")

PAD_BEFORE = timedelta(hours=6)
PAD_AFTER = timedelta(hours=6)


def parse_iso_utc(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def fmt_hapi_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_valid_cached(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with path.open("r", encoding="utf-8") as f:
            head = f.read(300)
        if "HAPI error" in head or '"status"' in head:
            return False
        return head.startswith("Time,")
    except OSError:
        return False


def fetch_one(event: Dict[str, str], session: requests.Session) -> Tuple[str, str, int]:
    eid = event["icmecat_id"].strip()
    out_path = RAW_DIR / f"{eid}.csv"
    if is_valid_cached(out_path):
        return (eid, "cached", 0)

    t_start = parse_iso_utc(event["icme_start_time"]) - PAD_BEFORE
    t_end = parse_iso_utc(event["mo_end_time"]) + PAD_AFTER

    params = {
        "id": DATASET_ID,
        "parameters": PARAMETERS,
        "time.min": fmt_hapi_utc(t_start),
        "time.max": fmt_hapi_utc(t_end),
    }

    last_err = ""
    for attempt in range(4):
        try:
            resp = session.get(HAPI_URL, params=params, timeout=45)
            if resp.status_code == 403:
                return (eid, "HTTP 403 (blocked)", 0)
            if resp.status_code == 200:
                text = resp.text
                if "HAPI error" in text[:400]:
                    return (eid, f"hapi_err: {text[:120].strip()}", 0)
                lines = [ln for ln in text.splitlines() if ln.strip()]
                if len(lines) < 5:
                    return (eid, f"too_short ({len(lines)} lines)", len(lines))
                tmp_path = out_path.with_suffix(".csv.tmp")
                with tmp_path.open("w", encoding="utf-8", newline="") as f:
                    f.write(",".join(HEADER_COLS) + "\n")
                    f.write("\n".join(lines) + "\n")
                tmp_path.replace(out_path)
                return (eid, "ok", len(lines))
            last_err = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            last_err = str(exc)
        time.sleep(1.5 * (2**attempt))

    return (eid, f"failed: {last_err}", 0)


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with ICMECAT_PATH.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["sc_insitu"].strip() == "Wind"]

    print(f"Found {len(rows)} Wind ICMEs in ICMECAT v2.3", flush=True)
    t0 = time.time()

    ok_count = 0
    cached_count = 0
    failed: List[Tuple[str, str]] = []

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
    session.mount("https://", adapter)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one, ev, session): ev["icmecat_id"] for ev in rows}
        done = 0
        for fut in as_completed(futs):
            eid, status, n_rows = fut.result()
            done += 1
            if status == "ok":
                ok_count += 1
            elif status == "cached":
                cached_count += 1
            else:
                failed.append((eid, status))
            if done % 50 == 0 or done == len(rows):
                elapsed = time.time() - t0
                print(
                    f"[{done:3d}/{len(rows)}] ok={ok_count} cached={cached_count} "
                    f"failed={len(failed)} ({elapsed:.1f}s)",
                    flush=True,
                )

    if failed:
        print("\nFailed events:")
        for eid, err in failed[:20]:
            print(f"  {eid}: {err}")
    print(f"\nDone in {time.time() - t0:.1f}s.")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
