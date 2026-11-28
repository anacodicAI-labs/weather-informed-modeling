"""Reviewer response: (a) positive-class share of the >50% classification target in each
test window, (b) wind-plus-solar fraction of the renewable target.

(a) uses the per-country test windows in results/paper/reviewer_test_windows.csv, which are the
trailing 20% of each country-period after the energy/weather join, so the test hours match the
paper's evaluation. (b) uses the same renewable definition as reviewer_decomposition.py: the sum
of the Energy-Charts renewable source columns plus half of waste.

Input: Energy-Charts files written by scripts/fetch_era_energy_inputs.py
(data/energy_targets_source_by_era/weather_energy_merged_<code>_<era>.csv).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SHARE = "Renewable_share_of_load"
CORE = ["Wind_onshore", "Wind_offshore", "Solar", "Biomass", "Hydro_Run-of-River",
        "Hydro_water_reservoir", "Geothermal", "Other_renewables"]
VRE = ["Wind_onshore", "Wind_offshore", "Solar"]

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--energy-dir", default=str(REPO / "data" / "energy_targets_source_by_era"))
ap.add_argument("--windows", default=str(REPO / "results" / "paper" / "reviewer_test_windows.csv"))
ap.add_argument("--out-class", default=str(REPO / "results" / "paper" / "reviewer_positive_class_share.csv"))
ap.add_argument("--out-vre", default=str(REPO / "results" / "paper" / "reviewer_vre_fraction.csv"))
args = ap.parse_args()

ERA_SPAN = {"pre": ("2016-01-01", "2019-12-31 23:00"), "post": ("2022-01-01", "2026-04-30 23:00")}

windows = pd.read_csv(args.windows)
class_rows = []
vre_rows = []
for _, w in windows.iterrows():
    era, code = w["era"], w["code"]
    # Two layouts are supported: the flat one written by fetch_era_energy_inputs.py
    # (<dir>/weather_energy_merged_<code>_<era>.csv) and the era-subdirectory layout
    # used by the original pipeline (<dir>/<era>/weather_energy_merged_<code>.csv).
    candidates = [
        Path(args.energy_dir) / f"weather_energy_merged_{code}_{era}.csv",
        Path(args.energy_dir) / era / f"weather_energy_merged_{code}.csv",
    ]
    path = next((c for c in candidates if c.exists()), None)
    if path is None:
        print(f"[missing] {code} {era}: tried " + ", ".join(str(c) for c in candidates))
        continue
    e = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    if e.index.tz is None:
        e.index = e.index.tz_localize("UTC")
    else:
        e.index = e.index.tz_convert("UTC")

    # (a) share of test hours with Y_t > 50
    start = pd.Timestamp(w["start"], tz="UTC")
    end = pd.Timestamp(w["end"], tz="UTC") + pd.Timedelta(hours=23)
    y = e.loc[start:end, SHARE].dropna()
    positive = int((y > 50).sum())
    class_rows.append({
        "era": era,
        "code": code,
        "test_start": w["start"],
        "test_end": w["end"],
        "test_hours": len(y),
        "positive_hours": positive,
        "positive_share": positive / len(y) if len(y) else np.nan,
        "single_class": bool(positive == 0 or positive == len(y)),
    })

    # (b) wind + solar as a fraction of renewable generation, whole era
    lo, hi = ERA_SPAN[era]
    d = e.loc[pd.Timestamp(lo, tz="UTC"):pd.Timestamp(hi, tz="UTC")]
    total_renewable = 0.0
    for c in CORE:
        if c in d:
            total_renewable = total_renewable + d[c].fillna(0)
    if "Waste" in d:
        total_renewable = total_renewable + 0.5 * d["Waste"].fillna(0)
    vre = 0.0
    for c in VRE:
        if c in d:
            vre = vre + d[c].fillna(0)
    total_sum = float(np.sum(total_renewable))
    vre_rows.append({
        "era": era,
        "code": code,
        "hours": len(d),
        "vre_fraction": float(np.sum(vre)) / total_sum if total_sum > 0 else np.nan,
    })

class_df = pd.DataFrame(class_rows).sort_values(["era", "code"])
vre_df = pd.DataFrame(vre_rows).sort_values(["era", "code"])
class_df.to_csv(args.out_class, index=False)
vre_df.to_csv(args.out_vre, index=False)

for era in ("pre", "post"):
    c = class_df[class_df.era == era]
    v = vre_df[vre_df.era == era]
    print(f"{era}: positive share median {c.positive_share.median():.3f} "
          f"(range {c.positive_share.min():.3f}-{c.positive_share.max():.3f}), "
          f"single-class {list(c[c.single_class].code)}")
    print(f"{era}: VRE fraction median {v.vre_fraction.median():.3f} "
          f"(range {v.vre_fraction.min():.3f}-{v.vre_fraction.max():.3f})")
