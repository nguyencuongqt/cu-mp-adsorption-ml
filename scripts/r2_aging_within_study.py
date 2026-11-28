"""R2 analysis A4 (exploratory, post hoc; Reviewer 5).

Within-study evidence for the binary aging indicator. In each laboratory study that reports both a
virgin and an aged isotherm of the same polymer under the same conditions (adsorption system, pH,
temperature), each isotherm is fitted with a Freundlich line (log10 qe on log10 Ce) and the aged/virgin
ratio of qe is evaluated at the geometric midpoint of the overlapping Ce range. Comparisons within a
study remove between-laboratory differences in method and units, which the pooled models cannot.

Summary: study-level geometric mean of the pair ratios (one value per study), t-based 95% CI over
studies, number of studies and pairs with ratio > 1, Wilcoxon signed-rank test over study values,
and the same by aging method (pairs grouped by ``ageing_type``; descriptive only).
Pairs with < 3 points in either isotherm or without overlap of the Ce ranges use the ratio of the
geometric means at the nearest Ce and are flagged; a sensitivity summary excludes them.

Output: outputs/reports/r2_aging_within_study.csv (pairs), r2_aging_within_study_summary.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import CURVE_COL, GROUP_COL, REPORTS_DIR  # noqa: E402
from src.analysis.grouped_validation import load_data  # noqa: E402

CONDITION = ["ReT", "AdC", "pH", "Temp"]
# Conditions that are only in the series label: competing-ion concentration and particle size class.
# Pairs are formed only between curves whose label conditions agree (R2 audit: avoid pairing, e.g., virgin
# Pb(II) = 0.005 mmol/L with aged Pb(II) = 0.1 mmol/L, or 500-1000 um virgin with 250-500 um aged particles).
import re as _re


def label_condition(label: str) -> str:
    label = str(label)
    keys = []
    m = _re.search(r"Pb\(II\)\s*=\s*([\d.]+)", label)
    if m:
        keys.append(f"Pb={float(m.group(1))}")
    m = _re.search(r"(\d+)\s*(?:um|μm|µm)(?![\w–-])", label)
    sizeclass = _re.search(r"(?<![A-Za-z])P[PS]([ab])(?![A-Za-z])", label, flags=_re.I)
    if sizeclass:
        keys.append(f"sizeclass={sizeclass.group(1).lower()}")
    elif m:
        keys.append(f"size={m.group(1)}")
    return ";".join(keys)


def fit_curve(part: pd.DataFrame) -> dict:
    x, y = np.log10(part["Ce"].to_numpy(float)), np.log10(part["qe"].to_numpy(float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) >= 3 and np.ptp(x) > 0:
        b1, b0 = np.polyfit(x, y, 1)
    else:
        b1, b0 = np.nan, np.nan
    return {"n": len(x), "lo": x.min(), "hi": x.max(), "b0": b0, "b1": b1, "xm": x.mean(), "ym": y.mean()}


def summarise(pairs: pd.DataFrame, label: str) -> dict:
    s = pairs.groupby(GROUP_COL)["log10_ratio"].mean()
    k = len(s)
    out = {"subset": label, "n_studies": k, "n_pairs": len(pairs),
           "n_pairs_ratio_gt1": int((pairs["log10_ratio"] > 0).sum()),
           "n_studies_ratio_gt1": int((s > 0).sum())}
    if k >= 2:
        m, sd = s.mean(), s.std(ddof=1)
        t = stats.t.ppf(0.975, k - 1)
        out.update({"gm_ratio": 10 ** m, "ci95_low": 10 ** (m - t * sd / np.sqrt(k)),
                    "ci95_high": 10 ** (m + t * sd / np.sqrt(k)), "between_study_sd_log10": sd,
                    "min_study_ratio": 10 ** s.min(), "max_study_ratio": 10 ** s.max()})
        if k >= 5:
            w = stats.wilcoxon(s.to_numpy())
            out["wilcoxon_p"] = float(w.pvalue)
            out["sign_test_p"] = float(stats.binomtest(int((s > 0).sum()), k, 0.5).pvalue)
    elif k == 1:
        out.update({"gm_ratio": 10 ** s.iloc[0], "min_study_ratio": 10 ** s.iloc[0], "max_study_ratio": 10 ** s.iloc[0]})
    return out


def main() -> None:
    df = load_data("all")
    df = df[(df["Ce"] > 0) & (df["qe"] > 0)]
    curves = {cid: fit_curve(part) for cid, part in df.groupby(CURVE_COL)}
    meta = df.groupby(CURVE_COL).agg(**{GROUP_COL: (GROUP_COL, "first"), "AgS": ("AgS", "first"),
                                        "ageing_type": ("ageing_type", "first"), "series_label": ("series_label", "first"),
                                        **{c: (c, "first") for c in CONDITION}})
    meta["label_condition"] = meta["series_label"].map(label_condition)
    n_studies_both = meta.groupby(GROUP_COL)["AgS"].nunique().eq(2).sum()
    rows = []
    for (study, *cond), part in meta.groupby([GROUP_COL] + CONDITION + ["label_condition"], dropna=False):
        virgin = part[part["AgS"] == "Virgin"].index
        aged = part[part["AgS"] == "Aged"].index
        for v in virgin:
            for a in aged:
                cv, ca = curves[v], curves[a]
                lo, hi = max(cv["lo"], ca["lo"]), min(cv["hi"], ca["hi"])
                fitted = np.isfinite(cv["b1"]) and np.isfinite(ca["b1"])
                if fitted and hi >= lo:
                    x = (lo + hi) / 2
                    lr = (ca["b0"] + ca["b1"] * x) - (cv["b0"] + cv["b1"] * x)
                    method = "Freundlich, overlap midpoint"
                else:
                    lr = ca["ym"] - cv["ym"] - (0 if not fitted else 0)
                    x = (cv["xm"] + ca["xm"]) / 2
                    method = "geometric means (no overlap or < 3 points)"
                rows.append({GROUP_COL: study, **dict(zip(CONDITION + ["label_condition"], cond)), "virgin_curve": v, "aged_curve": a,
                             "aged_series": meta.loc[a, "series_label"], "ageing_type": meta.loc[a, "ageing_type"],
                             "n_virgin": cv["n"], "n_aged": ca["n"], "Ce_eval_mg_L": 10 ** x,
                             "overlap": bool(fitted and hi >= lo), "method": method,
                             "log10_ratio": lr, "ratio_aged_to_virgin": 10 ** lr})
    pairs = pd.DataFrame(rows)
    summary = [summarise(pairs, "all pairs"),
               summarise(pairs[pairs["overlap"]], "pairs with Freundlich fit and Ce overlap")]
    summary.append(summarise(pairs[pairs[GROUP_COL] != "Turner_2015"], "all pairs without Turner_2015 (natural river water)"))
    for t, part in pairs.groupby("ageing_type"):
        summary.append(summarise(part, f"aging method: {t}"))
    summary = pd.DataFrame(summary)
    summary.insert(0, "n_lab_studies_with_virgin_and_aged", n_studies_both)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(REPORTS_DIR / "r2_aging_within_study.csv", index=False)
    summary.to_csv(REPORTS_DIR / "r2_aging_within_study_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(f"Studies with virgin and aged isotherms: {n_studies_both}; studies with matched pairs: "
          f"{pairs[GROUP_COL].nunique()}; pairs: {len(pairs)}")
    print(pairs.groupby(GROUP_COL)["log10_ratio"].agg(["count", "mean"]).assign(gm=lambda d: 10 ** d["mean"]))
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
