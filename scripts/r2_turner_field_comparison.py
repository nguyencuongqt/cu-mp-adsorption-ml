"""Field particles versus the river-water isotherm of Turner and Holmes (2015) (Text S3, §3.2.1).

Freundlich fit for beached PE pellets in filtered River Plym water (their Table 7):
q (ug/g) = KF * Ce(ug/L)^(1/n), KF = 0.0568, 1/n = 1.04; equilibrium Cu 1.8-11 ug/L.
Evaluated at the dissolved Cu of the field records of the main estimate between 5 and 21 ug/L
(Purwiyanto 2020 excluded, as in the main estimate) and compared with the measured Cu on the particles.
Records are unique (record = Ce, q pair within a study) in data/field_data.csv.

Output: outputs/reports/r2_turner_field_comparison.csv (added 2026-11-25; the numbers were stated in
Text S3 in R1/R2 but had no result file).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KF, INV_N = 0.0568, 1.04
CE_MIN_UG_L, CE_MAX_UG_L = 5.0, 21.0
EXCLUDED = {"Purwiyanto_2020"}


def main() -> None:
    f = pd.read_csv(ROOT / "data" / "field_data.csv")
    rec = f.drop_duplicates(subset=["study", "reference", "Ce", "real_qe"])[["study", "reference", "Ce", "real_qe"]]
    rec = rec[~rec["study"].isin(EXCLUDED)].copy()
    rec["Ce_ug_L"] = rec["Ce"] * 1e3
    rec["q_field_ug_g"] = rec["real_qe"] * 1e3
    sel = rec[(rec["Ce_ug_L"] >= CE_MIN_UG_L - 1e-9) & (rec["Ce_ug_L"] <= CE_MAX_UG_L + 1e-9)].copy()
    sel["q_turner_ug_g"] = KF * sel["Ce_ug_L"] ** INV_N
    sel["ratio_field_to_turner"] = sel["q_field_ug_g"] / sel["q_turner_ug_g"]
    sel["extrapolated_above_11_ug_L"] = sel["Ce_ug_L"] > 11.0
    sel = sel.sort_values("ratio_field_to_turner")
    out = ROOT / "outputs" / "reports" / "r2_turner_field_comparison.csv"
    sel.drop(columns=["Ce", "real_qe"]).to_csv(out, index=False)
    print(sel.drop(columns=["Ce", "real_qe"]).to_string(index=False))
    print(f"n = {len(sel)}; q_turner {sel.q_turner_ug_g.min():.2f}-{sel.q_turner_ug_g.max():.2f} ug/g; "
          f"q_field {sel.q_field_ug_g.min():.1f}-{sel.q_field_ug_g.max():.1f} ug/g; "
          f"ratio {sel.ratio_field_to_turner.min():.1f}-{sel.ratio_field_to_turner.max():.1f}")


if __name__ == "__main__":
    sys.exit(main())
