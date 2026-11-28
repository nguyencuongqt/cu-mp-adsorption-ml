"""R2 analysis A3b (sensitivity, post hoc; Reviewer 1 comment 1, added 2026-11-25).

The model-free bound of r2_field_only_estimate.py uses the highest paired field record (Table S1).
Table S12 lists supporting field studies without paired Cu in water, some with higher Cu on MPs.
This script repeats the bound with (i) the highest study mean of the supporting records and
(ii) the highest single-site value (sediment MPs), for the three plastic fluxes and both global Ce.

Input:  data/si_table_s12_field_tier2.csv (source of Table S12)
Output: outputs/reports/r2_supporting_bound.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import GLOBAL_DISCHARGE_M3_YR, REPORTS_DIR  # noqa: E402
# Constants copied from src/analysis/global_flux_constrained.py (importing it needs matplotlib); checked below.
CE_WORLD_AVERAGE_MG_L = 1.4806218e-3
MP_FLUX_KT_YR = {"low": (6.1, ""), "central": (53.0, ""), "high": (500.0, "")}
_src = (ROOT / "src" / "analysis" / "global_flux_constrained.py").read_text(encoding="utf-8")
assert '"low": (6.1,' in _src and '"central": (53.0,' in _src and '"high": (500.0,' in _src

TIER2 = ROOT / "data" / "si_table_s12_field_tier2.csv"
CE_COMPILATION_MEDIAN_MG_L = 8.936170213e-3   # as in r2_field_only_estimate.csv


def main() -> None:
    t = pd.read_csv(TIER2, encoding="utf-8-sig")
    mean_col, max_col = "Cu on MPs (µg/g)", "Cu on MPs, max (µg/g)"
    means = pd.to_numeric(t[mean_col], errors="coerce")
    maxes = pd.to_numeric(t[max_col], errors="coerce")
    cases = {
        "max_supporting_study_mean": (float(means.max()), t.loc[means.idxmax(), "Reference"]),
        "max_supporting_single_site": (float(maxes.max()), t.loc[maxes.idxmax(), "Reference"]),
    }
    rows = []
    for ce_label, ce in (("world_average", CE_WORLD_AVERAGE_MG_L), ("compilation_median", CE_COMPILATION_MEDIAN_MG_L)):
        dissolved_kg = GLOBAL_DISCHARGE_M3_YR * ce / 1e3
        for case, (q_ug_g, ref) in cases.items():
            for flux_name, (flux_kt, _) in MP_FLUX_KT_YR.items():
                m_kg = flux_kt * 1e6 * q_ug_g * 1e-6   # kt -> kg, ug/g -> kg/kg
                rows.append({"case": case, "source": ref, "Ce_case": ce_label, "Ce_ug_L": ce * 1e3,
                             "q_ug_g": q_ug_g, "flux": flux_name, "MP_flux_kt_yr": flux_kt,
                             "M_kg_yr": m_kg, "dissolved_Cu_kg_yr": dissolved_kg,
                             "pct_of_dissolved": m_kg / dissolved_kg * 100})
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "r2_supporting_bound.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
