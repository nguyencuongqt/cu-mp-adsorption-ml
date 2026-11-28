"""R2 analyses A2, A2b, A3, A4b (sensitivity, post hoc; Reviewer 1 comment 1, Reviewer 3 comment 3).

A2  Joint bootstrap of the global flux of MP-associated Cu, in which the laboratory model is NOT held fixed.
    Each iteration: (i) resample laboratory studies (cluster bootstrap) and refit the isotherm-form model;
    (ii) recompute the field-to-laboratory ratio R of every field record with that refitted model;
    (iii) resample field studies and take the geometric mean of the study-level R;
    (iv) draw the MP mass flux log-uniformly between the two microplastic scenarios (6.1 and 53 kt/yr);
    M_Cu = F_MP x qe_lab,b(PP/PE, Ce*) x R_b. Compared with the R1 version (qe_lab fixed; 8-150 kg/yr).
A2b Does R depend on the field Ce? Regression of study-level log10 R on log10 Ce (study means). A slope
    different from 0 means a concentration-dependent error that does not cancel when R is transferred
    from the field Ce (0.2-158 ug/L) to the global Ce (1.48 ug/L).
A3  Upper bound of M_Cu and its share of the dissolved Cu flux: upper end of the 95% prediction interval of
    R for a new river, the A2 97.5th percentile, an MP flux of 500 kt/yr (all plastic sizes) and Ce = 8.9 ug/L.
A4b Polymer composition of the global scenario: PE, PP, PE/PP 50:50 (R1) and the mean composition of the
    field records; R from the same model (fixed), so only the composition of the global scenario changes.

Output: outputs/reports/r2_joint_bootstrap.csv (one row per quantity), r2_joint_bootstrap_draws.csv,
        r2_ratio_vs_ce.csv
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

from config import GLOBAL_DISCHARGE_M3_YR, GROUP_COL, RANDOM_SEED, REPORTS_DIR  # noqa: E402
from src.analysis.faf_scaling import (PRIMARY_SUBSET, REFERENCE_MODEL, SUBSETS, load_field_studies,  # noqa: E402
                                      study_level, study_ratios, summarise_faf)
from src.analysis.global_flux_constrained import CE_WORLD_AVERAGE_MG_L, MP_FLUX_KT_YR  # noqa: E402
from src.analysis.global_monte_carlo import (GLOBAL_POLYMERS, GLOBAL_WEIGHTS, lab_curve,  # noqa: E402
                                             load_input_distributions, polymer_curves)
from src.analysis.grouped_validation import load_data  # noqa: E402

N_BOOT = 2000


def primary_records(records: list[dict]) -> list[dict]:
    drop = set(SUBSETS[PRIMARY_SUBSET] or [])
    return [r for r in records if r["study"] not in drop]


def qe_global(lab_df: pd.DataFrame, ce: float, polymers=GLOBAL_POLYMERS, weights=GLOBAL_WEIGHTS) -> float:
    curve = lab_curve(polymer_curves(REFERENCE_MODEL, lab_df, list(polymers)), list(polymers), list(weights))
    return float(curve(np.array([ce]))[0])


def study_r(lab_df: pd.DataFrame, records: list[dict]) -> pd.Series:
    return study_level(study_ratios(REFERENCE_MODEL, lab_df, records))


def gm(x) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(x, dtype=float)))))


def main() -> None:
    lab_df = load_data("all")
    records = primary_records(load_field_studies())
    _, cu, _ = load_input_distributions()
    ce_cases = {"world_average": CE_WORLD_AVERAGE_MG_L, "compilation_median": cu.median}
    low, central, high = (MP_FLUX_KT_YR[k][0] for k in ("low", "central", "high"))
    rng = np.random.default_rng(RANDOM_SEED)

    # ---- fixed laboratory model (R1 reproduction) ----
    r_fixed = study_r(lab_df, records)
    studies_field = r_fixed.index.to_numpy()
    k_field = len(r_fixed)
    q_fixed = {lab: qe_global(lab_df, ce) for lab, ce in ce_cases.items()}
    flux = np.exp(rng.uniform(np.log(low), np.log(central), N_BOOT))
    field_idx = rng.integers(0, k_field, size=(N_BOOT, k_field))
    gm_fixed = np.exp(np.log(r_fixed.to_numpy())[field_idx].mean(axis=1))

    # ---- A2: refit laboratory model in each iteration ----
    lab_studies = lab_df[GROUP_COL].unique()
    groups = {s: lab_df.index[lab_df[GROUP_COL] == s].to_numpy() for s in lab_studies}
    needed = {p for r in records for p in r["polymers"]} | set(GLOBAL_POLYMERS)
    draws = []
    for b in range(N_BOOT):
        pick = rng.choice(lab_studies, size=len(lab_studies), replace=True)
        boot_df = lab_df.loc[np.concatenate([groups[s] for s in pick])].reset_index(drop=True)
        if not needed.issubset(set(boot_df["ReT"])) or boot_df["AgS"].nunique() < 2 or "Mixed" not in set(boot_df["AdC"]):
            # a polymer, the aged level or the mixed system needed for the prediction is missing from the resample
            draws.append({"b": b, "skipped": True})
            continue
        r_b = study_r(boot_df, records).reindex(studies_field).to_numpy()
        gm_b = float(np.exp(np.log(r_b)[field_idx[b]].mean()))
        row = {"b": b, "skipped": False, "R_gm_all_field": gm(r_b), "R_gm_resampled": gm_b,
               "flux_kt_yr": flux[b]}
        for lab, ce in ce_cases.items():
            q_b = qe_global(boot_df, ce)
            row[f"qe_lab_ug_g_{lab}"] = q_b * 1e3
            row[f"qe_river_ug_g_{lab}"] = q_b * gm_b * 1e3
            row[f"M_kg_yr_joint_{lab}"] = flux[b] * q_b * gm_b * 1e3
            row[f"M_kg_yr_fixed_{lab}"] = flux[b] * q_fixed[lab] * gm_fixed[b] * 1e3
            # lab refitted, field studies NOT resampled: isolates the laboratory part of the uncertainty
            row[f"qe_river_ug_g_labonly_{lab}"] = q_b * gm(r_b) * 1e3
        draws.append(row)
    draws = pd.DataFrame(draws)
    n_skipped = int(draws["skipped"].sum())
    ok = draws[~draws["skipped"]]

    rows = []

    def add(quantity, value, **extra):
        rows.append({"quantity": quantity, "value": value, **extra})

    add("n_boot", N_BOOT)
    add("n_boot_skipped_missing_polymer", n_skipped)
    add("n_lab_studies", len(lab_studies))
    add("n_field_studies", k_field)
    add("R_gm_fixed_model", gm(r_fixed))
    for lab, ce in ce_cases.items():
        add(f"Ce_ug_L_{lab}", ce * 1e3)
        add(f"qe_lab_ug_g_fixed_{lab}", q_fixed[lab] * 1e3)
        add(f"qe_river_ug_g_fixed_{lab}", q_fixed[lab] * gm(r_fixed) * 1e3)
        for label in ("fixed", "joint"):
            col = f"M_kg_yr_{label}_{lab}"
            q = ok[col].quantile([0.025, 0.5, 0.975])
            add(f"M_kg_yr_{label}_{lab}_p2.5", q[0.025])
            add(f"M_kg_yr_{label}_{lab}_median", q[0.5])
            add(f"M_kg_yr_{label}_{lab}_p97.5", q[0.975])
            add(f"M_kg_yr_{label}_{lab}_width_ratio_p97.5_p2.5", q[0.975] / q[0.025])
        q = ok[f"qe_lab_ug_g_{lab}"].quantile([0.025, 0.5, 0.975])
        add(f"qe_lab_ug_g_boot_{lab}_p2.5", q[0.025]); add(f"qe_lab_ug_g_boot_{lab}_p97.5", q[0.975])
        add(f"qe_lab_ug_g_boot_{lab}_ratio_p97.5_p2.5", q[0.975] / q[0.025])
        q = ok[f"qe_river_ug_g_labonly_{lab}"].quantile([0.025, 0.5, 0.975])
        add(f"qe_river_ug_g_labonly_{lab}_p2.5", q[0.025]); add(f"qe_river_ug_g_labonly_{lab}_median", q[0.5])
        add(f"qe_river_ug_g_labonly_{lab}_p97.5", q[0.975])
        add(f"qe_river_ug_g_labonly_{lab}_ratio_p97.5_p2.5", q[0.975] / q[0.025])
        q = ok[f"qe_river_ug_g_{lab}"].quantile([0.025, 0.5, 0.975])
        add(f"qe_river_ug_g_joint_{lab}_p2.5", q[0.025]); add(f"qe_river_ug_g_joint_{lab}_p97.5", q[0.975])
        # correlation between lab level and R in the bootstrap (cancellation)
        add(f"corr_log_qe_lab_log_R_{lab}", float(np.corrcoef(np.log(ok[f"qe_lab_ug_g_{lab}"]),
                                                              np.log(ok["R_gm_all_field"]))[0, 1]))

    # ---- A2b: R against field Ce ----
    by_record = study_ratios(REFERENCE_MODEL, lab_df, records)
    s = by_record.assign(log_R=np.log10(by_record["faf"]), log_Ce=np.log10(by_record["Ce_mg_L"])) \
        .groupby("study")[["log_R", "log_Ce"]].mean()
    lr = stats.linregress(s["log_Ce"], s["log_R"])
    rec_lr = stats.linregress(np.log10(by_record["Ce_mg_L"]), np.log10(by_record["faf"]))
    rho, p_rho = stats.spearmanr(s["log_Ce"], s["log_R"])
    s.assign(R=10 ** s["log_R"], Ce_ug_L=10 ** s["log_Ce"] * 1e3).to_csv(REPORTS_DIR / "r2_ratio_vs_ce.csv")
    add("A2b_slope_logR_on_logCe_study_means", lr.slope, se=lr.stderr, p=lr.pvalue, n=len(s))
    add("A2b_slope_logR_on_logCe_records", rec_lr.slope, se=rec_lr.stderr, p=rec_lr.pvalue, n=len(by_record))
    add("A2b_spearman_rho_study_means", rho, p=p_rho, n=len(s))
    for lab, ce in ce_cases.items():
        r_trend = 10 ** (lr.intercept + lr.slope * np.log10(ce))
        add(f"A2b_R_from_Ce_trend_{lab}", r_trend)
        add(f"A2b_qe_river_ug_g_Ce_trend_{lab}", q_fixed[lab] * r_trend * 1e3,
            M_kg_yr_low_flux=low * q_fixed[lab] * r_trend * 1e3,
            M_kg_yr_central_flux=central * q_fixed[lab] * r_trend * 1e3)

    # ---- A3: upper bound ----
    summ = summarise_faf(r_fixed.to_numpy())
    r_pi_high = summ["new_site_pi95_high"]
    add("R_new_river_pi95_high", r_pi_high)
    add("R_gm_ci95_high", summ["gm_ci95_high"])
    for lab, ce in ce_cases.items():
        dissolved_kg = GLOBAL_DISCHARGE_M3_YR * ce / 1e3   # mg/L = g/m3 -> kg/yr
        add(f"dissolved_Cu_kg_yr_{lab}", dissolved_kg)
        m_ub = high * q_fixed[lab] * r_pi_high * 1e3
        add(f"A3_M_kg_yr_upper_Rpi_flux500_{lab}", m_ub, pct_of_dissolved=m_ub / dissolved_kg * 100)
        joint_hi = ok[f"qe_river_ug_g_{lab}"].quantile(0.975) / 1e3
        m_ub2 = high * joint_hi * 1e3
        add(f"A3_M_kg_yr_upper_jointp97.5_flux500_{lab}", m_ub2, pct_of_dissolved=m_ub2 / dissolved_kg * 100)
        m_ub3 = ok[f"M_kg_yr_joint_{lab}"].quantile(0.975)
        add(f"A3_M_kg_yr_joint_p97.5_{lab}", m_ub3, pct_of_dissolved=m_ub3 / dissolved_kg * 100)

    # ---- A4b: polymer composition of the global scenario ----
    comp = pd.DataFrame([{"polymer": p, "w": w / sum(r["weights"])} for r in records
                         for p, w in zip(r["polymers"], r["weights"])])
    comp_by_study = (comp.assign(study=[r["study"] for r in records for _ in r["polymers"]])
                     .groupby(["study", "polymer"])["w"].sum())
    # mean composition: average over records of each study, then over studies
    rec_comp = pd.DataFrame([{"study": r["study"], "record": i, "polymer": p, "w": w / sum(r["weights"])}
                             for i, r in enumerate(records) for p, w in zip(r["polymers"], r["weights"])])
    per_study = rec_comp.pivot_table(index=["study", "record"], columns="polymer", values="w", fill_value=0) \
        .groupby("study").mean()
    field_mean = per_study.mean()
    scenarios = {"PE": (["PE"], [1.0]), "PP": (["PP"], [1.0]), "PE/PP 50:50 (R1)": (["PP", "PE"], [0.5, 0.5]),
                 "field-record mean": (list(field_mean.index), list(field_mean.values))}
    for name, (pols, ws) in scenarios.items():
        for lab, ce in ce_cases.items():
            q = qe_global(lab_df, ce, pols, ws)
            add(f"A4b_qe_river_ug_g_{lab}_{name}", q * gm(r_fixed) * 1e3,
                composition="; ".join(f"{p} {w:.2f}" for p, w in zip(pols, ws)),
                M_kg_yr_low_flux=low * q * gm(r_fixed) * 1e3, M_kg_yr_central_flux=central * q * gm(r_fixed) * 1e3)
    del comp_by_study

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS_DIR / "r2_joint_bootstrap.csv", index=False)
    ok.to_csv(REPORTS_DIR / "r2_joint_bootstrap_draws.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
