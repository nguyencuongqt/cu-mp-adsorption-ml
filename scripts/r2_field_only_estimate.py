"""R2 analysis A1 (sensitivity, post hoc; Reviewer 1 comment 1).

Question: how much does the global Cu loading on riverine microplastics (2.0 ug/g in R1, from
qe_lab(PP/PE, Ce) x R) depend on extrapolating the laboratory model below the laboratory Ce range?

The field records already lie at river concentrations. This script estimates the Cu loading on
river MPs at the two global Ce values directly from the field records, without the laboratory
model's level:

  (a) fixed exponent: each field record is moved along a Freundlich line with the exponent n of the
      selected isotherm-form model, q_k(Ce*) = q_field,k * (Ce*/Ce_k)^n; study-level geometric mean,
      t-based 95% CI over studies;
  (b) free exponent: OLS of log10 q_field on log10 Ce over the study means (one point per study),
      prediction at Ce* with 95% CI (cluster bootstrap over studies and t-interval);
  (c) the R1 route for comparison: qe_lab(PP/PE 50:50, Ce*) x geometric-mean R.

Field studies: the primary set of R1 (studies reporting dissolved Cu; Purwiyanto 2020 excluded).
Output: outputs/reports/r2_field_only_estimate.csv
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

from config import RANDOM_SEED, REPORTS_DIR  # noqa: E402
from src.analysis.faf_scaling import (PRIMARY_SUBSET, REFERENCE_MODEL, SUBSETS, load_field_studies,  # noqa: E402
                                      study_level, study_ratios)
from src.analysis.global_flux_constrained import CE_WORLD_AVERAGE_MG_L  # noqa: E402
from src.analysis.global_monte_carlo import (GLOBAL_POLYMERS, GLOBAL_WEIGHTS, lab_curve,  # noqa: E402
                                             load_input_distributions, polymer_curves)
from src.analysis.grouped_validation import export_tuned_params, load_data  # noqa: E402
from src.analysis.transfer_analysis import fit_predict  # noqa: E402

N_BOOT = 5000


def freundlich_exponent(lab_df: pd.DataFrame) -> float:
    ref = lab_df.iloc[[0, 0]].assign(Ce=[1.0, 10.0])
    pred = fit_predict(REFERENCE_MODEL, lab_df, ref, export_tuned_params()["RandomForest"])
    return float(np.diff(np.log10(pred))[0])


def main() -> None:
    lab_df = load_data("all")
    records = load_field_studies()
    by_record = study_ratios(REFERENCE_MODEL, lab_df, records)
    by_record = by_record[~by_record["study"].isin(SUBSETS[PRIMARY_SUBSET])].reset_index(drop=True)
    n = freundlich_exponent(lab_df)
    _, cu, _ = load_input_distributions()
    ce_cases = {"world_average": CE_WORLD_AVERAGE_MG_L, "compilation_median": cu.median}
    curve = lab_curve(polymer_curves(REFERENCE_MODEL, lab_df, GLOBAL_POLYMERS), GLOBAL_POLYMERS, GLOBAL_WEIGHTS)
    r_gm = float(study_level(by_record).pipe(lambda s: 10 ** np.log10(s).mean()))

    log_q, log_ce = np.log10(by_record["qe_field_mg_g"]), np.log10(by_record["Ce_mg_L"])
    study = by_record["study"]
    s_q = log_q.groupby(study).mean()
    s_ce = log_ce.groupby(study).mean()
    k = len(s_q)
    t = stats.t.ppf(0.975, k - 1)
    rng = np.random.default_rng(RANDOM_SEED)
    names = s_q.index.to_numpy()

    # (b) free slope on study means
    slope, intercept, r_val, p_val, se_slope = stats.linregress(s_ce.to_numpy(), s_q.to_numpy())
    boot_idx = rng.integers(0, k, size=(N_BOOT, k))

    rows = []
    for label, ce in ce_cases.items():
        x = np.log10(ce)
        # (a) fixed exponent n
        moved = log_q + n * (x - log_ce)
        per_study = moved.groupby(study).mean().to_numpy()
        m, sd = per_study.mean(), per_study.std(ddof=1)
        rows.append({"method": "a_field_only_fixed_n", "Ce_case": label, "Ce_ug_L": ce * 1e3, "exponent": n,
                     "n_field_studies": k, "q_ug_g": 10 ** m * 1e3,
                     "ci95_low_ug_g": 10 ** (m - t * sd / np.sqrt(k)) * 1e3,
                     "ci95_high_ug_g": 10 ** (m + t * sd / np.sqrt(k)) * 1e3,
                     "ci_method": "t-interval over study geometric means",
                     "note": "q_field moved along a Freundlich line with the exponent of the isotherm-form model"})
        # (b) free exponent, OLS over study means
        pred = intercept + slope * x
        xbar, sxx = s_ce.mean(), float(((s_ce - s_ce.mean()) ** 2).sum())
        resid_sd = float(np.sqrt(((s_q - (intercept + slope * s_ce)) ** 2).sum() / (k - 2)))
        se_mean = resid_sd * np.sqrt(1 / k + (x - xbar) ** 2 / sxx)
        tb = stats.t.ppf(0.975, k - 2)
        boots = []
        for idx in boot_idx:
            xs, ys = s_ce.to_numpy()[idx], s_q.to_numpy()[idx]
            if np.ptp(xs) == 0:
                continue
            b1, b0 = np.polyfit(xs, ys, 1)
            boots.append(b0 + b1 * x)
        boots = np.asarray(boots)
        rows.append({"method": "b_field_only_free_slope", "Ce_case": label, "Ce_ug_L": ce * 1e3, "exponent": slope,
                     "n_field_studies": k, "q_ug_g": 10 ** pred * 1e3,
                     "ci95_low_ug_g": 10 ** (pred - tb * se_mean) * 1e3,
                     "ci95_high_ug_g": 10 ** (pred + tb * se_mean) * 1e3,
                     "ci_method": "OLS t-interval of the mean (df = k-2)",
                     "boot_ci95_low_ug_g": 10 ** np.percentile(boots, 2.5) * 1e3,
                     "boot_ci95_high_ug_g": 10 ** np.percentile(boots, 97.5) * 1e3,
                     "note": f"OLS of study-mean log q on log Ce; slope SE {se_slope:.3f}, r = {r_val:.3f}, p = {p_val:.3f}"})
        # (c) R1 route
        q_lab = float(curve(np.array([ce]))[0])
        rows.append({"method": "c_R1_lab_times_R", "Ce_case": label, "Ce_ug_L": ce * 1e3, "exponent": n,
                     "n_field_studies": k, "q_ug_g": q_lab * r_gm * 1e3,
                     "qe_lab_ug_g": q_lab * 1e3, "R_geometric_mean": r_gm,
                     "ci_method": "", "note": "qe_lab(PP/PE 50:50, aged, mixed) x geometric-mean R (R1 main route)"})
    # (d) model-free upper bound: every MP carries the highest Cu content measured on field MPs
    from config import GLOBAL_DISCHARGE_M3_YR  # noqa: E402
    from src.analysis.global_flux_constrained import MP_FLUX_KT_YR  # noqa: E402
    q_max_record = float(by_record["qe_field_mg_g"].max())
    q_max_study = float(10 ** s_q.max())
    for label, ce in ce_cases.items():
        dissolved_kg = GLOBAL_DISCHARGE_M3_YR * ce / 1e3
        for qname, qv in (("max_record", q_max_record), ("max_study_mean", q_max_study)):
            for fname, (flux_kt, _) in MP_FLUX_KT_YR.items():
                m = flux_kt * qv * 1e3   # kt * mg/g = 1000 kg
                rows.append({"method": f"d_model_free_bound_{qname}", "Ce_case": label, "Ce_ug_L": ce * 1e3,
                             "q_ug_g": qv * 1e3, "MP_flux_kt_yr": flux_kt, "M_kg_yr": m,
                             "pct_of_dissolved": m / dissolved_kg * 100,
                             "note": f"highest field Cu content ({qname}) x MP flux ({fname}); no laboratory model"})
    # (e) trend of R with field Ce, all six studies and without the lowest-Ce study
    log_r = np.log10(by_record["faf"]).groupby(study).mean()
    for label, keep in (("all six studies", s_ce.index), ("without Zhang_2025a", s_ce.index[s_ce.index != "Zhang_2025a"])):
        lr = stats.linregress(s_ce[keep], log_r[keep])
        rho = stats.spearmanr(s_ce[keep], log_r[keep])
        lq = stats.linregress(s_ce[keep], s_q[keep])
        # exact two-sided permutation p of Spearman's rho (n <= 6: all permutations)
        x_rank = stats.rankdata(s_ce[keep]); y_rank = stats.rankdata(log_r[keep])
        perms = np.array([stats.spearmanr(x_rank, np.array(p)).statistic
                          for p in __import__("itertools").permutations(y_rank)])
        p_exact = float(np.mean(np.abs(perms) >= abs(rho.statistic) - 1e-12))
        rows.append({"method": "e_trend_R_vs_Ce", "Ce_case": label, "n_field_studies": len(keep),
                     "slope_logR_logCe": lr.slope, "slope_se": lr.stderr, "slope_p": lr.pvalue,
                     "spearman_rho": rho.statistic, "spearman_p": rho.pvalue, "spearman_p_exact": p_exact,
                     "exponent": lq.slope, "note": "exponent = OLS slope of study-mean log q_field on log Ce; "
                                                   "spearman_p is scipy's approximation, spearman_p_exact by permutation"})
    # leave-one-study-out slopes of log R on log Ce (all six studies)
    for drop in s_ce.index:
        keep = s_ce.index[s_ce.index != drop]
        lr = stats.linregress(s_ce[keep], log_r[keep])
        lq = stats.linregress(s_ce[keep], s_q[keep])
        rows.append({"method": "e_trend_leave_one_out", "Ce_case": f"without {drop}", "n_field_studies": len(keep),
                     "slope_logR_logCe": lr.slope, "slope_se": lr.stderr, "slope_p": lr.pvalue, "exponent": lq.slope,
                     "note": "exponent = slope of study-mean log q_field on log Ce without this study"})
    # decomposition of the slope of log R: log R = log q_field - log q_lab
    lab_slope = stats.linregress(s_ce, np.log10(by_record["qe_lab_mg_g"]).groupby(study).mean()).slope
    rows.append({"method": "e_slope_decomposition", "Ce_case": "all six studies", "n_field_studies": k,
                 "exponent": slope, "slope_logR_logCe": slope - lab_slope,
                 "note": f"slope of log q_field {slope:.3f} minus slope of log q_lab across studies {lab_slope:.3f} "
                         "(the latter includes the polymer composition of each study; model exponent "
                         f"{n:.3f})", "lab_slope_across_studies": lab_slope})
    out = pd.DataFrame(rows)
    out["field_Ce_min_ug_L"] = by_record["Ce_mg_L"].min() * 1e3
    out["field_Ce_max_ug_L"] = by_record["Ce_mg_L"].max() * 1e3
    out["field_study_mean_Ce_range_ug_L"] = f"{10 ** s_ce.min() * 1e3:.3g}-{10 ** s_ce.max() * 1e3:.3g}"
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(REPORTS_DIR / "r2_field_only_estimate.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"Isotherm-form exponent n = {n:.4f}; field studies k = {k}; geometric-mean R = {r_gm:.4f}")
    print(f"Field record Ce range {by_record['Ce_mg_L'].min()*1e3:.3g}-{by_record['Ce_mg_L'].max()*1e3:.3g} ug/L")
    print(pd.DataFrame({"log_ce_mean": s_ce, "log_q_mean": s_q}).assign(Ce_ug_L=lambda d: 10 ** d.log_ce_mean * 1e3,
                                                                          q_ug_g=lambda d: 10 ** d.log_q_mean * 1e3))
    print(out.drop(columns=["note"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
