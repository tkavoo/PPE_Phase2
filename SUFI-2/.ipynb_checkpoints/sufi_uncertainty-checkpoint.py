"""Behavioral-ensemble uncertainty and final generalized-Bayes workflow."""
from pathlib import Path
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
from bmcc_script import (
    load_successful_members, run_concentration_diagnostic, run_calibration_analysis,
    aggregate_calibration_scores, select_alpha_one_se, make_alpha_lookup, run_analysis,
    run_partition_sensitivity, summarize_by_pft, save_core_outputs,
)

def get_top_runs(score_file, top_percent=10):
    """Extract top N% behavioral run IDs, strictly excluding default (LHC0000)."""
    df = pd.read_csv(score_file)
    id_col = [c for c in ["simulation", "Simulation", "sim_id", "PPE", "run"] if c in df.columns][0]
    
    # Exclude default simulation (catches 'LHC0000', '0000', '0', etc.)
    df[id_col] = df[id_col].astype(str).str.strip()
    df = df[~df[id_col].isin(["LHC0000", "0000", "0", "default", "Default"])]
    
    df = df.sort_values("score", ascending=True)
    n_top = max(1, int(np.ceil(len(df) * top_percent / 100)))
    return df[id_col].head(n_top).tolist()


def compute_p_and_r(obs, preds, pl=2.5, pu=97.5):
    """
    Computes P-factor (Eq. 17) and R-factor (Eq. 18) for each timestep.
    Aligns time indices and strictly masks concurrent valid timesteps.
    """
    common_idx = obs.index.intersection(preds.index)
    if common_idx.empty:
        return np.nan, np.nan

    y = obs.loc[common_idx].to_numpy(dtype=float)
    y_hat = preds.loc[common_idx].to_numpy(dtype=float)

    # Prediction uncertainty limits across behavioral runs (Eq. 16)
    lower = np.nanpercentile(y_hat, pl, axis=1)
    upper = np.nanpercentile(y_hat, pu, axis=1)

    # Mask timesteps where observation and bounds are valid
    valid = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    if valid.sum() < 2:
        return np.nan, np.nan

    y_val = y[valid]
    l_val = lower[valid]
    u_val = upper[valid]

    # Eq. 17: Indicator function 1(L_t <= y_t <= U_t)
    p_factor = np.mean((y_val >= l_val) & (y_val <= u_val))

    # Eq. 18: Mean band width / observational standard deviation
    s_y = np.std(y_val, ddof=0)
    r_factor = np.nan if s_y == 0 else np.mean(u_val - l_val) / s_y

    return p_factor, r_factor


def evaluate_variable(site, obs_col, pred_file, top_runs, data_dir, pl=2.5, pu=97.5):
    """Loads daily data, subsets behavioral runs, and computes metrics."""
    obs = pd.read_csv(data_dir / f"NEON_observations/{site}_Observed_f.csv",
                      index_col=0, parse_dates=True)[obs_col]
    preds = pd.read_csv(pred_file, index_col=0, parse_dates=True)

    # Match behavioral run IDs and explicitly exclude any default columns
    matched_cols = [
        c for c in preds.columns 
        if (str(c).strip() in top_runs or any(str(r) in str(c) for r in top_runs))
        and not any(def_id in str(c) for def_id in ["LHC0000", "default", "Default"])
    ]
    preds = preds[matched_cols]

    p_full, r_full = compute_p_and_r(obs, preds, pl, pu)
    
    # JJA subset (June, July, August) on native timesteps
    jja_idx = obs.index.month.isin([6, 7, 8])
    p_jja, r_jja = compute_p_and_r(obs[jja_idx], preds.loc[preds.index.month.isin([6, 7, 8])], pl, pu)

    return p_full, r_full, p_jja, r_jja, len(matched_cols)



def behavioral_uncertainty(data_dir, pft_sites, score_files, top_percent=10):
    records = []

    for pft, sites in ((pft, pft_sites[pft]) for pft in ("PFT7 BDT", "PFT1 NET")):
        top_runs = get_top_runs(score_files[pft], top_percent)

        for site in sites:
            nee_p, nee_r, nee_p_jja, nee_r_jja, n_runs_nee = evaluate_variable(
                site, "NEE", data_dir / f"Model_outputs/{site}_NEE.csv",
                top_runs, data_dir
            )
            et_p, et_r, et_p_jja, et_r_jja, n_runs_et = evaluate_variable(
                site, "EFLX_LH_TOT", data_dir / f"Model_outputs/{site}_ET.csv",
                top_runs, data_dir
            )

            records.append({
                "site": site,
                "pft": pft,
                "n_behavioral": min(n_runs_nee, n_runs_et),
                "nee_p_factor": nee_p,
                "nee_r_factor": nee_r,
                "et_p_factor": et_p,
                "et_r_factor": et_r,
                "nee_p_factor_jja": nee_p_jja,
                "nee_r_factor_jja": nee_r_jja,
                "et_p_factor_jja": et_p_jja,
                "et_r_factor_jja": et_r_jja,
            })

    return pd.DataFrame(records)


def run_bmcc(data_dir, output_dir, pft_sites, score_files, obs_columns,
             resolutions=("daily", "monthly"), variables=("NEE", "ET"),
             alpha_grid=(1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01),
             ess_floors=(0.10, 0.20, 0.30, 0.50),
             error_models=("gaussian", "heteroscedastic", "student_t"),
             rho_limit=0.999, n_calibration_draws=1500, n_final_draws=2000,
             seed=42, na_values=(-9999, -999, 1.0e36), save_audit_tables=False):
    """Reproduce cells 68–74, preserving analysis order, settings and seeds."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    successful_members = load_successful_members(score_files)
    common = dict(successful_members=successful_members, pft_sites=pft_sites,
                  variables=variables, data_dir=data_dir, obs_columns=obs_columns,
                  rho_limit=rho_limit, na_values=na_values)
    with (output_dir / "run.log").open("w", buffering=1) as log, redirect_stdout(log):
        concentration = run_concentration_diagnostic(
            resolutions=resolutions, error_models=error_models, **common)
        concentration_pft = summarize_by_pft(
            concentration, group_extra=("error_model",),
            metrics=("ESS", "ESS_fraction", "max_weight", "N_95_weight",
                     "weight_entropy_fraction"))
        block_scores = run_calibration_analysis(
            resolutions=resolutions, alpha_grid=alpha_grid, error_model="gaussian",
            n_blocks=5, n_draws=n_calibration_draws, seed=seed, **common)
        calibration_summary = aggregate_calibration_scores(block_scores)
        selected_alpha = select_alpha_one_se(calibration_summary)
        alpha_lookup = make_alpha_lookup(selected_alpha)
        site_tables, member_tables, prediction_tables = [], [], []
        for resolution in resolutions:
            site, members, predictions = run_analysis(
                resolution=resolution, alpha_lookup=alpha_lookup, error_model="gaussian",
                n_draws=n_final_draws, seed=seed, keep_details=save_audit_tables, **common)
            site_tables.append(site)
            if members is not None:
                member_tables.append(members)
            if predictions is not None:
                prediction_tables.append(predictions)
        primary_site = pd.concat(site_tables, ignore_index=True)
        primary_pft = summarize_by_pft(primary_site)
        primary_members = pd.concat(member_tables, ignore_index=True) if member_tables else None
        primary_predictions = pd.concat(prediction_tables, ignore_index=True) if prediction_tables else None
        partition_sensitivity = run_partition_sensitivity(
            resolutions=resolutions, alpha_grid=alpha_grid, ess_floors=ess_floors,
            error_model="gaussian", **common)
        partition_sensitivity_pft = summarize_by_pft(
            partition_sensitivity, group_extra=("sensitivity_type", "setting"),
            metrics=("alpha", "ESS_untempered", "ESS", "ESS_fraction", "max_weight",
                     "N_95_weight", "weight_entropy_fraction", "V_parameter",
                     "V_residual", "V_partition", "f_parameter", "f_residual"))
        error_model_sensitivity = concentration_pft.copy()
        error_model_sensitivity["sensitivity_type"] = "error_model_alpha1"
        error_model_sensitivity["setting"] = error_model_sensitivity["error_model"]
        sensitivity_summary = pd.concat(
            [partition_sensitivity_pft, error_model_sensitivity], ignore_index=True, sort=False)
        save_core_outputs(
            output_dir=output_dir, primary_site=primary_site, primary_pft=primary_pft,
            calibration_summary=calibration_summary, selected_alpha=selected_alpha,
            sensitivity_summary=sensitivity_summary, primary_members=primary_members,
            primary_predictions=primary_predictions, save_audit_tables=save_audit_tables)
    return selected_alpha, primary_pft
