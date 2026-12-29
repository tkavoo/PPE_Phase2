"""Optional sensitivity diagnostics and parameter identifiability reporting."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
PROCESS_GROUPS = {'Plant hydraulics': ['kmax', 'psi50'],
 'Photosynthesis capacity (LUNA)': ['jmaxb0', 'jmaxb1', 'wc2wjb0', 'slatop'],
 'Plant Respiration': ['grperc', 'lmr_intercept_atkin'],
 'Stomatal resistance and photosynthesis': ['medlynslope', 'medlynintercept', 'theta_cj', 'tpu25ratio'],
 'Acclimation': ['vcmaxha', 'jmaxha', 'tpuha', 'lmrha', 'lmrse', 'vcmaxse_sf', 'jmaxse_sf', 'tpuse_sf'],
 'Carbon and Nitrogen Allocation': ['froot_leaf', 'leafcn'],
 'Vegetation phenology turnover': ['leaf_long', 'fstor2tran', 'crit_onset_gdd_sf'],
 'Fixation and uptake of Nitrogen': ['FUN_fracfixers',
                                     'kc_nonmyc',
                                     'kn_nonmyc',
                                     'akc_active',
                                     'akn_active',
                                     'ekc_active',
                                     'ekn_active'],
 'Hydrology': ['fff',
               'e_ice',
               'bsw_sf',
               'sucsat_sf',
               'watsat_sf',
               'hksat_sf',
               'om_frac_sf',
               'baseflow_scalar',
               'maximum_leaf_wetted_fraction',
               'interception_fraction'],
 'Sensible, latent and momentum fluxes': ['cv', 'd_max', 'dleaf', 'z0v_Cr'],
 'Snow processes': ['n_melt_coef',
                    'accum_factor',
                    'xdrdt',
                    'upplim_destruct_metamorph',
                    'snw_rds_refrz'],
 'Radiation': ['xl'],
 'Plant mortality': ['r_mort'],
 'Decomposition': ['decomp_depth_efolding',
                   'bgc_tau_s1',
                   'bgc_tau_s2',
                   'bgc_tau_s3',
                   'q10_mr',
                   'minpsi_hr',
                   'maxpsi_hr',
                   'bgc_rf_l1s1',
                   'bgc_rf_l2s1',
                   'bgc_rf_l3s2',
                   'bgc_rf_s2s1',
                   'bgc_rf_s2s3',
                   'bgc_rf_s3s1',
                   'rf_cwdl2',
                   'bgc_rf_cwdl3'],
 'Fire': ['pot_hmn_ign_counts_alpha', 'fsr_pft']}


def sensitivity_diagnostics(A, delta_A, J_a, direction_names):
    """Original exploratory diagnostics (cells 8, 9 and 18), with named directions."""
    absolute = np.abs(J_a)
    changed = np.count_nonzero(delta_A, axis=1)
    per_direction = []
    for k, name in enumerate(direction_names):
        da, j = np.abs(delta_A[:, k]), absolute[:, k]
        small = da <= np.percentile(da, 10)
        per_direction.append({
            "sampling_direction": name, "mean_abs_J": j.mean(),
            "median_abs_J": np.median(j), "p95_abs_J": np.percentile(j, 95),
            "min_A": A[:, k].min(), "max_A": A[:, k].max(), "range_A": np.ptp(A[:, k]),
            "valid_pairs_0025": (da > 0.025).sum(), "total_pairs": len(da),
            "denominator_spearman": spearmanr(da, j).statistic,
            "smallest_10pct_mean_abs_J": j[small].mean(),
            "remaining_mean_abs_J": j[~small].mean(),
            "smallest_10pct_contribution_pct": 100*j[small].sum()/j.sum(),
        })
    H_c = J_a.T @ J_a
    pair_summary = {
        "curvature_rank": np.linalg.matrix_rank(H_c), "curvature_condition": np.linalg.cond(H_c),
        "pairs": len(changed), "directions": A.shape[1],
        "min_changed": changed.min(), "median_changed": np.median(changed),
        "max_changed": changed.max(), "pct_one": 100*np.mean(changed == 1),
        "pct_multiple": 100*np.mean(changed >= 2),
        "pct_all": 100*np.mean(changed == A.shape[1]),
    }
    return pd.DataFrame(per_direction), pair_summary


def identifiability(tables):
    """Original process-group reports using physically clipped ranges."""
    rows = []
    for process, parameters in PROCESS_GROUPS.items():
        for parameter in parameters:
            shifts, pair = {}, []
            for pft, table in tables.items():
                r = table.loc[parameter]
                lo, hi = r["current_lo"], r["current_hi"]
                new_lo, new_hi = r["updated_lo"], r["updated_hi"]
                default, best = r["default_value"], r["best_value"]
                old_width, new_width = hi-lo, new_hi-new_lo
                center_change = (new_lo+new_hi-lo-hi)/2
                value_change = best-default
                shifts[pft] = "increase" if value_change > 0 else "decrease" if value_change < 0 else "unchanged"
                if default < new_lo:
                    gap, side = new_lo-default, "below"
                elif default > new_hi:
                    gap, side = default-new_hi, "above"
                else:
                    gap, side = 0, "inside"
                pair.append(dict(process=process, parameter=parameter, pft=pft,
                    prior_lower=lo, prior_upper=hi, updated_lower=new_lo, updated_upper=new_hi,
                    default=default, best=best, center_change=center_change,
                    center_change_pct=100*center_change/old_width,
                    width_change_pct=100*(new_width/old_width-1),
                    value_change=value_change,
                    value_change_pct=100*value_change/abs(default) if default != 0 else np.nan,
                    direction=shifts[pft], default_position=side, gap=gap,
                    gap_pct_initial_width=100*gap/old_width))
            agreement = "same direction" if shifts["pft1"] == shifts["pft7"] else "different directions"
            rows.extend(dict(row, cross_pft_direction=agreement) for row in pair)
    return pd.DataFrame(rows)


def selected_parameter_table(tables):
    """Original four-parameter manuscript table, from clipped tables."""
    parameters = ["dleaf", "slatop", "leafcn", "psi50"]
    rename = {"default_value": "Default", "current_lo": "Prior Min",
              "current_hi": "Prior Max", "best_value": "Updated (Best)",
              "updated_lo": "Posterior Min", "updated_hi": "Posterior Max"}
    parts = []
    for pft, label in [("pft1", "PFT1 (NET)"), ("pft7", "PFT7 (BDT)")]:
        data = tables[pft].loc[parameters, list(rename)].rename(columns=rename).reset_index()
        data = data.rename(columns={"parameter": "Parameter"})
        data.insert(0, "PFT", label)
        parts.append(data)
    table = pd.concat(parts, ignore_index=True)
    table["Parameter"] = pd.Categorical(table["Parameter"], categories=parameters, ordered=True)
    return table.sort_values(["Parameter", "PFT"]).reset_index(drop=True)
