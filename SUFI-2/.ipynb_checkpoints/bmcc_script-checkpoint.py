
"""Likelihood-weighted partitioning of parameter and residual uncertainty.

Primary inference uses Gaussian AR(1) residuals and a generalized-Bayes learning
rate selected by blocked out-of-sample predictive calibration. Untempered,
alternative-error, fixed-alpha, and ESS-floor analyses are retained as diagnostics
or sensitivity analyses, not as the primary inferential target.
"""

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import special
from scipy.optimize import minimize

PathLike = Union[str, Path]
AlphaKey = Tuple[str, str, str]  # (resolution, PFT, variable)

__all__ = [
    "load_successful_members", "load_site_arrays", "calculate_tempered_weights", "adaptive_likelihood_weights",
    "run_analysis", "run_concentration_diagnostic", "run_calibration_analysis", "aggregate_calibration_scores", "select_alpha_one_se",
    "run_partition_sensitivity", "make_alpha_lookup", "summarize_by_pft", "summarize_sensitivity", "save_core_outputs",
]


# -----------------------------------------------------------------------------
# Input and matched temporal support
# -----------------------------------------------------------------------------

def load_successful_members(success_files: Dict[str, PathLike]) -> Dict[str, List[str]]:
    """Load PPE members that completed successfully; do not apply performance screening."""
    members = {}
    for pft, path in success_files.items():
        table = pd.read_csv(path)
        if "simulation" not in table.columns:
            raise ValueError(f"{path} does not contain a 'simulation' column")
        sims = table["simulation"].dropna().astype(str).str.strip().unique().tolist()
        members[pft] = sorted(sim for sim in sims if sim and sim != "LHC0000")
        if not members[pft]:
            raise ValueError(f"No successful PPE members were found for {pft}")
    return members


def _load_time_table(path: PathLike, na_values: Sequence = (-9999, -999, 1.0e36)) -> pd.DataFrame:
    table = pd.read_csv(path, na_values=na_values)
    if "time" not in table.columns:
        raise ValueError(f"{path} does not contain a 'time' column")
    table["time"] = pd.to_datetime(table["time"], errors="raise").dt.normalize()
    table = table.sort_values("time").reset_index(drop=True)
    if table["time"].duplicated().any():
        raise ValueError(f"{path} contains duplicate timestamps")
    return table


def _consecutive_pair_mask(time, resolution: str) -> np.ndarray:
    time = pd.DatetimeIndex(time)
    if resolution not in {"daily", "monthly"}:
        raise ValueError("resolution must be 'daily' or 'monthly'")
    if len(time) < 2:
        return np.zeros(0, dtype=bool)
    if resolution == "daily":
        return np.asarray((time[1:] - time[:-1]) == pd.Timedelta(days=1))
    return np.diff(time.to_period("M").asi8) == 1


def load_site_arrays(site: str, variable: str, pft: str, successful_members: Dict[str, list], resolution: str, data_dir: PathLike, obs_columns: Dict[str, str], na_values: Sequence = (-9999, -999, 1.0e36)):
    """Return matched observations and complete successful PPE members on common temporal support."""
    data_dir = Path(data_dir)
    obs = _load_time_table(data_dir / f"NEON_observations/{site}_Observed_f.csv", na_values)
    model = _load_time_table(data_dir / f"Model_outputs/{site}_{variable}.csv", na_values)
    obs_col = obs_columns[variable]
    if obs_col not in obs.columns:
        raise ValueError(f"{site} observations do not contain '{obs_col}'")

    available = [sim for sim in successful_members[pft] if sim in model.columns]
    if not available:
        raise ValueError(f"No successful {pft} members are available for {site} {variable}")

    merged = obs[["time", obs_col]].merge(model[["time", *available]], on="time", how="inner", validate="one_to_one")
    obs_valid = np.isfinite(merged[obs_col].to_numpy(dtype=float))
    if obs_valid.sum() < 4:
        raise ValueError(f"Insufficient valid observations for {site} {variable}")

    candidate = merged.loc[obs_valid, available].to_numpy(dtype=float)
    complete = np.all(np.isfinite(candidate), axis=0)
    retained = [sim for sim, keep in zip(available, complete) if keep]
    if not retained:
        raise ValueError(f"No complete successful members remain for {site} {variable}")

    common = merged.loc[obs_valid, ["time", obs_col, *retained]].copy()
    if resolution == "monthly":
        common = common.set_index("time").resample("MS").mean().dropna(subset=[obs_col]).reset_index()

    time = pd.DatetimeIndex(common["time"])
    observation = common[obs_col].to_numpy(dtype=float)
    simulations = common[retained].to_numpy(dtype=float).T
    pair_mask = _consecutive_pair_mask(time, resolution)
    if pair_mask.sum() < 3:
        raise ValueError(f"Insufficient consecutive pairs for {site} {variable}")
    return time, observation, simulations, pair_mask, retained, len(available)


# -----------------------------------------------------------------------------
# Residual models
# -----------------------------------------------------------------------------

def _residuals(observation: np.ndarray, simulation: np.ndarray) -> np.ndarray:
    observation, simulation = np.asarray(observation, dtype=float), np.asarray(simulation, dtype=float)
    if observation.ndim != 1 or simulation.ndim != 1 or observation.shape != simulation.shape:
        raise ValueError("observation and simulation must be aligned one-dimensional arrays")
    if not np.all(np.isfinite(observation)) or not np.all(np.isfinite(simulation)):
        raise ValueError("Residual fitting requires finite observations and simulations")
    return observation - simulation


def _fit_gaussian_ar1(residual: np.ndarray, pair_mask: np.ndarray, rho_limit: float = 0.999) -> dict:
    residual, pair_mask = np.asarray(residual, dtype=float), np.asarray(pair_mask, dtype=bool)
    x, y = residual[:-1][pair_mask], residual[1:][pair_mask]
    if len(x) < 3:
        raise ValueError("At least three valid consecutive pairs are required")
    xc, yc = x - x.mean(), y - y.mean()
    ssx = np.dot(xc, xc)
    if ssx <= np.finfo(float).eps:
        raise ValueError("AR(1) slope is not identifiable because lagged residuals are constant")

    rho_raw = np.dot(xc, yc) / ssx
    rho = float(np.clip(rho_raw, -rho_limit, rho_limit))
    intercept = y.mean() - rho * x.mean()
    mu = float(intercept / (1.0 - rho))
    innovation = (y - mu) - rho * (x - mu)
    sigma2 = float(np.mean(innovation ** 2))
    if not np.isfinite(sigma2) or sigma2 <= np.finfo(float).tiny:
        raise ValueError("Gaussian AR(1) produced non-positive innovation variance")
    loglik = float(-0.5 * len(innovation) * (np.log(2.0 * np.pi * sigma2) + 1.0))
    return {"mu": mu, "rho": rho, "rho_unconstrained": float(rho_raw), "rho_at_limit": bool(abs(rho_raw) >= rho_limit), "sigma2": sigma2, "scale2": np.nan, "df": np.nan,
            "gamma_0": np.nan, "gamma_1": np.nan, "predictor_center": np.nan, "predictor_scale": np.nan, "loglik": loglik, "n_pairs": len(innovation), "error_model": "gaussian",
            "optimizer_success": True, "optimizer_nfev": 0, "optimizer_message": "closed-form conditional fit"}


def _best_successful_optimization(objective, starts, bounds, label: str):
    candidates = []
    for start in starts:
        res = minimize(objective, start, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000, "ftol": 1e-10, "gtol": 1e-7})
        if res.success and np.isfinite(res.fun) and np.all(np.isfinite(res.x)):
            candidates.append(res)
    if not candidates:
        raise RuntimeError(f"{label} optimization failed for all starting values")
    return min(candidates, key=lambda r: r.fun)


def _fit_heteroscedastic_ar1(residual: np.ndarray, predictor: np.ndarray, pair_mask: np.ndarray, rho_limit: float = 0.999) -> dict:
    """Gaussian AR(1) with log innovation variance linear in standardized |simulation|."""
    residual, predictor, pair_mask = np.asarray(residual, dtype=float), np.asarray(predictor, dtype=float), np.asarray(pair_mask, dtype=bool)
    x, y = residual[:-1][pair_mask], residual[1:][pair_mask]
    pred = np.abs(predictor[1:][pair_mask])
    base = _fit_gaussian_ar1(residual, pair_mask, rho_limit)
    center = float(np.mean(pred))
    scale = float(np.std(pred, ddof=0))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        scale = 1.0
    z = (pred - center) / scale

    def nll(params):
        mu, rho, g0, g1 = params
        innov = (y - mu) - rho * (x - mu)
        log_var = np.clip(g0 + g1 * z, -30.0, 30.0)
        return float(0.5 * np.sum(np.log(2.0 * np.pi) + log_var + innov ** 2 / np.exp(log_var)))

    starts = [[base["mu"], base["rho"], np.log(base["sigma2"]), g1] for g1 in (0.0, 0.25, -0.25)]
    bounds = [(None, None), (-rho_limit, rho_limit), (-30.0, 30.0), (-5.0, 5.0)]
    opt = _best_successful_optimization(nll, starts, bounds, "heteroscedastic AR(1)")
    mu, rho, g0, g1 = map(float, opt.x)
    log_var = np.clip(g0 + g1 * z, -30.0, 30.0)
    equivalent_sigma2 = float(np.mean(np.exp(log_var)))
    return {"mu": mu, "rho": rho, "rho_unconstrained": rho, "rho_at_limit": bool(abs(rho) >= rho_limit * 0.999), "sigma2": equivalent_sigma2, "scale2": np.nan, "df": np.nan,
            "gamma_0": g0, "gamma_1": g1, "predictor_center": center, "predictor_scale": scale, "loglik": float(-opt.fun), "n_pairs": len(x), "error_model": "heteroscedastic",
            "optimizer_success": bool(opt.success), "optimizer_nfev": int(opt.nfev), "optimizer_message": str(opt.message)}


def _fit_student_t_ar1(residual: np.ndarray, pair_mask: np.ndarray, rho_limit: float = 0.999) -> dict:
    """AR(1) with zero-mean Student-t innovations and finite innovation variance."""
    residual, pair_mask = np.asarray(residual, dtype=float), np.asarray(pair_mask, dtype=bool)
    x, y = residual[:-1][pair_mask], residual[1:][pair_mask]
    base = _fit_gaussian_ar1(residual, pair_mask, rho_limit)

    def nll(params):
        mu, rho, log_scale2, nu = params
        scale2 = np.exp(np.clip(log_scale2, -30.0, 30.0))
        innov = (y - mu) - rho * (x - mu)
        ll = special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0) - 0.5 * np.log(np.pi * nu * scale2) - ((nu + 1.0) / 2.0) * np.log1p(innov ** 2 / (nu * scale2))
        return float(-np.sum(ll))

    starts = [[base["mu"], base["rho"], np.log(base["sigma2"] * (nu - 2.0) / nu), nu] for nu in (4.0, 8.0, 20.0)]
    bounds = [(None, None), (-rho_limit, rho_limit), (-30.0, 30.0), (2.05, 100.0)]
    opt = _best_successful_optimization(nll, starts, bounds, "Student-t AR(1)")
    mu, rho, log_scale2, nu = map(float, opt.x)
    scale2 = float(np.exp(np.clip(log_scale2, -30.0, 30.0)))
    innovation_variance = float(scale2 * nu / (nu - 2.0))
    return {"mu": mu, "rho": rho, "rho_unconstrained": rho, "rho_at_limit": bool(abs(rho) >= rho_limit * 0.999), "sigma2": innovation_variance, "scale2": scale2, "df": nu,
            "gamma_0": np.nan, "gamma_1": np.nan, "predictor_center": np.nan, "predictor_scale": np.nan, "loglik": float(-opt.fun), "n_pairs": len(x), "error_model": "student_t",
            "optimizer_success": bool(opt.success), "optimizer_nfev": int(opt.nfev), "optimizer_message": str(opt.message)}


def _fit_members(observation: np.ndarray, simulations: np.ndarray, pair_mask: np.ndarray, error_model: str, rho_limit: float) -> pd.DataFrame:
    fits = []
    for sim in simulations:
        residual = _residuals(observation, sim)
        if error_model == "gaussian":
            fit = _fit_gaussian_ar1(residual, pair_mask, rho_limit)
        elif error_model == "heteroscedastic":
            fit = _fit_heteroscedastic_ar1(residual, sim, pair_mask, rho_limit)
        elif error_model == "student_t":
            fit = _fit_student_t_ar1(residual, pair_mask, rho_limit)
        else:
            raise ValueError("error_model must be 'gaussian', 'heteroscedastic', or 'student_t'")
        fits.append(fit)
    table = pd.DataFrame(fits)
    if not table["optimizer_success"].all():
        raise RuntimeError(f"One or more {error_model} residual fits did not converge")
    return table


# -----------------------------------------------------------------------------
# Likelihood weights and diagnostics
# -----------------------------------------------------------------------------

def calculate_tempered_weights(loglik: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
    loglik = np.asarray(loglik, dtype=float)
    if loglik.ndim != 1 or len(loglik) == 0 or not np.all(np.isfinite(loglik)):
        raise ValueError("loglik must be a non-empty finite vector")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    shifted = alpha * (loglik - np.max(loglik))
    shifted = np.maximum(shifted, -745.0)
    unnormalized = np.exp(shifted)
    weights = unnormalized / np.sum(unnormalized)
    return weights, float(1.0 / np.sum(weights ** 2))


def adaptive_likelihood_weights(loglik: np.ndarray, min_ess_fraction: float, tolerance: float = 1e-10, max_iterations: int = 100):
    """ESS-targeted tempering for sensitivity analysis only."""
    if not 0 < min_ess_fraction < 1:
        raise ValueError("min_ess_fraction must lie strictly between 0 and 1")
    target = float(min_ess_fraction * len(loglik))
    weights1, ess1 = calculate_tempered_weights(loglik, 1.0)
    if ess1 >= target:
        return weights1, ess1, 1.0, target, ess1
    lo, hi = 0.0, 1.0
    for _ in range(max_iterations):
        mid = 0.5 * (lo + hi)
        _, ess = calculate_tempered_weights(loglik, mid)
        if ess >= target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tolerance:
            break
    weights, ess = calculate_tempered_weights(loglik, lo)
    return weights, ess, float(lo), target, ess1


def _weight_diagnostics(weights: np.ndarray) -> dict:
    descending = np.sort(np.asarray(weights, dtype=float))[::-1]
    n95 = int(np.searchsorted(np.cumsum(descending), 0.95, side="left") + 1)
    positive = weights > 0
    entropy = float(-np.sum(weights[positive] * np.log(weights[positive])))
    ess = float(1.0 / np.sum(weights ** 2))
    return {"ESS": ess, "ESS_fraction": ess / len(weights), "max_weight": float(np.max(weights)), "N_95_weight": n95, "weight_entropy": entropy, "weight_entropy_fraction": entropy / np.log(len(weights))}


# -----------------------------------------------------------------------------
# Variance partition and predictive simulation
# -----------------------------------------------------------------------------

def _parameter_variance(simulations: np.ndarray, weights: np.ndarray):
    weighted_mean = weights @ simulations
    variance_t = weights @ ((simulations - weighted_mean) ** 2)
    return float(np.mean(variance_t)), weighted_mean


def _innovation_variance_series(fit: pd.Series, simulation: np.ndarray) -> np.ndarray:
    if fit["error_model"] == "heteroscedastic":
        z = (np.abs(simulation) - float(fit["predictor_center"])) / float(fit["predictor_scale"])
        return np.exp(np.clip(float(fit["gamma_0"]) + float(fit["gamma_1"]) * z, -30.0, 30.0))
    return np.full(len(simulation), float(fit["sigma2"]), dtype=float)


def _member_residual_marginal_variance(time, resolution: str, fit: pd.Series, simulation: np.ndarray) -> np.ndarray:
    """Marginal AR(1) variance on the observed support; valid for constant or time-varying innovation variance."""
    rho2 = float(fit["rho"]) ** 2
    innov_var = _innovation_variance_series(fit, simulation)
    consecutive = _consecutive_pair_mask(time, resolution)
    out = np.empty(len(simulation), dtype=float)
    for t in range(len(simulation)):
        if t == 0 or not consecutive[t - 1]:
            out[t] = innov_var[t] / max(1.0 - rho2, 1e-12)
        else:
            out[t] = rho2 * out[t - 1] + innov_var[t]
    return out


def _residual_variance(time, resolution: str, simulations: np.ndarray, weights: np.ndarray, fits: pd.DataFrame):
    member_mean_variance = np.array([np.mean(_member_residual_marginal_variance(time, resolution, fits.iloc[i], simulations[i])) for i in range(len(weights))])
    return float(np.dot(weights, member_mean_variance)), member_mean_variance


def _draw_innovation(rng: np.random.Generator, fit_rows: pd.DataFrame, simulation_values: np.ndarray) -> np.ndarray:
    models = fit_rows["error_model"].to_numpy()
    out = np.empty(len(fit_rows), dtype=float)
    g = models == "gaussian"
    if np.any(g):
        out[g] = rng.normal(0.0, np.sqrt(fit_rows.loc[g, "sigma2"].to_numpy(dtype=float)))
    h = models == "heteroscedastic"
    if np.any(h):
        center = fit_rows.loc[h, "predictor_center"].to_numpy(dtype=float)
        scale = fit_rows.loc[h, "predictor_scale"].to_numpy(dtype=float)
        z = (np.abs(simulation_values[h]) - center) / scale
        var = np.exp(np.clip(fit_rows.loc[h, "gamma_0"].to_numpy(dtype=float) + fit_rows.loc[h, "gamma_1"].to_numpy(dtype=float) * z, -30.0, 30.0))
        out[h] = rng.normal(0.0, np.sqrt(var))
    st = models == "student_t"
    if np.any(st):
        df = fit_rows.loc[st, "df"].to_numpy(dtype=float)
        scale2 = fit_rows.loc[st, "scale2"].to_numpy(dtype=float)
        out[st] = rng.standard_t(df) * np.sqrt(scale2)
    return out


def _initial_residual_draws(rng: np.random.Generator, fit_rows: pd.DataFrame, simulation_values: np.ndarray, student_burn: int = 300) -> np.ndarray:
    mu = fit_rows["mu"].to_numpy(dtype=float)
    rho = fit_rows["rho"].to_numpy(dtype=float)
    models = fit_rows["error_model"].to_numpy()
    residual = mu.copy()

    non_t = models != "student_t"
    if np.any(non_t):
        rows = fit_rows.loc[non_t]
        sim = simulation_values[non_t]
        innov = np.empty(len(rows), dtype=float)
        g = rows["error_model"].to_numpy() == "gaussian"
        if np.any(g):
            innov[g] = rows.loc[g, "sigma2"].to_numpy(dtype=float)
        h = ~g
        if np.any(h):
            z = (np.abs(sim[h]) - rows.loc[h, "predictor_center"].to_numpy(dtype=float)) / rows.loc[h, "predictor_scale"].to_numpy(dtype=float)
            innov[h] = np.exp(np.clip(rows.loc[h, "gamma_0"].to_numpy(dtype=float) + rows.loc[h, "gamma_1"].to_numpy(dtype=float) * z, -30.0, 30.0))
        var0 = innov / np.maximum(1.0 - rows["rho"].to_numpy(dtype=float) ** 2, 1e-12)
        residual[non_t] = rows["mu"].to_numpy(dtype=float) + rng.normal(size=len(rows)) * np.sqrt(var0)

    st = models == "student_t"
    if np.any(st):
        rows = fit_rows.loc[st]
        state = np.zeros(len(rows), dtype=float)
        rho_t = rows["rho"].to_numpy(dtype=float)
        df = rows["df"].to_numpy(dtype=float)
        scale = np.sqrt(rows["scale2"].to_numpy(dtype=float))
        for _ in range(student_burn):
            state = rho_t * state + rng.standard_t(df) * scale
        residual[st] = rows["mu"].to_numpy(dtype=float) + state
    return residual


def _simulate_prediction(time, resolution: str, simulations: np.ndarray, weights: np.ndarray, fits: pd.DataFrame, n_draws: int, rng: np.random.Generator):
    if n_draws < 500:
        raise ValueError("Use at least 500 predictive draws")
    selected = rng.choice(len(weights), size=n_draws, replace=True, p=weights)
    fit_rows = fits.iloc[selected].reset_index(drop=True)
    selected_sims = simulations[selected]
    mu = fit_rows["mu"].to_numpy(dtype=float)
    rho = fit_rows["rho"].to_numpy(dtype=float)
    consecutive = _consecutive_pair_mask(time, resolution)
    residual = np.empty((n_draws, len(time)), dtype=np.float32)

    for t in range(len(time)):
        if t == 0 or not consecutive[t - 1]:
            residual[:, t] = _initial_residual_draws(rng, fit_rows, selected_sims[:, t])
        else:
            innovation = _draw_innovation(rng, fit_rows, selected_sims[:, t])
            residual[:, t] = mu + rho * (residual[:, t - 1] - mu) + innovation

    predictive_draws = selected_sims.astype(np.float32) + residual
    predictive_mean = weights @ (simulations + fits["mu"].to_numpy(dtype=float)[:, None])
    lower, upper = np.quantile(predictive_draws, [0.025, 0.975], axis=0)
    v_predictive = float(np.mean(np.var(predictive_draws, axis=0, ddof=0)))
    return predictive_mean, lower, upper, v_predictive, predictive_draws


def _predictive_scores(observed: np.ndarray, predictive_samples: np.ndarray) -> dict:
    observed = np.asarray(observed, dtype=float)
    q025, q975 = np.quantile(predictive_samples, [0.025, 0.975], axis=0)
    coverage = float(np.mean((observed >= q025) & (observed <= q975)))
    width = float(np.mean(q975 - q025))
    x = np.sort(predictive_samples, axis=0)
    m = x.shape[0]
    e_abs = np.mean(np.abs(x - observed[None, :]), axis=0)
    ranks = np.arange(1, m + 1, dtype=float)[:, None]
    pair_term = np.sum((2.0 * ranks - m - 1.0) * x, axis=0) / (m * (m - 1.0))
    crps = float(np.mean(e_abs - pair_term))
    return {"CRPS": crps, "coverage_95": coverage, "interval_width_95": width}


# -----------------------------------------------------------------------------
# Site analysis
# -----------------------------------------------------------------------------

def _resolve_alpha(alpha: Optional[float], alpha_lookup: Optional[Mapping[AlphaKey, float]], resolution: str, pft: str, variable: str) -> Optional[float]:
    if alpha is not None and alpha_lookup is not None:
        raise ValueError("Specify alpha or alpha_lookup, not both")
    if alpha_lookup is not None:
        key = (resolution, pft, variable)
        if key not in alpha_lookup:
            raise KeyError(f"No selected alpha was supplied for {key}")
        return float(alpha_lookup[key])
    return None if alpha is None else float(alpha)


def _analyze_site_variable(site: str, variable: str, pft: str, successful_members: Dict[str, list], resolution: str, data_dir: PathLike, obs_columns: Dict[str, str],
                           alpha: Optional[float] = None, min_ess_fraction: Optional[float] = None, error_model: str = "gaussian", n_draws: int = 2000,
                           rho_limit: float = 0.999, na_values: Sequence = (-9999, -999, 1.0e36), rng: Optional[np.random.Generator] = None):
    if (alpha is None) == (min_ess_fraction is None):
        raise ValueError("Specify exactly one of alpha or min_ess_fraction")
    rng = np.random.default_rng() if rng is None else rng
    time, observation, simulations, pair_mask, retained, n_available = load_site_arrays(site, variable, pft, successful_members, resolution, data_dir, obs_columns, na_values)
    fits = _fit_members(observation, simulations, pair_mask, error_model, rho_limit)
    fits["simulation"] = retained
    fits["loglik_per_pair"] = fits["loglik"] / fits["n_pairs"]
    loglik = fits["loglik"].to_numpy(dtype=float)

    _, ess_untempered = calculate_tempered_weights(loglik, 1.0)
    if alpha is not None:
        selected_alpha = float(alpha)
        weights, ess = calculate_tempered_weights(loglik, selected_alpha)
        ess_target = np.nan
    else:
        weights, ess, selected_alpha, ess_target, _ = adaptive_likelihood_weights(loglik, float(min_ess_fraction))

    fits["weight"] = weights
    fits["alpha"] = selected_alpha
    concentration = _weight_diagnostics(weights)
    v_parameter, weighted_model_mean = _parameter_variance(simulations, weights)
    v_residual, member_residual_variance = _residual_variance(time, resolution, simulations, weights, fits)
    fits["mean_residual_variance"] = member_residual_variance
    f_parameter = float(v_parameter / (v_parameter + v_residual))
    f_residual = float(v_residual / (v_parameter + v_residual))
    residual_bias = float(np.dot(weights, fits["mu"].to_numpy(dtype=float)))

    predictive_mean, lower, upper, v_predictive, pred_draws = _simulate_prediction(time, resolution, simulations, weights, fits, n_draws, rng)
    scores = _predictive_scores(observation, pred_draws)
    dominant = int(np.argmax(weights))
    ordered = np.sort(loglik)[::-1]

    summary = {
        "site": site, "PFT": pft, "variable": variable, "resolution": resolution, "error_model": error_model,
        "posterior_type": "Bayesian posterior" if np.isclose(selected_alpha, 1.0) else "generalized-Bayes tempered posterior",
        "N_success_list": len(successful_members[pft]), "N_available": n_available, "Ns": len(retained), "N_dropped_incomplete": n_available - len(retained), "T": len(time), "N_consecutive_pairs": int(pair_mask.sum()),
        "alpha": selected_alpha, "ESS_untempered": ess_untempered, "ESS_target": ess_target, **concentration,
        "delta_loglik_best_second": float(ordered[0] - ordered[1]) if len(ordered) > 1 else np.nan,
        "dominant_simulation": retained[dominant], "rho_dominant": float(fits.iloc[dominant]["rho"]), "N_rho_at_limit": int(fits["rho_at_limit"].sum()), "N_optimizer_failures": int((~fits["optimizer_success"]).sum()),
        "V_parameter": v_parameter, "V_residual": v_residual, "V_partition": v_parameter + v_residual, "V_predictive": v_predictive,
        "f_parameter": f_parameter, "f_residual": f_residual, "residual_bias": residual_bias, **scores,
    }
    prediction = pd.DataFrame({"time": time, "observation": observation, "weighted_model_mean": weighted_model_mean, "predictive_mean": predictive_mean, "PI_lower_95": lower, "PI_upper_95": upper,
                               "site": site, "PFT": pft, "variable": variable, "resolution": resolution})
    return summary, fits.assign(site=site, PFT=pft, variable=variable, resolution=resolution), prediction


def run_analysis(resolution: str, successful_members: Dict[str, list], pft_sites: Dict[str, list], variables: Sequence[str], data_dir: PathLike, obs_columns: Dict[str, str],
                 alpha: Optional[float] = None, alpha_lookup: Optional[Mapping[AlphaKey, float]] = None, min_ess_fraction: Optional[float] = None, error_model: str = "gaussian",
                 n_draws: int = 2000, rho_limit: float = 0.999, na_values: Sequence = (-9999, -999, 1.0e36), seed: int = 42, keep_details: bool = True):
    """Run final or sensitivity analysis. alpha_lookup supports PFT-variable-resolution-specific learning rates."""
    if min_ess_fraction is not None and (alpha is not None or alpha_lookup is not None):
        raise ValueError("ESS-floor sensitivity cannot be combined with alpha or alpha_lookup")
    if min_ess_fraction is None and alpha is None and alpha_lookup is None:
        raise ValueError("Specify alpha, alpha_lookup, or min_ess_fraction")

    rng = np.random.default_rng(seed)
    summaries, member_tables, prediction_tables = [], [], []
    for pft, sites in pft_sites.items():
        for site in sites:
            for variable in variables:
                resolved_alpha = _resolve_alpha(alpha, alpha_lookup, resolution, pft, variable) if min_ess_fraction is None else None
                label = f"alpha={resolved_alpha:g}" if resolved_alpha is not None else f"ESS floor={min_ess_fraction:.0%}"
                print(f"Executing {resolution} [{error_model}] {label}: {site} {variable} ({pft})")
                summary, members, prediction = _analyze_site_variable(site, variable, pft, successful_members, resolution, data_dir, obs_columns, alpha=resolved_alpha,
                                                                       min_ess_fraction=min_ess_fraction, error_model=error_model, n_draws=n_draws, rho_limit=rho_limit,
                                                                       na_values=na_values, rng=rng)
                summaries.append(summary)
                if keep_details:
                    member_tables.append(members)
                    prediction_tables.append(prediction)
    return pd.DataFrame(summaries), (pd.concat(member_tables, ignore_index=True) if member_tables else None), (pd.concat(prediction_tables, ignore_index=True) if prediction_tables else None)


# -----------------------------------------------------------------------------
# Concentration diagnostics and partition sensitivity
# -----------------------------------------------------------------------------

def run_concentration_diagnostic(resolutions: Sequence[str], error_models: Sequence[str], successful_members: Dict[str, list], pft_sites: Dict[str, list], variables: Sequence[str],
                                 data_dir: PathLike, obs_columns: Dict[str, str], rho_limit: float = 0.999, na_values: Sequence = (-9999, -999, 1.0e36)) -> pd.DataFrame:
    """Fit each residual model at alpha=1 and report weight concentration without generating predictive draws."""
    rows = []
    for resolution in resolutions:
        for error_model in error_models:
            for pft, sites in pft_sites.items():
                for site in sites:
                    for variable in variables:
                        print(f"Diagnosing {resolution} [{error_model}] alpha=1: {site} {variable} ({pft})")
                        time, observation, simulations, pair_mask, retained, n_available = load_site_arrays(site, variable, pft, successful_members, resolution, data_dir, obs_columns, na_values)
                        fits = _fit_members(observation, simulations, pair_mask, error_model, rho_limit)
                        weights, ess = calculate_tempered_weights(fits["loglik"].to_numpy(dtype=float), 1.0)
                        diag = _weight_diagnostics(weights)
                        rows.append({"site": site, "PFT": pft, "variable": variable, "resolution": resolution, "error_model": error_model, "alpha": 1.0,
                                     "N_available": n_available, "Ns": len(retained), "T": len(time), "N_consecutive_pairs": int(pair_mask.sum()), **diag,
                                     "N_rho_at_limit": int(fits["rho_at_limit"].sum()), "N_optimizer_failures": int((~fits["optimizer_success"]).sum()),
                                     "median_rho": float(fits["rho"].median()), "median_df": float(fits["df"].median()) if error_model == "student_t" else np.nan,
                                     "median_abs_gamma1": float(fits["gamma_1"].abs().median()) if error_model == "heteroscedastic" else np.nan})
    return pd.DataFrame(rows)


def run_partition_sensitivity(resolutions: Sequence[str], successful_members: Dict[str, list], pft_sites: Dict[str, list], variables: Sequence[str], data_dir: PathLike, obs_columns: Dict[str, str],
                              alpha_grid: Sequence[float] = (1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01), ess_floors: Sequence[float] = (0.10, 0.20, 0.30, 0.50),
                              error_model: str = "gaussian", rho_limit: float = 0.999, na_values: Sequence = (-9999, -999, 1.0e36)) -> pd.DataFrame:
    """Evaluate full-data variance partitions across fixed alpha values and legacy ESS floors; fit each site only once."""
    rows = []
    for resolution in resolutions:
        for pft, sites in pft_sites.items():
            for site in sites:
                for variable in variables:
                    print(f"Sensitivity {resolution} [{error_model}]: {site} {variable} ({pft})")
                    time, observation, simulations, pair_mask, retained, _, = load_site_arrays(site, variable, pft, successful_members, resolution, data_dir, obs_columns, na_values)
                    fits = _fit_members(observation, simulations, pair_mask, error_model, rho_limit)
                    loglik = fits["loglik"].to_numpy(dtype=float)
                    _, ess_untempered = calculate_tempered_weights(loglik, 1.0)

                    def add_row(kind, setting, weights, alpha_value, ess_target=np.nan):
                        diag = _weight_diagnostics(weights)
                        v_parameter, _ = _parameter_variance(simulations, weights)
                        v_residual, _ = _residual_variance(time, resolution, simulations, weights, fits)
                        total = v_parameter + v_residual
                        rows.append({"site": site, "PFT": pft, "variable": variable, "resolution": resolution, "error_model": error_model,
                                     "sensitivity_type": kind, "setting": setting, "alpha": float(alpha_value), "ESS_target": ess_target, "ESS_untempered": ess_untempered, **diag,
                                     "V_parameter": v_parameter, "V_residual": v_residual, "V_partition": total, "f_parameter": v_parameter / total, "f_residual": v_residual / total})

                    for alpha in alpha_grid:
                        weights, _ = calculate_tempered_weights(loglik, float(alpha))
                        add_row("fixed_alpha", f"alpha={alpha:g}", weights, float(alpha))
                    for floor in ess_floors:
                        weights, _, alpha_value, target, _ = adaptive_likelihood_weights(loglik, float(floor))
                        add_row("ESS_floor", f"ESS={floor:.0%}", weights, alpha_value, target)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Blocked predictive calibration of alpha
# -----------------------------------------------------------------------------

def _blocked_calibration_site(site: str, variable: str, pft: str, successful_members: Dict[str, list], resolution: str, data_dir: PathLike, obs_columns: Dict[str, str],
                              alpha_grid: Sequence[float], error_model: str, n_blocks: int, n_draws: int, rho_limit: float, na_values: Sequence, seed: int) -> pd.DataFrame:
    time, observation, simulations, _, retained, _ = load_site_arrays(site, variable, pft, successful_members, resolution, data_dir, obs_columns, na_values)
    if len(time) < n_blocks * 4:
        raise ValueError(f"{site} {variable} has too few {resolution} observations for {n_blocks}-block calibration")
    blocks = np.array_split(np.arange(len(time)), n_blocks)
    rows = []

    for block, test_idx in enumerate(blocks):
        train_mask = np.ones(len(time), dtype=bool)
        train_mask[test_idx] = False
        train_time, test_time = time[train_mask], time[test_idx]
        train_obs, test_obs = observation[train_mask], observation[test_idx]
        train_sims, test_sims = simulations[:, train_mask], simulations[:, test_idx]
        train_pairs = _consecutive_pair_mask(train_time, resolution)
        if train_pairs.sum() < 3:
            raise ValueError(f"Insufficient training lag pairs in block {block} for {site} {variable}")
        fits = _fit_members(train_obs, train_sims, train_pairs, error_model, rho_limit)
        fits["simulation"] = retained
        loglik = fits["loglik"].to_numpy(dtype=float)

        for a_idx, alpha in enumerate(alpha_grid):
            weights, train_ess = calculate_tempered_weights(loglik, float(alpha))
            rng = np.random.default_rng(np.random.SeedSequence([seed, block, sum(map(ord, site)), sum(map(ord, variable)), sum(map(ord, resolution))]))
            _, _, _, _, draws = _simulate_prediction(test_time, resolution, test_sims, weights, fits, n_draws, rng)
            score = _predictive_scores(test_obs, draws)
            obs_scale = float(np.std(train_obs, ddof=1))
            if not np.isfinite(obs_scale) or obs_scale <= np.finfo(float).eps:
                obs_scale = float(np.mean(np.abs(train_obs - np.mean(train_obs))))
            if not np.isfinite(obs_scale) or obs_scale <= np.finfo(float).eps:
                obs_scale = 1.0
            rows.append({"site": site, "PFT": pft, "variable": variable, "resolution": resolution, "error_model": error_model, "block": block, "alpha": float(alpha),
                         "train_ESS": train_ess, "train_ESS_fraction": train_ess / len(weights), "CRPS_scaled": score["CRPS"] / obs_scale, **score})
    return pd.DataFrame(rows)


def run_calibration_analysis(resolutions: Sequence[str], successful_members: Dict[str, list], pft_sites: Dict[str, list], variables: Sequence[str], data_dir: PathLike, obs_columns: Dict[str, str],
                             alpha_grid: Sequence[float] = (1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01), error_model: str = "gaussian", n_blocks: int = 5, n_draws: int = 1500,
                             rho_limit: float = 0.999, na_values: Sequence = (-9999, -999, 1.0e36), seed: int = 42) -> pd.DataFrame:
    """Return block-level out-of-sample scores for every site, alpha, and requested resolution."""
    tables = []
    for resolution in resolutions:
        for pft, sites in pft_sites.items():
            for site in sites:
                for variable in variables:
                    print(f"Calibrating {resolution} [{error_model}]: {site} {variable} ({pft})")
                    tables.append(_blocked_calibration_site(site, variable, pft, successful_members, resolution, data_dir, obs_columns, alpha_grid, error_model,
                                                           n_blocks, n_draws, rho_limit, na_values, seed))
    return pd.concat(tables, ignore_index=True)


def aggregate_calibration_scores(block_scores: pd.DataFrame) -> pd.DataFrame:
    """Aggregate equally weighted site-block scores within each PFT-variable-resolution-alpha combination."""
    keys = ["resolution", "PFT", "variable", "error_model", "alpha"]
    rows = []
    for key, g in block_scores.groupby(keys, sort=False):
        crps = g["CRPS"].to_numpy(dtype=float)
        scrps = g["CRPS_scaled"].to_numpy(dtype=float)
        rows.append({**dict(zip(keys, key)), "N_site_blocks": len(g), "N_sites": g["site"].nunique(), "mean_CRPS": float(np.mean(crps)),
                     "SE_CRPS": float(np.std(crps, ddof=1) / np.sqrt(len(crps))) if len(crps) > 1 else np.nan,
                     "mean_scaled_CRPS": float(np.mean(scrps)), "SE_scaled_CRPS": float(np.std(scrps, ddof=1) / np.sqrt(len(scrps))) if len(scrps) > 1 else np.nan,
                     "mean_coverage_95": float(g["coverage_95"].mean()), "mean_interval_width_95": float(g["interval_width_95"].mean()),
                     "mean_train_ESS": float(g["train_ESS"].mean()), "median_train_ESS": float(g["train_ESS"].median()), "mean_train_ESS_fraction": float(g["train_ESS_fraction"].mean())})
    return pd.DataFrame(rows).sort_values(["resolution", "PFT", "variable", "alpha"], ascending=[True, True, True, False]).reset_index(drop=True)


def select_alpha_one_se(calibration_summary: pd.DataFrame) -> pd.DataFrame:
    """Select the largest alpha whose mean CRPS lies within one SE of the minimum-CRPS alpha."""
    rows = []
    keys = ["resolution", "PFT", "variable", "error_model"]
    for key, g in calibration_summary.groupby(keys, sort=False):
        g = g.sort_values("alpha", ascending=False).copy()
        best_idx = g["mean_scaled_CRPS"].idxmin()
        best = g.loc[best_idx]
        threshold = float(best["mean_scaled_CRPS"] + (best["SE_scaled_CRPS"] if np.isfinite(best["SE_scaled_CRPS"]) else 0.0))
        eligible = g[g["mean_scaled_CRPS"] <= threshold + 1e-12]
        selected = eligible.loc[eligible["alpha"].idxmax()]
        rows.append({**dict(zip(keys, key)), "alpha_min_CRPS": float(best["alpha"]), "min_mean_CRPS": float(best["mean_CRPS"]), "min_mean_scaled_CRPS": float(best["mean_scaled_CRPS"]), "SE_at_min": float(best["SE_scaled_CRPS"]),
                     "one_SE_threshold": threshold, "alpha_selected": float(selected["alpha"]), "selected_mean_CRPS": float(selected["mean_CRPS"]), "selected_mean_scaled_CRPS": float(selected["mean_scaled_CRPS"]),
                     "selected_coverage_95": float(selected["mean_coverage_95"]), "selected_interval_width_95": float(selected["mean_interval_width_95"]),
                     "selected_mean_train_ESS": float(selected["mean_train_ESS"]), "selection_rule": "largest alpha within one SE of minimum mean CRPS"})
    return pd.DataFrame(rows)


def make_alpha_lookup(selected_alpha: pd.DataFrame) -> Dict[AlphaKey, float]:
    required = {"resolution", "PFT", "variable", "alpha_selected"}
    if not required.issubset(selected_alpha.columns):
        raise ValueError(f"selected_alpha must contain {sorted(required)}")
    lookup = {(r.resolution, r.PFT, r.variable): float(r.alpha_selected) for r in selected_alpha.itertuples(index=False)}
    if len(lookup) != len(selected_alpha):
        raise ValueError("Selected-alpha table contains duplicate resolution/PFT/variable combinations")
    return lookup


# -----------------------------------------------------------------------------
# Summaries and minimal outputs
# -----------------------------------------------------------------------------

SUMMARY_METRICS = ("alpha", "ESS_untempered", "ESS", "ESS_fraction", "max_weight", "N_95_weight", "weight_entropy_fraction", "CRPS", "coverage_95", "interval_width_95",
                   "V_parameter", "V_residual", "V_partition", "V_predictive", "f_parameter", "f_residual", "residual_bias")


def summarize_by_pft(site_summary: pd.DataFrame, group_extra: Sequence[str] = (), metrics: Iterable[str] = SUMMARY_METRICS) -> pd.DataFrame:
    group_cols = ["resolution", "PFT", "variable", *group_extra]
    rows = []
    for key, group in site_summary.groupby(group_cols, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key))
        row["N_sites"] = int(group["site"].nunique())
        for metric in metrics:
            if metric in group.columns:
                values = group[metric].dropna().to_numpy(dtype=float)
                if len(values):
                    row[f"{metric}_median"] = float(np.median(values))
                    row[f"{metric}_Q25"] = float(np.percentile(values, 25))
                    row[f"{metric}_Q75"] = float(np.percentile(values, 75))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_sensitivity(site_summaries: Sequence[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(site_summaries, ignore_index=True) if site_summaries else pd.DataFrame()


def save_core_outputs(output_dir: PathLike, primary_site: pd.DataFrame, primary_pft: pd.DataFrame, calibration_summary: pd.DataFrame, selected_alpha: pd.DataFrame, sensitivity_summary: pd.DataFrame,
                      primary_members: Optional[pd.DataFrame] = None, primary_predictions: Optional[pd.DataFrame] = None, save_audit_tables: bool = False):
    """Save only reporting tables by default; large member/prediction tables are optional."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary_site.to_csv(output_dir / "primary_site_uncertainty.csv", index=False)
    primary_pft.to_csv(output_dir / "primary_pft_uncertainty.csv", index=False)
    calibration_out = calibration_summary.merge(selected_alpha, on=["resolution", "PFT", "variable", "error_model"], how="left", validate="many_to_one")
    calibration_out["selected"] = np.isclose(calibration_out["alpha"], calibration_out["alpha_selected"])
    calibration_out.to_csv(output_dir / "alpha_calibration.csv", index=False)
    sensitivity_summary.to_csv(output_dir / "sensitivity_summary.csv", index=False)
    if save_audit_tables:
        if primary_members is not None:
            primary_members.to_parquet(output_dir / "primary_member_weights.parquet", index=False)
        if primary_predictions is not None:
            primary_predictions.to_parquet(output_dir / "primary_prediction_intervals.parquet", index=False)