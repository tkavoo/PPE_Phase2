from pathlib import Path

import numpy as np
import pandas as pd


RESULTS_DIR = Path(".")
PFTS = {
    "pft1": ("pft1_raw_scores.csv", "pft1_global_objective.csv"),
    "pft7": ("pft7_raw_scores.csv", "pft7_global_objective.csv"),
    "all": ("all_raw_scores.csv", "all_global_objective.csv"),
}

VARIABLES = ("NEE", "ET")
SEASONS = ("DJF", "MAM", "JJA", "SON")
VARIABLE_WEIGHTS = {"NEE": 0.50, "ET": 0.50}
SEASON_WEIGHTS = {"DJF": 0.10, "MAM": 0.35, "JJA": 0.40, "SON": 0.15}

DEFAULT_SIMULATION = "LHC0000"
IQR_K = 3.0
W_MEAN = 0.70
W_TAIL = 0.30
TAIL_FRACTION = 0.25
NEAR_OPTIMAL_TOLERANCE = 0.02
BEHAVIORAL_FRACTION = 0.10

variable_scores_store = {}
season_scores_store = {}
global_scores_store = {}
variable_skill_store = {}
site_skill_store = {}
season_skill_store = {}
season_detail_store = {}
best_sim_store = {}
candidate_sims_store = {}
top10_sims_store = {}


def summarize_sites(selected_loss, default_loss, variable_weights):
    """Summarize selected-versus-default skill for every site and variable."""
    sites = default_loss.index.get_level_values("site").unique()
    summary = pd.DataFrame(index=sites)
    for variable in VARIABLES:
        default_kge = 1 - default_loss[variable]
        selected_kge = 1 - selected_loss[variable]
        summary[f"default_kge_{variable}"] = default_kge
        summary[f"selected_kge_{variable}"] = selected_kge
        summary[f"delta_kge_{variable}"] = selected_kge - default_kge
        summary[f"skill_{variable}_pct"] = 100 * (1 - selected_loss[variable] / default_loss[variable])

    summary["default_mean_kge"] = sum(variable_weights[v] * summary[f"default_kge_{v}"] for v in VARIABLES)
    summary["selected_mean_kge"] = sum(variable_weights[v] * summary[f"selected_kge_{v}"] for v in VARIABLES)
    summary["delta_mean_kge"] = summary["selected_mean_kge"] - summary["default_mean_kge"]
    summary["overall_skill_pct"] = sum(variable_weights[v] * summary[f"skill_{v}_pct"] for v in VARIABLES)
    return summary.rename_axis("site").reset_index()


def summarize_seasons(df, best_sim, variable_weights):
    """Return detailed and aggregated seasonal skill relative to the default."""
    selected = df.loc[df["simulation"].isin([DEFAULT_SIMULATION, best_sim])]
    detail = selected.pivot(index=["site", "variable", "compartment"], columns="simulation", values="score")
    detail = detail.rename(columns={DEFAULT_SIMULATION: "default_loss", best_sim: "selected_loss"})
    if detail[["default_loss", "selected_loss"]].isna().any().any():
        raise ValueError("Selected or default seasonal scores are incomplete.")
    if detail["default_loss"].le(0).any():
        raise ValueError("Seasonal skill requires positive default losses.")

    detail["default_kge"] = 1 - detail["default_loss"]
    detail["selected_kge"] = 1 - detail["selected_loss"]
    detail["delta_kge"] = detail["selected_kge"] - detail["default_kge"]
    detail["relative_loss"] = detail["selected_loss"] / detail["default_loss"]
    detail["skill_pct"] = 100 * (1 - detail["relative_loss"])

    grouped = detail.groupby(["compartment", "variable"]).mean(numeric_only=True)
    summary = pd.DataFrame(index=SEASONS)
    for variable in VARIABLES:
        values = grouped.xs(variable, level="variable").reindex(SEASONS)
        summary[f"default_kge_{variable}"] = values["default_kge"]
        summary[f"selected_kge_{variable}"] = values["selected_kge"]
        summary[f"delta_kge_{variable}"] = values["delta_kge"]
        summary[f"skill_{variable}_pct"] = values["skill_pct"]

    summary["default_mean_kge"] = sum(variable_weights[v] * summary[f"default_kge_{v}"] for v in VARIABLES)
    summary["selected_mean_kge"] = sum(variable_weights[v] * summary[f"selected_kge_{v}"] for v in VARIABLES)
    summary["delta_mean_kge"] = summary["selected_mean_kge"] - summary["default_mean_kge"]
    summary["overall_skill_pct"] = sum(variable_weights[v] * summary[f"skill_{v}_pct"] for v in VARIABLES)

    detail = detail.reset_index().rename(columns={"compartment": "season"})
    detail["season_order"] = detail["season"].map({season: i for i, season in enumerate(SEASONS)})
    detail = detail.sort_values(["season_order", "variable", "site"]).drop(columns="season_order")
    return summary.rename_axis("season").reset_index(), detail


def analyze_pft(pft, input_path, output_path):
    """Apply Eqs. (1)-(5) and select one robust cross-site PPE simulation."""
    raw = pd.read_csv(input_path)
    required = {"site", "simulation", "variable", "compartment_type", "compartment", "score"}
    if missing := required.difference(raw.columns):
        raise ValueError(f"{input_path.name} is missing columns: {sorted(missing)}")

    labels = ["site", "simulation", "variable", "compartment_type", "compartment"]
    raw[labels] = raw[labels].apply(lambda x: x.astype("string").str.strip())
    raw[["variable", "compartment_type", "compartment"]] = raw[
        ["variable", "compartment_type", "compartment"]
    ].apply(lambda x: x.str.upper())
    raw["score"] = pd.to_numeric(raw["score"], errors="coerce")

    df = raw.loc[
        raw["compartment_type"].eq("SEASON")
        & raw["variable"].isin(VARIABLES)
        & raw["compartment"].isin(SEASONS)
    ].copy()
    keys = ["simulation", "site", "variable", "compartment"]
    if df.empty or df.duplicated(keys).any():
        raise ValueError(f"{input_path.name} has no valid seasonal data or has duplicate cells.")
    if (df["score"].dropna() < 0).any():
        raise ValueError("Eq. (1) loss values must be non-negative.")
    df.loc[~np.isfinite(df["score"]), "score"] = np.nan

    sites = sorted(df["site"].unique())
    simulations = sorted(df["simulation"].unique())
    rows = pd.MultiIndex.from_product([simulations, sites], names=["simulation", "site"])
    components = pd.MultiIndex.from_product([VARIABLES, SEASONS], names=["variable", "compartment"])
    component_wide = df.pivot(index=["simulation", "site"], columns=["variable", "compartment"], values="score")
    component_wide = component_wide.reindex(index=rows, columns=components)

    complete = component_wide.notna().all(axis=1).groupby(level="simulation").all()
    complete_ids = complete.index[complete]
    if DEFAULT_SIMULATION not in complete_ids:
        raise ValueError(f"{DEFAULT_SIMULATION} is incomplete in {input_path.name}.")
    component_wide = component_wide.loc[pd.IndexSlice[complete_ids, :], :]

    # Eq. (1): input loss is l = 1 - KGE'' for each variable and season.
    # Eq. (2): apply the prescribed seasonal weights within each variable.
    seasonal_weights = pd.Series({(v, q): SEASON_WEIGHTS[q] for v in VARIABLES for q in SEASONS}).reindex(components)

    # Eq. (3): retain one seasonally weighted loss for every site-variable pair.
    variable_scores = component_wide.mul(seasonal_weights, axis="columns").T.groupby(level="variable", sort=False).sum().T
    variable_scores = variable_scores.stack().rename("variable_objective").reset_index()

    # Eq. (4): outer-IQR screening at each site-variable pair; one flagged cell removes the simulation.
    ppe_variable = variable_scores.loc[variable_scores["simulation"].ne(DEFAULT_SIMULATION)].copy()
    quartiles = ppe_variable.groupby(["site", "variable"])["variable_objective"].quantile([0.25, 0.75]).unstack()
    iqr = quartiles[0.75] - quartiles[0.25]
    bounds = pd.DataFrame({"lower": quartiles[0.25] - IQR_K * iqr, "upper": quartiles[0.75] + IQR_K * iqr})
    screened = ppe_variable.join(bounds, on=["site", "variable"])
    outlier = ~screened["variable_objective"].between(screened["lower"], screened["upper"])
    removed_ids = screened.loc[outlier, "simulation"].unique()
    retained_ids = ppe_variable.loc[~ppe_variable["simulation"].isin(removed_ids), "simulation"].unique()
    kept_ids = np.append(retained_ids, DEFAULT_SIMULATION)

    variable_scores = variable_scores.loc[variable_scores["simulation"].isin(kept_ids)].copy()
    season_scores = df.loc[df["simulation"].isin(kept_ids), keys + ["score"]].rename(columns={"score": "season_score"})
    cell_columns = pd.MultiIndex.from_product([VARIABLES, sites], names=["variable", "site"])
    variable_wide = variable_scores.pivot(index="simulation", columns=["variable", "site"], values="variable_objective")
    variable_wide = variable_wide.reindex(columns=cell_columns)
    ppe_wide = variable_wide.loc[retained_ids]
    n_ppe = len(ppe_wide)
    n_sites = len(sites)
    if n_ppe == 0:
        raise ValueError(f"No PPE simulations survived screening for {pft}.")

    # Eq. (5): default-normalized mean plus upper-tail loss, calculated separately
    # for NEE and ET and then combined using equal variable weights. Minimize J:
    # J = 0 is ideal, J = 1 matches the default, and J > 1 is worse than default.
    default_loss = variable_wide.loc[DEFAULT_SIMULATION]
    if default_loss.le(0).any():
        bad = [f"{v}:{s}" for v, s in default_loss.index[default_loss.le(0)]]
        raise ValueError(f"Default-normalized Eq. (5) requires positive losses; invalid cells: {bad}")

    relative = ppe_wide.div(default_loss, axis="columns")
    n_tail = max(1, int(np.ceil(TAIL_FRACTION * n_sites)))
    variable_mean = pd.DataFrame({v: relative[v].mean(axis=1) for v in VARIABLES})
    variable_tail = pd.DataFrame({v: relative[v].apply(lambda row: row.nlargest(n_tail).mean(), axis=1) for v in VARIABLES})
    variable_objective = W_MEAN * variable_mean + W_TAIL * variable_tail
    variable_weights = pd.Series(VARIABLE_WEIGHTS).reindex(VARIABLES)
    overall_score = variable_objective.mul(variable_weights, axis="columns").sum(axis=1)

    worst_cell = ppe_wide.idxmax(axis=1)
    worst_relative_cell = relative.idxmax(axis=1)
    scores = pd.DataFrame({
        "mean": ppe_wide.mean(axis=1),
        "median": ppe_wide.median(axis=1),
        "worst_site": ppe_wide.max(axis=1),
        "worst_site_id": worst_cell.map(lambda cell: cell[1]),
        "worst_variable": worst_cell.map(lambda cell: cell[0]),
        "mean_relative": variable_mean.mul(variable_weights, axis="columns").sum(axis=1),
        "tail_relative": variable_tail.mul(variable_weights, axis="columns").sum(axis=1),
        "worst_relative": relative.max(axis=1),
        "worst_relative_site": worst_relative_cell.map(lambda cell: cell[1]),
        "worst_relative_variable": worst_relative_cell.map(lambda cell: cell[0]),
        "n_degraded": relative.gt(1).sum(axis=1),
        "score": overall_score,
    })
    for variable in VARIABLES:
        scores[f"mean_relative_{variable}"] = variable_mean[variable]
        scores[f"tail_relative_{variable}"] = variable_tail[variable]
        scores[f"objective_{variable}"] = variable_objective[variable]
        scores[f"mean_kge_{variable}"] = 1 - ppe_wide[variable].mean(axis=1)
        scores[f"delta_mean_kge_{variable}"] = scores[f"mean_kge_{variable}"] - (1 - default_loss[variable].mean())
        scores[f"skill_{variable}_pct"] = 100 * (1 - variable_mean[variable])
        scores[f"tail_skill_{variable}_pct"] = 100 * (1 - variable_tail[variable])

    scores["mean_kge"] = 1 - scores["mean"]
    scores["delta_mean_kge"] = scores["mean_kge"] - (1 - default_loss.mean())
    scores["overall_skill_pct"] = 100 * (1 - scores["mean_relative"])
    scores["tail_skill_pct"] = 100 * (1 - scores["tail_relative"])
    scores["objective_reduction_pct"] = 100 * (1 - scores["score"])

    scores["mean_rank"] = scores["mean"].rank(method="average")
    scores["score_rank"] = scores["score"].rank(method="average")
    score_limit = (1 + NEAR_OPTIMAL_TOLERANCE) * scores["score"].min()
    scores["near_optimal_2pct"] = scores["score"].le(score_limit)

    n_behavioral = max(1, int(np.ceil(BEHAVIORAL_FRACTION * n_ppe)))
    ordered = scores.reset_index().sort_values(["score", "mean_relative", "tail_relative", "simulation"], kind="mergesort")
    behavioral_ids = ordered.head(n_behavioral)["simulation"]
    behavioral_limit = ordered.iloc[n_behavioral - 1]["score"]
    scores["behavioral_top10pct"] = scores.index.isin(behavioral_ids)

    candidates = scores.loc[scores["near_optimal_2pct"]].sort_values(
        ["score", "mean_relative", "tail_relative"], kind="mergesort"
    )
    best_sim = scores["score"].idxmin()
    scores["selected"] = scores.index == best_sim

    default_worst_cell = default_loss.idxmax()
    default_data = {
        "mean": default_loss.mean(),
        "median": default_loss.median(),
        "worst_site": default_loss.max(),
        "worst_site_id": default_worst_cell[1],
        "worst_variable": default_worst_cell[0],
        "mean_relative": 1.0,
        "tail_relative": 1.0,
        "worst_relative": 1.0,
        "worst_relative_site": pd.NA,
        "worst_relative_variable": pd.NA,
        "n_degraded": 0,
        "score": 1.0,
        "mean_kge": 1 - default_loss.mean(),
        "delta_mean_kge": 0.0,
        "overall_skill_pct": 0.0,
        "tail_skill_pct": 0.0,
        "objective_reduction_pct": 0.0,
        "mean_rank": np.nan,
        "score_rank": np.nan,
        "near_optimal_2pct": False,
        "behavioral_top10pct": False,
        "selected": False,
    }
    for variable in VARIABLES:
        default_data[f"mean_relative_{variable}"] = 1.0
        default_data[f"tail_relative_{variable}"] = 1.0
        default_data[f"objective_{variable}"] = 1.0
        default_data[f"mean_kge_{variable}"] = 1 - default_loss[variable].mean()
        default_data[f"delta_mean_kge_{variable}"] = 0.0
        default_data[f"skill_{variable}_pct"] = 0.0
        default_data[f"tail_skill_{variable}_pct"] = 0.0

    default = pd.DataFrame(default_data, index=[DEFAULT_SIMULATION])
    default.index.name = "simulation"
    output = pd.concat([scores, default], sort=False)
    output.index.name = "simulation"
    output["is_default"] = output.index == DEFAULT_SIMULATION
    output["n_sites"] = n_sites
    output["n_variables"] = len(VARIABLES)
    output["n_tail_sites"] = n_tail
    output["n_retained_ppe"] = n_ppe
    output = output.reset_index().sort_values(
        ["selected", "is_default", "score"], ascending=[False, False, True], kind="mergesort"
    )
    # Variable-specific objective scores for sensitivity analysis
    output["score_NEE"] = output["objective_NEE"]
    output["score_ET"] = output["objective_ET"]
    
    # Verify the overall score remains the weighted combination
    assert np.allclose(
        output["score"],
        0.50 * output["score_NEE"] + 0.50 * output["score_ET"],
        rtol=1e-12,
        atol=1e-12
    )
    output.to_csv(output_path, index=False)

    selected_loss = ppe_wide.loc[best_sim]
    variable_summary = pd.DataFrame(index=VARIABLES)
    for variable in VARIABLES:
        variable_summary.loc[variable, "default_mean_kge"] = 1 - default_loss[variable].mean()
        variable_summary.loc[variable, "selected_mean_kge"] = 1 - selected_loss[variable].mean()
        variable_summary.loc[variable, "delta_mean_kge"] = selected_loss[variable].rsub(default_loss[variable]).mean()
        variable_summary.loc[variable, "mean_skill_pct"] = 100 * (1 - variable_mean.at[best_sim, variable])
        variable_summary.loc[variable, "tail_skill_pct"] = 100 * (1 - variable_tail.at[best_sim, variable])
        variable_summary.loc[variable, "objective"] = variable_objective.at[best_sim, variable]
        variable_summary.loc[variable, "degraded_sites"] = relative.loc[best_sim, variable].gt(1).sum()
    variable_summary["degraded_sites"] = variable_summary["degraded_sites"].astype(int)
    variable_summary = variable_summary.rename_axis("variable").reset_index()

    site_summary = summarize_sites(selected_loss, default_loss, variable_weights)
    season_summary, season_detail = summarize_seasons(df, best_sim, variable_weights)
    for table in (variable_summary, site_summary, season_summary, season_detail):
        table.insert(0, "simulation", best_sim)
        table.insert(0, "pft", pft.upper())

    variable_summary.to_csv(output_path.with_name(f"{pft}_selected_variable_skill.csv"), index=False)
    site_summary.to_csv(output_path.with_name(f"{pft}_selected_site_skill.csv"), index=False)
    season_summary.to_csv(output_path.with_name(f"{pft}_selected_season_skill.csv"), index=False)
    season_detail.to_csv(output_path.with_name(f"{pft}_selected_season_detail.csv"), index=False)

    cell_ranks = ppe_wide.rank(axis=0, method="average", ascending=True)
    cell_percentiles = (cell_ranks - 0.5) / n_ppe
    cell_check = pd.DataFrame({
        "loss": ppe_wide.loc[best_sim],
        "default_loss": default_loss,
        "relative_loss": relative.loc[best_sim],
        "cell_rank": cell_ranks.loc[best_sim].astype(int),
        "cell_percentile": cell_percentiles.loc[best_sim],
    })
    cell_check["improvement_pct"] = 100 * (1 - cell_check["relative_loss"])
    cell_output = cell_check.reset_index()
    cell_output.insert(0, "simulation", best_sim)
    cell_output.insert(0, "pft", pft.upper())
    cell_output.to_csv(output_path.with_name(f"{pft}_selected_site_variable_skill.csv"), index=False)

    print(f"\n{pft.upper()} | robust selection (minimize J)")
    print(
        f"Screening: {len(simulations) - 1} initial, {len(complete_ids) - 1} complete, "
        f"{int(outlier.sum())} outlier site-variable scores, {len(removed_ids)} simulations removed, "
        f"{n_ppe} retained"
    )
    print(
        f"Selection: {best_sim}; J={scores.at[best_sim, 'score']:.4f} "
        f"(rank 1/{n_ppe}); near-optimal={len(candidates)}; "
        f"top-10% cutoff={behavioral_limit:.4f}; tail={n_tail} sites/variable"
    )
    print(
        f"Overall: mean KGE'' {1 - default_loss.mean():.3f} -> {scores.at[best_sim, 'mean_kge']:.3f} "
        f"(delta={scores.at[best_sim, 'delta_mean_kge']:+.3f}); "
        f"mean skill={scores.at[best_sim, 'overall_skill_pct']:+.2f}%; "
        f"tail skill={scores.at[best_sim, 'tail_skill_pct']:+.2f}%; "
        f"J reduction={scores.at[best_sim, 'objective_reduction_pct']:+.2f}%; "
        f"degraded cells={int(scores.at[best_sim, 'n_degraded'])}/{n_sites * len(VARIABLES)}"
    )

    print("\nVariable performance:")
    columns = ["default_mean_kge", "selected_mean_kge", "delta_mean_kge", "mean_skill_pct", "tail_skill_pct", "objective", "degraded_sites"]
    print(variable_summary.set_index("variable")[columns].round(3).to_string())

    print("\nSite skill relative to default (%):")
    columns = ["skill_NEE_pct", "skill_ET_pct", "overall_skill_pct"]
    print(site_summary.set_index("site")[columns].round(2).to_string())

    print("\nSeasonal skill relative to default (%):")
    columns = ["skill_NEE_pct", "skill_ET_pct", "overall_skill_pct", "delta_mean_kge"]
    print(season_summary.set_index("season")[columns].round(3).to_string())

    print("\nNear-optimal simulations:")
    columns = ["score", "objective_NEE", "objective_ET", "overall_skill_pct", "tail_skill_pct", "n_degraded"]
    print(candidates[columns].round(4).to_string())
    print(f"\nSaved: {output_path.name} and selected variable, site, site-variable, season, and seasonal-detail CSV files")

    variable_scores_store[pft] = variable_scores
    season_scores_store[pft] = season_scores
    global_scores_store[pft] = output
    variable_skill_store[pft] = variable_summary
    site_skill_store[pft] = site_summary
    season_skill_store[pft] = season_summary
    season_detail_store[pft] = season_detail
    best_sim_store[pft] = best_sim
    candidate_sims_store[pft] = candidates.index.tolist()
    top10_sims_store[pft] = behavioral_ids.tolist()
    return output


def main():
    if set(VARIABLE_WEIGHTS) != set(VARIABLES) or not np.isclose(sum(VARIABLE_WEIGHTS.values()), 1.0):
        raise ValueError("Variable weights must cover VARIABLES and sum to 1.")
    if not np.isclose(sum(SEASON_WEIGHTS.values()), 1.0):
        raise ValueError("Season weights must sum to 1.")
    if not np.isclose(W_MEAN + W_TAIL, 1.0):
        raise ValueError("Eq. (5) mean and tail weights must sum to 1.")
    if not 0 < TAIL_FRACTION <= 1:
        raise ValueError("TAIL_FRACTION must be in (0, 1].")
    for pft, (input_file, output_file) in PFTS.items():
        analyze_pft(pft, RESULTS_DIR / input_file, RESULTS_DIR / output_file)


if __name__ == "__main__":
    main()