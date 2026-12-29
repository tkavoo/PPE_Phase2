#!/usr/bin/env python3
"""Compute unweighted seasonal 1-KGE scores for NEE and ET."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import hydroeval as he


SITES = ["HARV", "ORNL", "BART", "BLAN", "SCBI", "SERC", "GRSM", "DELA"]
VARIABLES = {
    "NEE": ["NEE", "nee", "NEE_sim"],
    "ET": ["EFLX_LH_TOT", "ET", "EFLX_LH_TOT_sim"],
}
SEASONS = {
    "DJF": [12, 1, 2],
    "MAM": [3, 4, 5],
    "JJA": [6, 7, 8],
    "SON": [9, 10, 11],
}

DATA_DIR = Path(".")
OUTPUT_FILE = Path("./results/scores_long_kge2.csv")


def read_timeseries(path):
    df = pd.read_csv(path, index_col=0, parse_dates=[0])
    df.index = pd.to_datetime(df.index, errors="raise")
    return df.apply(pd.to_numeric, errors="coerce").sort_index()


def get_variable(df, variable):
    for column in VARIABLES[variable]:
        if column in df.columns:
            return df[column]
    raise KeyError(f"No {variable} column found. Tried {VARIABLES[variable]}")

def seasonal_score(simulated, observed):
    pair = pd.concat([simulated, observed], axis=1).dropna()

    if len(pair) < 2:
        return np.nan

    sim = pair.iloc[:, 0].to_numpy()
    obs = pair.iloc[:, 1].to_numpy()

    sim_std = np.std(sim)
    obs_std = np.std(obs)

    if sim_std == 0 or obs_std == 0:
        return np.nan

    r = np.corrcoef(sim, obs)[0, 1]
    alpha = sim_std / obs_std
    beta = (np.mean(sim) - np.mean(obs)) / obs_std

    kge_double_prime = 1.0 - np.sqrt(
        (r - 1.0) ** 2
        + (alpha - 1.0) ** 2
        + beta**2
    )

    return (
        1.0 - kge_double_prime
        if np.isfinite(kge_double_prime)
        else np.nan
    )

# def seasonal_score(simulated, observed):
#     pair = pd.concat([simulated, observed], axis=1).dropna()

#     if len(pair) < 2:
#         return np.nan

#     sim = pair.iloc[:, 0].to_numpy()
#     obs = pair.iloc[:, 1].to_numpy()

#     sim_mean = np.mean(sim)
#     obs_mean = np.mean(obs)

#     sim_std = np.std(sim)
#     obs_std = np.std(obs)

#     if sim_std == 0 or obs_std == 0:
#         return np.nan

#     # Correlation component
#     r = np.corrcoef(sim, obs)[0, 1]
#     g_corr = r - 1.0

#     # Symmetric variability component
#     var_scale = sim_std**2 + obs_std**2
#     g_var = (
#         (sim_std**2 - obs_std**2) / var_scale
#         if var_scale != 0 else np.nan
#     )

#     # RMS-normalized bias component
#     rms_scale = np.sqrt(obs_mean**2 + obs_std**2)
#     g_bias = (
#         (sim_mean - obs_mean) / rms_scale
#         if rms_scale != 0 else np.nan
#     )

#     kge4 = 1.0 - np.sqrt(
#         g_corr**2 +
#         g_var**2 +
#         g_bias**2
#     )

#     return (
#         1.0 - kge4
#         if np.isfinite(kge4)
#         else np.nan
#     )
    
def main():
    rows = []

    for site in SITES:
        obs = read_timeseries(DATA_DIR / f"{site}_Observed_f.csv")
        default = read_timeseries(DATA_DIR / f"{site}_Default.csv")

        # Daily dates must use the same format
        obs.index = pd.to_datetime(obs.index).normalize()
        default.index = pd.to_datetime(default.index).normalize()

        for variable in VARIABLES:
            predictions = read_timeseries(DATA_DIR / f"{site}_{variable}.csv")
            predictions.index = pd.to_datetime(predictions.index).normalize()

            sim_columns = [
                column for column in predictions
                if re.fullmatch(r"LHC\d{4}", str(column))
                and column != "LHC0000"
            ]

            simulations = pd.concat(
                [
                    get_variable(default, variable).rename("LHC0000"),
                    predictions[sim_columns],
                ],
                axis=1,
            )

            observed = get_variable(obs, variable).rename("obs")

            # Match exact dates and remove invalid observations
            aligned = pd.concat(
                [observed, simulations],
                axis=1,
                join="inner",
            )

            aligned = (
                aligned.replace([np.inf, -np.inf], np.nan)
                .dropna(subset=["obs"])
                .sort_index()
            )

            for season, months in SEASONS.items():
                season_data = aligned[
                    aligned.index.month.isin(months)
                ]

                for simulation in simulations.columns:
                    # Use only dates where both observation and simulation exist
                    paired = season_data[["obs", simulation]].dropna()

                    rows.append({
                        "site": site,
                        "variable": variable,
                        "simulation": simulation,
                        "compartment_type": "SEASON",
                        "compartment": season,
                        "n": len(paired),
                        "score": seasonal_score(
                            paired[simulation],
                            paired["obs"],
                        ),
                    })

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)
    print(f"Wrote {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
# def main():
#     rows = []

#     for site in SITES:
#         obs = read_timeseries(DATA_DIR / f"{site}_Observed_f.csv")
#         default = read_timeseries(DATA_DIR / f"{site}_Default.csv")

#         for variable in VARIABLES:
#             simulations = read_timeseries(DATA_DIR / f"{site}_{variable}.csv")
#             sim_columns = [
#                 column for column in simulations
#                 if re.fullmatch(r"LHC\d{4}", str(column)) and column != "LHC0000"
#             ]
#             simulations = pd.concat(
#                 [get_variable(default, variable).rename("LHC0000"), simulations[sim_columns]],
#                 axis=1,
#             )
#             observed = get_variable(obs, variable)

#             for season, months in SEASONS.items():
#                 mask = observed.index.month.isin(months)
#                 obs_season = observed.loc[mask]

#                 for simulation in simulations:
#                     rows.append({
#                         "site": site,
#                         "variable": variable,
#                         "simulation": simulation,
#                         "compartment_type": "SEASON",
#                         "compartment": season,
#                         "score": seasonal_score(simulations[simulation], obs_season),
#                     })

#     OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
#     pd.DataFrame(rows).to_csv(OUTPUT_FILE, index=False)
#     print(f"Wrote {OUTPUT_FILE}")


# if __name__ == "__main__":
#     main()
