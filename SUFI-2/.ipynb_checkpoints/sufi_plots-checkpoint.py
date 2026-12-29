"""Manuscript and supplementary figures from reproducible SUFI outputs.

Original figure implementations from notebook cells 32, 33, 47, 59, 65, 76, 78.
No parameter optimization or uncertainty estimation is performed here.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import ScalarFormatter

def plot_sensitivity(output_root, category_file):
    TOP_N = 20
    VALUE_COL = "sensitivity"
    DIR_COL = "sampling_direction"
    DEFAULT_COLOR = "#1f4e79"
    MULTIPLE_COLOR = "#6c757d"

    OUTPUT_FILE = output_root / "figures/PPE_Phase2_Figure_5.png"
    CATEGORY_FILE = category_file

    DATASETS = {
        "PFT 1": output_root / "pft1_sufi-2/pft1_score_sensitivity_rev.csv",
        "PFT 7": output_root / "pft7_sufi-2/pft7_score_sensitivity_rev.csv",
    }

    parameter_groups = {
        "ACCLIM_SF": ["vcmaxse_sf", "jmaxse_sf", "tpuse_sf"],
        "RF_LS": ["rf_l1s1_bgc", "rf_l2s1_bgc", "rf_l3s2_bgc"],
        "TAU": ["tau_s1", "tau_s2", "tau_s3"],
        "KCN": ["kc_nonmyc", "kn_nonmyc", "akc_active", "akn_active", "ekc_active", "ekn_active"],
        "RF_SS": ["rf_s2s1_bgc", "rf_s2s3_bgc", "rf_s3s1_bgc"],
        "RF_CWD": ["rf_cwdl2_bgc", "rf_cwdl3_bgc"],
    }
    group_set = set(parameter_groups.keys())

    cat_df = pd.read_csv(CATEGORY_FILE).dropna(subset=["param", "cat"])
    param_map = dict(zip(cat_df["param"].str.strip().str.lower(), cat_df["cat"].str.strip()))
    color_map = cat_df.dropna(subset=["color"]).drop_duplicates("cat").set_index("cat")["color"].to_dict()
    color_map.update({"Multiple processes": MULTIPLE_COLOR, "Unclassified": DEFAULT_COLOR})


    def get_category(name):
        clean_name = str(name).strip()
        if clean_name in parameter_groups:
            cats = {param_map.get(m.lower()) for m in parameter_groups[clean_name]} - {None}
            return list(cats)[0] if len(cats) == 1 else "Multiple processes"
        return param_map.get(clean_name.lower(), "Unclassified")


    def prep_data(filepath, exclude=None):
        df = pd.read_csv(filepath)[[DIR_COL, VALUE_COL]].copy()
        df[DIR_COL] = df[DIR_COL].str.strip()
        df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
        df = df.dropna().set_index(DIR_COL)

        extracted = None
        if exclude and exclude in df.index:
            extracted = df.loc[[exclude]].copy()
            df = df.drop(index=exclude)

        top = df.nlargest(TOP_N, VALUE_COL).index.tolist()
        groups = [g for g in parameter_groups if g in df.index]
        selected = list(dict.fromkeys(top + groups))

        plot_df = df.loc[selected].copy()
        for d in [plot_df, extracted]:
            if d is not None:
                d["is_group"] = d.index.isin(group_set)
                d["category"] = [get_category(name) for name in d.index]
                d["color"] = d["category"].map(color_map).fillna(DEFAULT_COLOR)

        plot_df = plot_df.sort_values(VALUE_COL)
        plot_df["y"] = np.arange(len(plot_df))
        return plot_df, extracted


    def draw_panel(ax, df, title=""):
        x_min, x_max = df[VALUE_COL].min(), df[VALUE_COL].max()
        span = max(x_max - x_min, 0.05 * max(abs(x_max), 1.0))
        x_left = x_min - 0.08 * span
        x_right = x_max + 0.30 * span
        offset = 0.025 * span

        ax.hlines(df["y"], x_left, df[VALUE_COL], colors=df["color"], lw=1.2, alpha=0.85, zorder=1)
    
        ind = df[~df["is_group"]]
        grp = df[df["is_group"]]
        ax.scatter(ind[VALUE_COL], ind["y"], c=ind["color"], s=55, marker="o", edgecolors="k", lw=0.4, zorder=3)
        ax.scatter(grp[VALUE_COL], grp["y"], c=grp["color"], s=70, marker="D", edgecolors="k", lw=0.5, zorder=4)


        ax.set_yticks(df["y"])
        ax.set_yticklabels(df.index, fontsize=9.5)
        for lbl, name in zip(ax.get_yticklabels(), df.index):
            if name in group_set:
                lbl.set_fontweight("bold")

        ax.set_xlim(x_left, x_right)
        ax.set_ylim(-0.7, len(df) - 0.3)
        ax.set_xlabel(r"$S_x=\mathrm{mean}\left|\Delta g/\Delta a_x\right|$", fontsize=10.5)
        ax.set_title(title, fontsize=11, pad=10)
        ax.grid(axis="x", ls="--", lw=0.6, alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)


    pft1_df, _ = prep_data(DATASETS["PFT 1"])
    pft7_df, _ = prep_data(DATASETS["PFT 7"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 6), constrained_layout=True)

    draw_panel(ax1, pft1_df, title="(a) Needleleaf Evergreen Temperate")

    draw_panel(ax2, pft7_df, title="(b) Broadleaf Deciduous Temperate")

    all_categories = pd.concat([pft1_df, pft7_df])["category"].drop_duplicates()

    shape_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="0.65", markeredgecolor="k", ms=7, label="Independently perturbed"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="0.65", markeredgecolor="k", ms=7, label="Jointly perturbed"),
    ]
    cat_handles = [
        Line2D([0], [0], marker="s", color="none", markerfacecolor=color_map.get(cat, DEFAULT_COLOR), ms=7, label=cat)
        for cat in all_categories
    ]

    ax2.legend(
        handles=shape_handles + cat_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="0.85",
        fontsize=8.5,
        labelspacing=0.5,
        handletextpad=0.5,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=300)
    plt.show()
    plt.close(fig)


def plot_regression(output_root, category_file):
    TOP_N = 20
    VALUE_COL, DIR_COL = "standardized_coefficient", "sampling_direction"
    DEFAULT_COLOR, MULTIPLE_COLOR = "#1f4e79", "#6c757d"
    OUTPUT_FILE = output_root / "figures/PPE_Phase2_Figure_6.png"
    CATEGORY_FILE = category_file

    ROWS = {"Needleleaf Evergreen Temperate": "pft1", "Broadleaf Deciduous Temperate": "pft7"}
    OBJECTIVES = {"Joint ET–NEE": "", "ET": "_ET", "NEE": "_NEE"}

    parameter_groups = {
        "ACCLIM_SF": ["vcmaxse_sf", "jmaxse_sf", "tpuse_sf"],
        "RF_LS": ["rf_l1s1_bgc", "rf_l2s1_bgc", "rf_l3s2_bgc"],
        "TAU": ["tau_s1", "tau_s2", "tau_s3"],
        "KCN": ["kc_nonmyc", "kn_nonmyc", "akc_active", "akn_active", "ekc_active", "ekn_active"],
        "RF_SS": ["rf_s2s1_bgc", "rf_s2s3_bgc", "rf_s3s1_bgc"],
        "RF_CWD": ["rf_cwdl2_bgc", "rf_cwdl3_bgc"],
    }
    ALIASES = {
        "bgc_rf_l1s1": "rf_l1s1_bgc", "bgc_rf_l2s1": "rf_l2s1_bgc", "bgc_rf_l3s2": "rf_l3s2_bgc",
        "bgc_tau_s1": "tau_s1", "bgc_tau_s2": "tau_s2", "bgc_tau_s3": "tau_s3",
        "bgc_rf_s2s1": "rf_s2s1_bgc", "bgc_rf_s2s3": "rf_s2s3_bgc", "bgc_rf_s3s1": "rf_s3s1_bgc",
        "rf_cwdl2": "rf_cwdl2_bgc", "bgc_rf_cwdl3": "rf_cwdl3_bgc",
    }

    cat_df = pd.read_csv(CATEGORY_FILE).dropna(subset=["param", "cat"]).copy()
    cat_df["param"] = cat_df["param"].astype(str).str.strip().str.lower()
    cat_df["cat"] = cat_df["cat"].astype(str).str.strip()
    param_map = cat_df.set_index("param")["cat"].to_dict()
    color_map = cat_df.dropna(subset=["color"]).drop_duplicates("cat").set_index("cat")["color"].to_dict()
    color_map.update({"Multiple processes": MULTIPLE_COLOR, "Unclassified": DEFAULT_COLOR})

    def get_category(name):
        if name in parameter_groups:
            cats = {param_map.get(member.lower(), param_map.get(ALIASES.get(member, "").lower())) for member in parameter_groups[name]} - {None}
            return next(iter(cats)) if len(cats) == 1 else "Multiple processes"
        return param_map.get(name.lower(), param_map.get(ALIASES.get(name, name).lower(), "Unclassified"))

    regression_data = {}
    for heading, pft in ROWS.items():
        series = {}
        for objective, suffix in OBJECTIVES.items():
            df = pd.read_csv(output_root / f"{pft}_sufi-2" / f"{pft}_score{suffix}_regression.csv", usecols=[DIR_COL, VALUE_COL])
            df[DIR_COL] = df[DIR_COL].astype(str).str.strip()
            df[VALUE_COL] = pd.to_numeric(df[VALUE_COL], errors="coerce")
            series[objective] = df.dropna(subset=[VALUE_COL]).set_index(DIR_COL)[VALUE_COL]

        combined = pd.concat(series, axis=1)
        combined["joint_abs"] = combined["Joint ET–NEE"].abs()
        combined = combined.sort_values("joint_abs", ascending=False).head(TOP_N).sort_values("joint_abs").copy()
        combined["category"] = combined.index.map(get_category)
        combined["color"] = combined["category"].map(color_map).fillna(DEFAULT_COLOR)
        regression_data[heading] = combined

    xlim = 1.15 * max(df[list(OBJECTIVES)].abs().max().max() for df in regression_data.values())

    fig = plt.figure(figsize=(20 / 2.54, 16 / 2.54), layout="constrained")
    for i, (subfig, (heading, df)) in enumerate(zip(fig.subfigures(2, 1), regression_data.items())):
        subfig.suptitle(heading, fontsize=12)
        axes = subfig.subplots(1, 3, sharey=True)
        y = np.arange(len(df))
        is_group = df.index.isin(parameter_groups)

        for j, (ax, objective) in enumerate(zip(axes, OBJECTIVES)):
            ax.axvline(0, color="0.45", lw=0.9, zorder=1)
            ax.hlines(y, 0, df[objective], colors=df["color"].tolist(), lw=1.3, alpha=0.85, zorder=2)
            for mask, marker, size in [(~is_group, "o", 52), (is_group, "D", 65)]:
                ax.scatter(df.loc[mask, objective], y[mask], c=df.loc[mask, "color"].tolist(), s=size, marker=marker, edgecolors="k", lw=0.45, zorder=3)

            ax.set(xlim=(-xlim, xlim), ylim=(-0.7, len(df) - 0.3))
            ax.grid(ls="--", lw=0.6, alpha=0.35)
            ax.set_axisbelow(True)
            ax.set_xlabel("Standardized coefficient (β)", fontsize=8.5)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="x", labelsize=8)
            ax.text(0.97, 0.04, f"({chr(97 + 3 * i + j)})", transform=ax.transAxes, ha="right", va="bottom", fontsize=10, zorder=4)

            if i == 0:
                ax.set_title(objective, fontsize=10, pad=10)
            if j == 0:
                ax.set_yticks(y, df.index, fontsize=8)
                for label, grouped in zip(ax.get_yticklabels(), is_group):
                    if grouped:
                        label.set_fontweight("bold")
            else:
                ax.tick_params(axis="y", left=False, labelleft=False)


    all_categories = pd.concat([df["category"] for df in regression_data.values()]).drop_duplicates()
    shape_handles = [
        Line2D([], [], marker=marker, color="none", markerfacecolor="0.65", markeredgecolor="k", ms=7, label=label)
        for marker, label in [("o", "Independently perturbed"), ("D", "Jointly perturbed")]
    ]
    cat_handles = [Line2D([], [], marker="s", color="none",
                          markerfacecolor=color_map.get(cat, DEFAULT_COLOR), ms=7, label=cat) for cat in all_categories]
    fig.legend(handles=shape_handles + cat_handles, loc="lower center",
               bbox_to_anchor=(0.5, -0.06), ncol=6, frameon=False, fontsize=8,
               labelspacing=0.5, handletextpad=0.4, columnspacing=0.8)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_FILE.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)


def plot_parameter_ranges(output_root):
    OUT_ROOT = output_root
    FIG_PATH = OUT_ROOT / "figures/PPE_Phase2_Figure_10.png"
    N_COLS = 7
    BAND_ALPHA, BAND_HALFWIDTH = 0.20, 0.065

    COL_DEFAULT, COL_OUTSIDE = "red", "0.85"

    # Forest label, updated-range color, optimized marker, default x, optimized x
    PFTS = {
        "pft1": ("Needleleaf", "#0072B2", "s", -0.32, -0.15),
        "pft7": ("Broadleaf", "#8C6D00", "D", 0.15, 0.32),
    }
    RENAME = {
        "current_lo": "prior_min", "current_hi": "prior_max", "default_value": "default",
        "updated_lo": "posterior_min", "updated_hi": "posterior_max", "best_value": "posterior",
    }
    FIELDS = ("default", "prior_min", "prior_max", "posterior", "posterior_min", "posterior_max")


    def load_parameters(pft):
        data = pd.read_csv(OUT_ROOT / f"{pft}_sufi-2/{pft}_prior_and_posterior_parameter_rev_sept.csv")
        name_col = "parameter" if "parameter" in data.columns else data.columns[0]
        data = data.rename(columns={name_col: "name", **RENAME})
        values = data[list(FIELDS)].apply(pd.to_numeric, errors="coerce")
        return values.add_suffix(f"_{pft}").assign(name=data["name"])


    df = load_parameters("pft1").merge(load_parameters("pft7"), on="name", how="inner")
    # Updated values and ranges were physically clipped before export.
    for pft in PFTS:
        lo, hi = [f"{field}_{pft}" for field in ("posterior_min", "posterior_max")]
        default = df[f"default_{pft}"]
        df[f"flag_{pft}"] = default.lt(df[lo]) | default.gt(df[hi])
        df[f"dist_{pft}"] = np.maximum.reduce([df[lo] - default, default - df[hi], np.zeros(len(df))])

    df["any_flag"] = df[["flag_pft1", "flag_pft7"]].any(axis=1)
    df["max_dist"] = df[["dist_pft1", "dist_pft7"]].max(axis=1)
    df = df.sort_values(["any_flag", "max_dist"], ascending=False)

    n_rows = int(np.ceil(len(df) / N_COLS))
    fig, axes = plt.subplots(n_rows, N_COLS, figsize=(12, 1.5 * n_rows), squeeze=False)

    for ax, (_, row) in zip(axes.flat, df.iterrows()):
        all_values = []
        for pft, (_, pft_color, marker, x_default, x_post) in PFTS.items():
            if row[f"flag_{pft}"]:
                left, right = (-0.5, 0) if x_default < 0 else (0, 0.5)
                ax.axvspan(left, right, facecolor=COL_OUTSIDE, linewidth=0, zorder=0)

            default, prior_lo, prior_hi, post, post_lo, post_hi = [row[f"{field}_{pft}"] for field in FIELDS]
            all_values.extend([default, prior_lo, prior_hi, post, post_lo, post_hi])

            for center, lower, upper, band_color in [(x_default, prior_lo, prior_hi, COL_DEFAULT), (x_post, post_lo, post_hi, pft_color)]:
                if np.isfinite([lower, upper]).all():
                    left, right = center - BAND_HALFWIDTH, center + BAND_HALFWIDTH
                    ax.fill_betweenx([lower, upper], left, right, color=band_color, alpha=BAND_ALPHA, linewidth=0, zorder=1)
                    ax.hlines([lower, upper], left, right, colors=band_color, linewidth=1.1, zorder=2)

            ax.scatter(x_default, default, s=20, marker="o", color=COL_DEFAULT, edgecolors="white", lw=0.55, zorder=3)
            ax.scatter(x_post, post, s=20, marker=marker, color=pft_color, edgecolors="black", lw=0.5, zorder=3)

        ax.axvline(0, color="0.70", lw=0.8)
        ax.set(xlim=(-0.5, 0.5), xticks=[])
        ax.set_title(row["name"], fontsize=10, pad=4)
        ax.tick_params(axis="y", labelsize=9)
        ax.grid(axis="y", ls="--", lw=0.5, alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)

        finite = [value for value in all_values if np.isfinite(value)]
        if finite:
            lo, hi = min(finite), max(finite)
            pad = 0.08 * (hi - lo) if hi > lo else 1.0
            ax.set_ylim(lo - pad, hi + pad)

    for ax in axes.ravel()[len(df):]:
        fig.delaxes(ax)

    legend_styles = [(COL_DEFAULT, "o", "white", "Default and prior range")]
    legend_styles += [(color, marker, "black", f"{forest} optimized and updated range") for forest, color, marker, *_ in PFTS.values()]
    handles = [
        (Line2D([], [], marker=marker, markerfacecolor=color, markeredgecolor=edge, markeredgewidth=0.5, ls="none", ms=6))
        for color, marker, edge, _ in legend_styles
    ]
    handles.append(Patch(facecolor=COL_OUTSIDE, edgecolor="none"))
    labels = [label for *_, label in legend_styles] + ["Default outside updated range"]

    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="lower center",
               bbox_to_anchor=(0.5, 0.01), ncol=4, frameon=False, fontsize=9.5, handlelength=2.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.45 / fig.get_figheight(), 1, 1))
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300)
    plt.show()
    plt.close(fig)


def plot_seasonal_observations(data_dir, output_root, pft_sites):
    obs_dir = data_dir
    FIG_PATH = output_root / "figures/PPE_Phase2_Figure_S1.png"
    seasons = ["DJF", "MAM", "JJA", "SON"]
    season_by_month = dict(zip(range(1, 13), ["DJF", "DJF", "MAM", "MAM", "MAM", "JJA", "JJA", "JJA", "SON", "SON", "SON", "DJF"]))
    pft_labels = {"PFT1 NET": "Needleleaf", "PFT7 BDT": "Broadleaf"}
    colors = {"Needleleaf": "#0072B2", "Broadleaf": "#E69F00"}
    obs_cols = {"EFLX_LH_TOT": "ET", "NEE": "NEE"}

    frames = []
    for pft in ("PFT7 BDT", "PFT1 NET"):
        sites = pft_sites[pft]
        for site in sites:
            obs = pd.read_csv(obs_dir / f"NEON_observations/{site}_Observed_f.csv", index_col=0, parse_dates=True)
            obs = obs[list(obs_cols)].rename(columns=obs_cols).apply(pd.to_numeric, errors="coerce")
            frames.append(obs.assign(site=site, pft=pft_labels[pft], season=obs.index.month.map(season_by_month)))

    obs_daily = pd.concat(frames).replace([np.inf, -np.inf], np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    positions = np.arange(len(seasons))
    panels = [("ET", "(a) Evapotranspiration", "ET (W m$^{-2}$)"),
              ("NEE", "(b) Net Ecosystem Exchange", "NEE (g C m$^{-2}$ d$^{-1}$)")]

    for ax, (var, title, ylabel) in zip(axes, panels):
        for (pft, color), offset in zip(colors.items(), [-0.18, 0.18]):
            data = [obs_daily.loc[(obs_daily["pft"] == pft) & (obs_daily["season"] == season), var].dropna().to_numpy() for season in seasons]
            ax.boxplot(data, positions=positions + offset, widths=0.30, patch_artist=True, manage_ticks=False,
                       boxprops={"facecolor": color, "alpha": 0.75}, medianprops={"color": "black", "linewidth": 1.3},
                       flierprops={"marker": ".", "markersize": 2, "alpha": 0.25, "markeredgecolor": color})

        ax.set_xticks(positions, seasons)
        ax.set(xlim=(-0.5, len(seasons) - 0.5), title=title, ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)

    axes[1].axhline(0, color="0.45", linestyle="--", linewidth=0.8, zorder=0)
    axes[0].legend(handles=[Patch(facecolor=color, edgecolor="black", alpha=0.75, label=pft) for pft, color in colors.items()],
                   frameon=False, fontsize=8)

    # Export
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_behavioral_uncertainty(df_pr_wide, output_root, pft_sites):
    FIG_PATH = output_root / "figures/PPE_Phase2_Figure_7.png"

    SITE_MARKER = {site: marker for pft, marker in (("PFT1 NET", "o"), ("PFT7 BDT", "s"))
                   for site in pft_sites[pft]}
    df_pr_wide = df_pr_wide.copy()
    df_pr_wide["site"] = df_pr_wide["site"].astype(str).str.strip().str.upper()

    # Main figure
    fig, ax1 = plt.subplots(figsize=(7, 4))
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.95)

    # P-factor versus R-factor
    for r_col, p_col, _, color in [
        ("nee_r_factor", "nee_p_factor", "NEE", "#D55E00"),
        ("et_r_factor", "et_p_factor", "ET", "#0072B2")
    ]:
        for _, row in df_pr_wide.iterrows():
            site, x, y = row["site"], row[r_col], row[p_col]
            ax1.scatter(x, y, marker=SITE_MARKER.get(site, "o"), s=55, color=color,
                        edgecolor="black", linewidth=0.4, alpha=0.9, zorder=3)
            ax1.text(x, y + 0.015, site, fontsize=7.5, ha="center", va="bottom", color=color)

    # ax1.axhline(0.6, linestyle="--", linewidth=1, color="black", alpha=0.6)
    # ax1.axvline(1.0, linestyle="--", linewidth=1, color="black", alpha=0.6)
    ax1.set(xlabel="Behavioral-ensemble uncertainty (R-factor)",
            ylabel="Observation coverage (P-factor)", xlim=(0, 3.8), ylim=(0, 1.05))
    ax1.grid(linestyle=":", alpha=0.2)
    ax1.set_axisbelow(True)

    # Main legend: upper right
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D55E00", markeredgecolor="black", markersize=7, label="NEE"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0072B2", markeredgecolor="black", markersize=7, label="ET"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=None, markeredgecolor="black", markersize=7, label="Needleleaf"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=None, markeredgecolor="black", markersize=7, label="Broadleaf"),
    ]
    ax1.legend(handles=legend_handles, loc="upper right", frameon=False, fontsize=9, ncol=2)

    # Export
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _bmcc_plot_config():
    # Ordering and style

    RES_ORDER = ["daily", "monthly"]

    GROUPS = [
        ("PFT1 NET", "NEE", "NET–NEE"),
        ("PFT1 NET", "ET",  "NET–ET"),
        ("PFT7 BDT", "NEE", "BDT–NEE"),
        ("PFT7 BDT", "ET",  "BDT–ET"),
    ]

    # NEE = green, ET = blue; different markers for each PFT
    colors = ["forestgreen", "royalblue", "forestgreen", "royalblue"]
    markers = ["o", "d", "P", "s"]
    linestyles = ["-", "--", "-.", ":"]

    style = {
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    return RES_ORDER, GROUPS, colors, markers, linestyles, style


def _save_bmcc(fig, figure_dir, name):
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{name}.svg", bbox_inches="tight")
    fig.savefig(figure_dir / f"{name}.png", dpi=300, bbox_inches="tight")


def _panel_label(ax, label):
    ax.text(-0.13, 1.05, label, transform=ax.transAxes, fontsize=10, va="bottom")


def plot_uncertainty_partition(uncertainty_dir, figure_dir):
    """Figure 8: parameter variance partition and fixed-alpha sensitivity."""
    site = pd.read_csv(uncertainty_dir / "primary_site_uncertainty.csv")
    pft = pd.read_csv(uncertainty_dir / "primary_pft_uncertainty.csv")
    sens = pd.read_csv(uncertainty_dir / "sensitivity_summary.csv")
    RES_ORDER, GROUPS, colors, markers, linestyles, style = _bmcc_plot_config()

    with plt.rc_context(style):
        fixed = sens.loc[sens["sensitivity_type"].eq("fixed_alpha")].copy()

        fixed["alpha_value"] = (fixed["setting"].str.replace("alpha=", "", regex=False).astype(float))


        fig, axes = plt.subplots(2, 2, figsize=(7, 4))
        x = np.arange(len(GROUPS))
        pft_display = {"NET": "Needleleaf", "BDT": "Broadleaf"}
        xlabels = [f"{pft_display[label.replace('–', '-').split('-', 1)[0].strip()]} {variable.upper()}"
                   for _, variable, label in GROUPS]
        tick_order = [xlabels.index(label) for label in ("Needleleaf ET", "Needleleaf NEE", "Broadleaf ET", "Broadleaf NEE")]
        x[tick_order] = np.arange(len(tick_order))


        # TOP ROW: primary uncertainty partition

        for col, resolution in enumerate(RES_ORDER):
            ax = axes[0, col]
            dsite = site.loc[site["resolution"].eq(resolution)]

            dpft = pft.loc[pft["resolution"].eq(resolution)]

            for k, (pft_name, variable, label) in enumerate(GROUPS):

                # Individual sites
                sg = dsite.loc[dsite["PFT"].eq(pft_name) & dsite["variable"].eq(variable)].sort_values("site")

                if len(sg):

                    offsets = (np.linspace(-0.11, 0.11, len(sg))
                               if len(sg) > 1
                               else np.array([0.0]))

                    ax.scatter(np.full(len(sg), x[k]) + offsets, 100 * sg["f_parameter"], s=23,
                               facecolors="white", edgecolors=colors[k], linewidths=0.9, zorder=2,)

                # PFT median and IQR
                pg = dpft.loc[dpft["PFT"].eq(pft_name) & dpft["variable"].eq(variable)]

                if len(pg):
                    r = pg.iloc[0]
                    med = 100 * r["f_parameter_median"]
                    q25 = 100 * r["f_parameter_Q25"]
                    q75 = 100 * r["f_parameter_Q75"]

                    ax.errorbar(x[k], med, yerr=np.array([[med - q25], [q75 - med]]), fmt=markers[k], color=colors[k],
                                markerfacecolor=colors[k], markeredgecolor="black", markeredgewidth=0.45,
                                markersize=6.2, capsize=3, linewidth=1.3, zorder=4,)

            ax.set_xticks([0, 1, 2, 3], ["ET", "NEE", "ET", "NEE"], fontsize=8.5)
            ax.set_xlim(-0.5, 3.5)
            ax.axvline(1.5, color="0.75", linewidth=0.8, zorder=1)
    
            for xpos, heading in [(0.5, "Needleleaf"), (2.5, "Broadleaf")]:
                ax.text(xpos, 0.97, heading, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5)
            ax.set_ylim(0, 55)

            ax.set_title(f"{resolution.capitalize()} partition")
            ax.grid(linestyle=":", alpha=0.3)

        axes[0, 0].set_ylabel("parameter variance \n contribution (%)")

        _panel_label(axes[0, 0], "(a)")
        _panel_label(axes[0, 1], "(b)")


        # BOTTOM ROW: fixed-alpha sensitivity

        for col, resolution in enumerate(RES_ORDER):
            ax = axes[1, col]
            d = fixed.loc[fixed["resolution"].eq(resolution)]

            for k, (pft_name, variable, label) in enumerate(GROUPS):
                g = d.loc[d["PFT"].eq(pft_name) & d["variable"].eq(variable)].sort_values(
                    "alpha_value", ascending=False)

                if g.empty:
                    continue

                xx = g["alpha_value"].to_numpy()
                yy = 100 * g["f_parameter_median"].to_numpy()
                lo = 100 * g["f_parameter_Q25"].to_numpy()
                hi = 100 * g["f_parameter_Q75"].to_numpy()

                ax.plot(xx, yy, marker=markers[k], linestyle=linestyles[k], color=colors[k], linewidth=1.25,
                        markersize=4.5, label=xlabels[k])

                ax.fill_between(xx, lo, hi, color=colors[k], alpha=0.10, linewidth=0)

            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_xticks([1, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01])
            ax.get_xaxis().set_major_formatter(ScalarFormatter())
            ax.set_ylim(0, 60)
            ax.set_xlabel(r"Learning rate, $\eta$")
            ax.set_title(f"{resolution.capitalize()} sensitivity")
            ax.grid(linestyle=":", alpha=0.3)

        axes[1, 0].set_ylabel("parameter variance \n contribution (%)")
        _panel_label(axes[1, 0], "(c)")
        _panel_label(axes[1, 1], "(d)")

        # Shared legend
        handles, labels = axes[1, 0].get_legend_handles_labels()

        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=False)
        fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.5)

        _save_bmcc(fig, figure_dir, "PPE_Phase2_Figure_8")
        plt.show()
        plt.close(fig)


def plot_likelihood_diagnostics(uncertainty_dir, figure_dir):
    """Figure 9: predictive calibration, ESS sensitivity and residual models."""
    cal = pd.read_csv(uncertainty_dir / "alpha_calibration.csv")
    sens = pd.read_csv(uncertainty_dir / "sensitivity_summary.csv")
    RES_ORDER, GROUPS, colors, markers, linestyles, style = _bmcc_plot_config()

    with plt.rc_context(style):
        cal_g = cal.loc[cal["error_model"].eq("gaussian")].copy()
        essfloor = sens.loc[sens["sensitivity_type"].eq("ESS_floor")].copy()

        essfloor["ESS_floor_pct"] = (essfloor["setting"].str.replace("ESS=", "", regex=False)
                                     .str.replace("%", "", regex=False).astype(float))

        alt = sens.loc[sens["sensitivity_type"].eq("error_model_alpha1")].copy()
        MODEL_ORDER = ["gaussian", "heteroscedastic", "student_t"]
        MODEL_LABELS = ["Gaussian", "Heteroscedastic","Student-t"]

        fig, axes = plt.subplots(3, 2, figsize=(8, 7))

        # ROW 1: cross-validated CRPS

        for col, resolution in enumerate(RES_ORDER):
            ax = axes[0, col]
            dres = cal_g.loc[cal_g["resolution"].eq(resolution)]

            for k, (pft_name, variable, label) in enumerate(GROUPS):
                g = dres.loc[dres["PFT"].eq(pft_name) & dres["variable"].eq(variable)].sort_values("alpha", ascending=False)
                if g.empty:
                    continue

                ax.errorbar(g["alpha"], g["mean_scaled_CRPS"], yerr=g["SE_scaled_CRPS"], marker=markers[k],
                            linestyle=linestyles[k], color=colors[k], linewidth=1.15, markersize=4, capsize=2, label=label)

                selected = g.loc[g["selected"].astype(bool)]

                if len(selected):
                    ax.scatter(selected["alpha"], selected["mean_scaled_CRPS"], s=70, facecolors="none", edgecolors=colors[k],
                               linewidths=1.6, zorder=5)

            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_xticks([1, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01])
            ax.get_xaxis().set_major_formatter(ScalarFormatter())
            ax.set_xlabel(r"Learning rate, $\eta$")
            ax.set_title(f"{resolution.capitalize()}: predictive performance")
            ax.grid(axis="y", linewidth=0.4, alpha=0.3)

        axes[0, 0].set_ylabel("Standardized CRPS")

        # ROW 2: ESS-floor sensitivity

        for col, resolution in enumerate(RES_ORDER):
            ax = axes[1, col]
            d = essfloor.loc[essfloor["resolution"].eq(resolution)]

            for k, (pft_name, variable, label) in enumerate(GROUPS):
                g = d.loc[d["PFT"].eq(pft_name) & d["variable"].eq(variable)].sort_values("ESS_floor_pct")

                if g.empty:
                    continue
                xx = g["ESS_floor_pct"].to_numpy()
                yy = 100 * g["f_parameter_median"].to_numpy()
                lo = 100 * g["f_parameter_Q25"].to_numpy()
                hi = 100 * g["f_parameter_Q75"].to_numpy()

                ax.plot(xx, yy, marker=markers[k], linestyle=linestyles[k], color=colors[k], linewidth=1.2,markersize=4.2)
                ax.fill_between(xx, lo, hi, color=colors[k], alpha=0.10, linewidth=0)
            ax.axhline(50, color="0.45", linestyle="--", linewidth=0.8)
            ax.set_xticks([10, 20, 30, 50])
            ax.set_ylim(0, 55)
            ax.set_xlabel("Minimum ESS (% of PPE)")
            ax.set_title(f"{resolution.capitalize()}: ESS-floor sensitivity")
            ax.grid(axis="y", linewidth=0.4, alpha=0.3)

        axes[1, 0].set_ylabel("parameter variance \n contribution(%)")

        # ROW 3: alternative residual distributions
        xmodel = np.arange(len(MODEL_ORDER))
        for col, resolution in enumerate(RES_ORDER):
            ax = axes[2, col]
            d = alt.loc[alt["resolution"].eq(resolution)]

            for k, (pft_name, variable, label) in enumerate(GROUPS):
                g = (d.loc[d["PFT"].eq(pft_name) & d["variable"].eq(variable)].set_index("error_model").reindex(MODEL_ORDER))
                if g["ESS_median"].isna().all():
                    continue
                med = g["ESS_median"].to_numpy(dtype=float)
                q25 = g["ESS_Q25"].to_numpy(dtype=float)
                q75 = g["ESS_Q75"].to_numpy(dtype=float)

                ax.errorbar(xmodel, med, yerr=np.vstack([med - q25, q75 - med]), marker=markers[k],
                            linestyle=linestyles[k], color=colors[k], linewidth=1.15, markersize=4.2, capsize=2.5)

            # ESS = 1 means effectively one member contributes.
            ax.axhline(1, color="0.45", linestyle="--", linewidth=0.8)

            # Same scale makes daily/monthly concentration comparable.
            ax.set_yscale("log")
            ax.set_ylim(0.95, 25)
            ax.set_yticks([1, 2, 5, 10, 20])
            ax.get_yaxis().set_major_formatter(ScalarFormatter())
            ax.set_xticks(xmodel)
            ax.set_xticklabels(MODEL_LABELS, ha="center")
            ax.set_title(f"{resolution.capitalize()}: residual-model diagnostic")
            ax.grid(axis="y", linewidth=0.4, alpha=0.3)

        axes[2, 0].set_ylabel("Effective \n sample size (ESS)")

        # Panel labels
        labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
        for ax, lab in zip(axes.flat, labels):
            _panel_label(ax, lab)


        # Shared legend
        handles, legend_labels = axes[0, 0].get_legend_handles_labels()
        pft_display = {"NET": "Needleleaf", "BDT": "Broadleaf"}
        display_labels = {
            label: f"{pft_display[label.replace('–', '-').split('-', 1)[0].strip()]} {variable.upper()}"
            for _, variable, label in GROUPS
        }
        legend_labels = [display_labels.get(label, label) for label in legend_labels]

        fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=[0, 0.06, 1, 1], h_pad=1.2)

        _save_bmcc(fig, figure_dir, "PPE_Phase2_Figure_9")
        plt.show()
        plt.close(fig)


def plot_bmcc(uncertainty_dir, figure_dir):
    """Compatibility wrapper; use the two individual functions in the notebook."""
    plot_uncertainty_partition(uncertainty_dir, figure_dir)
    plot_likelihood_diagnostics(uncertainty_dir, figure_dir)
