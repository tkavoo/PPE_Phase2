"""Regional CLM evaluation. Run after the user's monthly-total `data` assembly.

Usage in a notebook:
    %run regional_performance_tang.py
    results = run_analysis(data, Path('/glade/work/tkavoo/PPE-Phase2/scripts/regional/analysis/regional_performance'))

Inputs: data['et' or 'gpp'][source], each a monthly (time, lat, lon) DataArray.
ET must already be mm/month and GPP g C/m2/month. No unit conversion here.
Tang et al. (2021): doi:10.1175/JCLI-D-21-0067.1.
KGE'' = 1 - sqrt((r-1)^2 + (sigma_model/sigma_ref-1)^2
                 + ((mean_model-mean_ref)/sigma_ref)^2).
Population standard deviations (ddof=0) are used explicitly throughout.
Conservative remapping assumes regular rectilinear grids with center coordinates;
cell boundaries are inferred from centers. It is not for curvilinear grids.
"""

from pathlib import Path
import hashlib
import json
import platform
import warnings
from matplotlib.patches import Patch

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import scipy
from scipy.sparse import csr_matrix
import xarray as xr

# ============================================================
# 1. ESA CCI PFT configuration
# ============================================================
ESA_PFT_FILE = (
    "/glade/work/tkavoo/PPE-Phase2/scripts/regional/"
    "ecmwf_data/PFT_masks/ESACCI_PFT_NEON_300m_2020.nc"
)

ESA_VARIABLES = {
    1: "TREES-NE",
    7: "TREES-BD"
}

MODELS = ['LHC0000', 'LHC0626', 'LHC0443', 'LHC0781']
REFERENCES = {
    'et':  ['GLEAM', 'MODIS', 'FLUXCOM', 'ERA5-Land'],
    'gpp': ['AVHRR', 'MODIS', 'FLUXCOM', 'GOSIF']
}
LABELS = {'LHC0000': 'Default', 'LHC0626': 'NET-optimized', 'LHC0443': 'BDT-optimized', 'LHC0781': 'Combined'}
COLORS = {
    'LHC0000': '#FF0000',  # Deep red
    'LHC0626': '#0072B2',  # Deep Blue (Okabe-Ito blue, high saturation)
    'LHC0443': '#E69F00',  # Amber / Warm Gold (replaces dark blue to eliminate blue-on-blue clash)
    'LHC0781': '#009E73',  # Bluish Green (retained from Okabe-Ito palette)
}
UNITS = {'et': 'mm month$^{-1}$', 'gpp': 'g C m$^{-2}$ month$^{-1}$'}
METRICS = ['KGE_Tang', 'RMSE', 'NRMSE', 'MBE', 'PBIAS', 'r', 'alpha', 'beta_Tang', 'absMBE']


def prepare_array(da):
    ## Validate monthly labels and a regular, ascending latitude/longitude grid.
    if set(da.dims) != {'time', 'lat', 'lon'}:
        raise ValueError(f'Expected only time, lat, lon dimensions; received {da.dims}.')
    ## Keep dimension coordinates only; clipping/remapping can retain different scalar CRS metadata.
    da = da.reset_coords(drop=True)
    da = da.assign_coords(lon=((da.lon + 180) % 360) - 180).sortby('lat').sortby('lon')
    years, months = da.time.dt.year.values, da.time.dt.month.values
    dates = pd.to_datetime({'year': years, 'month': months, 'day': np.ones(len(years), dtype=int)})
    if dates.duplicated().any():
        raise ValueError('Duplicate monthly timestamps: monthly means/totals must be assembled before analysis.')
    da = da.assign_coords(time=dates.to_numpy()).sortby('time').transpose('time', 'lat', 'lon')
    for dim in ['lat', 'lon']:
        centers = da[dim].values.astype(float)
        if len(centers) < 2 or not np.all(np.isfinite(centers)):
            raise ValueError(f'{dim}: need at least two finite cell centers.')
        spacing = np.diff(centers)
        if np.any(spacing <= 0) or not np.allclose(spacing, spacing[0], rtol=1e-5, atol=1e-7):
            raise ValueError(f'{dim}: grid must be regular with unique centers.')
    if np.any(np.abs(da.lat.values) > 90):
        raise ValueError('Latitude is outside geographic degree bounds.')
    ## Large unrecognized fill values are missing; genuine negative fluxes are retained.
    return da.where(np.isfinite(da) & (np.abs(da) < 1e20)).astype('float64')


def cell_edges(centers, latitude=False):
    centers = np.asarray(centers, dtype=float)
    edges = np.r_[centers[0] - (centers[1] - centers[0]) / 2,
                  (centers[:-1] + centers[1:]) / 2,
                  centers[-1] + (centers[-1] - centers[-2]) / 2]
    return np.clip(edges, -90, 90) if latitude else edges


def cell_area(grid):
    ## Exact spherical areas of selected whole cells; polygon fractions are not calculated.
    lat_edges = np.sin(np.deg2rad(cell_edges(grid.lat.values, latitude=True)))
    lon_edges = np.deg2rad(cell_edges(grid.lon.values))
    values = 6371000.0 ** 2 * np.diff(lat_edges)[:, None] * np.diff(lon_edges)[None, :]
    return xr.DataArray(values, dims=('lat', 'lon'), coords={'lat': grid.lat, 'lon': grid.lon}, name='cell_area_m2')


def overlap_matrix(source, target, latitude=False):
    source_edges = np.deg2rad(cell_edges(source, latitude))
    target_edges = np.deg2rad(cell_edges(target, latitude))
    if latitude:
        source_edges, target_edges = np.sin(source_edges), np.sin(target_edges)
    overlap = np.maximum(0, np.minimum(target_edges[1:, None], source_edges[None, 1:])
                         - np.maximum(target_edges[:-1, None], source_edges[None, :-1]))
    return csr_matrix(overlap / np.diff(target_edges)[:, None])


def remap_reference(da, grid, minimum_coverage=0.99):
    ## Area-weighted overlap means conserve flux densities on fully covered target cells.
    if np.array_equal(da.lat.values, grid.lat.values) and np.array_equal(da.lon.values, grid.lon.values):
        return da
    lat_weights = overlap_matrix(da.lat.values, grid.lat.values, latitude=True)
    lon_weights = overlap_matrix(da.lon.values, grid.lon.values)
    values = np.empty((da.sizes['time'], grid.sizes['lat'], grid.sizes['lon']))
    for index in range(da.sizes['time']):
        source = da.isel(time=index).values
        valid = np.isfinite(source)
        numerator = lon_weights.dot(lat_weights.dot(np.where(valid, source, 0)).T).T
        coverage = lon_weights.dot(lat_weights.dot(valid.astype(float)).T).T
        values[index] = np.divide(numerator, coverage, out=np.full_like(numerator, np.nan), where=coverage >= minimum_coverage)
    return xr.DataArray(values, dims=('time', 'lat', 'lon'), coords={'time': da.time, 'lat': grid.lat, 'lon': grid.lon}, attrs=da.attrs)


def metric_maps(model, reference, valid, minimum_months):
    ## The supplied valid mask is shared by every model and reference within a variable.
    model, reference = xr.align(model, reference, join='exact')
    n = valid.sum('time')
    model, reference = model.where(valid), reference.where(valid)
    mean_model, mean_ref = model.mean('time'), reference.mean('time')
    sd_model, sd_ref = model.std('time', ddof=0), reference.std('time', ddof=0)
    covariance = ((model - mean_model) * (reference - mean_ref)).mean('time')
    r = (covariance / (sd_model * sd_ref).where((sd_model > 0) & (sd_ref > 0))).clip(-1, 1)
    alpha = sd_model / sd_ref.where(sd_ref > 0)
    mbe = (model - reference).mean('time')
    beta = mbe / sd_ref.where(sd_ref > 0)
    rmse = np.sqrt(((model - reference) ** 2).mean('time'))
    # Normalize using the matched reference time-series mean at each grid cell.
    # Undefined when the reference mean is zero or negative.
    reference_mean = mean_ref.where(mean_ref > 0)
    nrmse = rmse / reference_mean
    pbias = 100 * mbe / reference_mean  # positive: model overestimates reference
    output = xr.Dataset({'KGE_Tang': 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta ** 2),
                         'RMSE': rmse, 'NRMSE': nrmse, 'MBE': mbe, 'PBIAS': pbias,
                         'r': r, 'alpha': alpha, 'beta_Tang': beta, 'absMBE': np.abs(mbe)})
    return output.where(n >= minimum_months)


def weighted_quantiles(values, weights, probabilities=(0.25, 0.5, 0.75)):
    ## Inverse weighted empirical CDF; no interpolation between sorted cell values.
    values, weights = np.asarray(values).ravel(), np.asarray(weights).ravel()
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[valid], weights[valid]
    if len(values) == 0:
        return np.full(len(probabilities), np.nan)
    order = np.argsort(values, kind='stable')
    values, weights = values[order], weights[order]
    cdf = np.cumsum(weights) / weights.sum()
    return values[np.minimum(np.searchsorted(cdf, probabilities), len(values) - 1)]

def performance_figure(maps, out_dir, kind='box', rmse_metric='RMSE', bias_metric='MBE', domain='masked'):
    """Plot distributions of individual grid-cell metrics (not regional means)."""
    from matplotlib.patches import Patch

    if kind not in ['box', 'violin']:
        raise ValueError("kind must be 'box' or 'violin'.")
    if rmse_metric not in ['RMSE', 'NRMSE'] or bias_metric not in ['MBE', 'PBIAS']:
        raise ValueError("rmse_metric must be 'RMSE' or 'NRMSE'; bias_metric must be 'MBE' or 'PBIAS'.")
    variables = ['et', 'gpp']
    metrics = ['KGE_Tang', 'r', rmse_metric, bias_metric]
    metric_titles = {'KGE_Tang': 'KGE', 'r': 'Pearson r', 'RMSE': 'RMSE', 'NRMSE': 'Normalized RMSE', 'MBE': 'Mean Bias (MBE)', 'PBIAS': 'PBIAS'}
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5), squeeze=False)
    offsets = np.linspace(-0.27, 0.27, len(MODELS))
    width = min(0.6 / len(MODELS), 0.17)

    for row, variable in enumerate(variables):
        ds = maps[variable]
        refs = REFERENCES[variable]
        clean_refs = ['FLUXCOM-X' if r == 'FLUXCOM' else r for r in refs]
        y_base = np.arange(len(refs))

        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            for y in y_base[1::2]:
                ax.axhspan(y - 0.48, y + 0.48, color='0.96', zorder=0)

            for offset, model in zip(offsets, MODELS):
                distributions, positions = [], []
                for i, ref in enumerate(refs):
                    values = ds[metric].sel(model=model, reference=ref).values.ravel()
                    values = values[np.isfinite(values)]
                    if values.size == 0:
                        continue
                    if kind == 'violin' and (values.size < 2 or np.ptp(values) == 0):
                        continue  # A violin needs a non-degenerate sample.
                    distributions.append(values)
                    positions.append(y_base[i] + offset)

                if not distributions:
                    continue
                if kind == 'box':
                    ax.boxplot(distributions, positions=positions, vert=False, widths=width,
                               showfliers=False, whis=(5, 95), patch_artist=True,
                               boxprops=dict(facecolor=COLORS[model], edgecolor=COLORS[model], alpha=0.65),
                               medianprops=dict(color='black', linewidth=1.15),
                               whiskerprops=dict(color=COLORS[model], linewidth=1),
                               capprops=dict(color=COLORS[model], linewidth=1))
                else:
                    parts = ax.violinplot(distributions, positions=positions, vert=False,
                                          widths=width, showmeans=False, showmedians=False, showextrema=False)
                    for body in parts['bodies']:
                        body.set_facecolor(COLORS[model])
                        body.set_edgecolor(COLORS[model])
                        body.set_alpha(0.60)
                    medians = [np.median(v) for v in distributions]
                    ax.scatter(medians, positions, color='black', s=7, zorder=4)

            if metric in ['MBE', 'PBIAS']:
                ax.axvline(0, color='0.3', linewidth=0.9, linestyle='--', zorder=1)
            elif metric in ['r', 'KGE_Tang']:
                ax.axvline(1, color='0.5', linewidth=0.8, linestyle=':', zorder=1)

            # Avoid clipping poor grid cells with fixed r / KGE axis limits.
            if metric == 'r':
                ax.set_xlim(0.65, 1.05)
            ax.set_ylim(-0.5, len(refs) - 0.5)
            ax.invert_yaxis()
            ax.set_yticks(y_base)
            if col == 0:
                ax.set_yticklabels(clean_refs, fontsize=10)
                ax.set_ylabel(variable.upper(), fontsize=11)
            else:
                ax.set_yticklabels([])
                ax.tick_params(axis='y', length=0)
            if row == 0:
                ax.set_title(metric_titles[metric], fontsize=11, pad=8)
            if row == 1:
                ax.set_xlabel({'KGE_Tang': 'KGE', 'r': 'r', 'NRMSE': 'NRMSE', 'PBIAS': 'PBIAS [%]'}.get(metric, f'[{UNITS[variable]}]'), fontsize=10)
            ax.grid(axis='x', linestyle='--', alpha=0.35, zorder=0)
            ax.spines[['top', 'right']].set_visible(False)

    handles = [Patch(facecolor=COLORS[m], edgecolor=COLORS[m], alpha=0.65, label=LABELS[m]) for m in MODELS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.005),
               ncol=len(MODELS), frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    for suffix in ['png']:
        fig.savefig(out_dir / f'regional_performance_{domain}_{kind}.png', dpi=300, bbox_inches='tight')
    return fig

def plot_monthly_metric_boxplots(data, out_dir, metric='KGE_Tang',
                                 et_reference='MODIS', gpp_reference='GOSIF',
                                 minimum_valid_fraction=0.95, minimum_years=10):
    """
    Plot monthly boxplots of grid-cell performance metrics across years.
    Top row: ET
    Bottom row: GPP

    Parameters
    ----------
    data : dict
        Your existing data dictionary used in run_analysis().
    out_dir : Path
        Output directory.
    metric : str
        One of: 'KGE_Tang', 'r', 'NRMSE', 'PBIAS', 'RMSE', 'MBE'
    et_reference : str
        ET reference to plot.
    gpp_reference : str
        GPP reference to plot.
    minimum_valid_fraction : float
        Minimum fraction of valid month-specific years required.
    minimum_years : int
        Minimum number of valid years per month at a grid cell.
    """

    MODELS = ['LHC0000', 'LHC0626', 'LHC0443', 'LHC0781']
    LABELS = {'LHC0000': 'Default', 'LHC0626': 'NET', 'LHC0443': 'BDT', 'LHC0781': 'Combined'}
    COLORS = {'LHC0000': '#ff4d4d', 'LHC0626': '#4C9ED9', 'LHC0443': '#E3B03C', 'LHC0781': '#52C19E'}
    MONTHS = np.arange(1, 13)
    MONTH_LABELS = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D']

    REF_SELECTION = {'et': et_reference, 'gpp': gpp_reference}
    YLABELS = {
        'KGE_Tang': 'KGE″',
        'r': 'Pearson r',
        'NRMSE': 'NRMSE',
        'PBIAS': 'PBIAS [%]',
        'RMSE': 'RMSE',
        'MBE': 'MBE'
    }

    # Use the same saved model masks from your main analysis
    mask_source = {
        'et': xr.open_dataset(out_dir / 'et_metric_maps_masked.nc'),
        'gpp': xr.open_dataset(out_dir / 'gpp_metric_maps_masked.nc')
    }

    def compute_metric_map(model_da, ref_da):
        """Compute metrics across time at each grid cell."""
        r = xr.corr(model_da, ref_da, dim='time')
        mu_s = model_da.mean('time')
        mu_o = ref_da.mean('time')
        sigma_s = model_da.std('time')
        sigma_o = ref_da.std('time')

        alpha = sigma_s / sigma_o
        beta_tang = (mu_s - mu_o) / sigma_o
        rmse = np.sqrt(((model_da - ref_da) ** 2).mean('time'))
        mbe = (model_da - ref_da).mean('time')
        pbias = 100 * (model_da - ref_da).sum('time') / ref_da.sum('time')
        nrmse = rmse / mu_o.where(mu_o != 0)

        out = xr.Dataset({
            'KGE_Tang': 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta_tang ** 2),
            'r': r,
            'RMSE': rmse,
            'MBE': mbe,
            'PBIAS': pbias,
            'NRMSE': nrmse
        })
        return out

    def common_time_subset(arrays):
        times = pd.DatetimeIndex(arrays[0].time.values)
        for da in arrays[1:]:
            times = times.intersection(pd.DatetimeIndex(da.time.values))
        return sorted(times)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    offsets = np.linspace(-0.30, 0.30, len(MODELS))
    width = 0.16
    all_results = {}

    for row, variable in enumerate(['et', 'gpp']):
        ax = axes[row]
        reference = REF_SELECTION[variable]
        all_results[variable] = {}

        # Pull the arrays from your existing data object
        arrays = {name: prepare_array(data[variable][name]) for name in MODELS + [reference]}
        grid = arrays['LHC0000']
        
        arrays[reference] = remap_reference(arrays[reference], grid, minimum_coverage=0.99)
        
        common_times = pd.DatetimeIndex(arrays[reference].time.values)
        for model in MODELS:
            common_times = common_times.intersection(pd.DatetimeIndex(arrays[model].time.values))
        common_times = common_times.sort_values()
        
        model_arrays = {model: arrays[model].sel(time=common_times) for model in MODELS}
        ref_array = arrays[reference].sel(time=common_times)

        # Use same model-specific masks as in the saved masked outputs
        ds_mask = mask_source[variable]
        model_masks = {}
        for m in MODELS:
            if 'model_pft_mask' in ds_mask:
                model_masks[m] = ds_mask['model_pft_mask'].sel(model=m).astype(bool)
            else:
                raise KeyError(f"'model_pft_mask' not found in {variable}_metric_maps_masked.nc")

        for m in MONTHS:
            if m % 2 == 0:
                ax.axvspan(m - 0.5, m + 0.5, color='0.96', zorder=0)

        for offset, model in zip(offsets, MODELS):
            month_distributions = []
            positions = []

            for i, month in enumerate(MONTHS, start=1):
                mod_m = model_arrays[model].where(model_arrays[model]['time.month'] == month, drop=True)
                ref_m = ref_array.where(ref_array['time.month'] == month, drop=True)

                if mod_m.sizes.get('time', 0) == 0 or ref_m.sizes.get('time', 0) == 0:
                    continue

                valid = xr.concat(
                    [np.isfinite(model_arrays[name].where(model_arrays[name]['time.month'] == month, drop=True))
                     for name in MODELS] + [np.isfinite(ref_m)],
                    dim='source'
                ).all('source')
                
                required = max(minimum_years, int(np.ceil(minimum_valid_fraction * mod_m.sizes['time'])))
                
                metric_map = metric_maps(mod_m, ref_m, valid, required)[metric]
                metric_map = metric_map.where(model_masks[model])

                values = metric_map.values.ravel()
                values = values[np.isfinite(values)]

                if values.size == 0:
                    continue
                month_distributions.append(values)
                positions.append(i + offset)
                all_results[variable][(month, model)] = {
                    'median': float(np.median(values)),
                    'q25': float(np.percentile(values, 25)),
                    'q75': float(np.percentile(values, 75)),
                    'cells': int(values.size)
                }

            if month_distributions:
                ax.boxplot(
                    month_distributions, positions=positions, widths=width,
                    whis=(5, 95), showfliers=False, patch_artist=True,
                    boxprops=dict(facecolor=COLORS[model], edgecolor=COLORS[model], alpha=0.75, linewidth=1),
                    medianprops=dict(color='black', linewidth=1.1),
                    whiskerprops=dict(color=COLORS[model], linewidth=1),
                    capprops=dict(color=COLORS[model], linewidth=1),
                    zorder=3
                )

        # Reference lines
        if metric == 'PBIAS':
            ax.axhline(0, color='0.25', linestyle='--', linewidth=1, zorder=1)
        elif metric == 'r':
            ax.axhline(1, color='0.5', linestyle=':', linewidth=1, zorder=1)
        elif metric == 'KGE_Tang':
            ax.axhline(0, color='0.75', linestyle=':', linewidth=0.8, zorder=1)

        title_ref = 'FLUXCOM-X' if reference == 'FLUXCOM' else 'AVHRR-GLASS' if reference == 'AVHRR' else reference
        ax.set_title(f'{variable.upper()} – {title_ref}', fontsize=12)
        ax.set_ylabel(YLABELS[metric], fontsize=11)
        ax.set_xlim(0.4, 12.6)
        ax.grid(axis='y', linestyle=':', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)

    axes[-1].set_xticks(MONTHS)
    axes[-1].set_xticklabels(MONTH_LABELS, fontsize=11)
    axes[-1].set_xlabel('Month', fontsize=11)

    handles = [Patch(facecolor=COLORS[m], edgecolor=COLORS[m], alpha=0.75, label=LABELS[m]) for m in MODELS]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=10)

    panel_labels = ['(a)', '(b)']
    for ax, lab in zip(axes, panel_labels):
        ax.text(0.01, 0.95, lab, transform=ax.transAxes, ha='left', va='top', fontsize=11)

    fig.tight_layout(rect=(0, 0.04, 1, 1))

    suffix_metric = metric.lower().replace('%', '').replace('"', '')
    for suffix in ['png', 'pdf']:
        fig.savefig(out_dir / f'seasonal_{suffix_metric}_{et_reference}_{gpp_reference}.{suffix}', dpi=300, bbox_inches='tight')

    for ds in mask_source.values():
        ds.close()

    return fig, all_results

def save_gridcell_values(maps, out_dir):
    """Optional tidy CSV: one row per valid cell, model, reference and metric."""
    metrics = ['KGE_Tang', 'r', 'RMSE', 'NRMSE', 'MBE', 'PBIAS', 'alpha', 'beta_Tang', 'absMBE']
    for variable, ds in maps.items():
        frame = ds[metrics].to_dataframe().reset_index()
        frame = frame.dropna(subset=metrics, how='all')
        frame['cell_area_m2'] = ds.cell_area_m2.sel(
            lat=xr.DataArray(frame.lat.to_numpy(), dims='record'),
            lon=xr.DataArray(frame.lon.to_numpy(), dims='record')).values
        frame.to_csv(out_dir / f'{variable}_gridcell_values.csv.gz', index=False, compression='gzip')


def inspect_source_units(model_files, config):
    ## Inspect original metadata before conversions overwrite or discard attributes.
    rows = []
    for variable, cfg in config.items():
        paths = [(name, path, cfg['model_var']) for name, path in model_files.items()]
        paths += [(name, item['path'], item['var']) for name, item in cfg['obs'].items()]
        for source, path, field in paths:
            with xr.open_dataset(path) as ds:
                da = ds[field]
                rows.append({'Variable': variable, 'Source': source, 'Path': str(path), 'Field': field,
                             'Original_units': da.attrs.get('units', 'NOT PROVIDED'),
                             'Cell_methods': da.attrs.get('cell_methods', ''),
                             'Calendar': ds.time.encoding.get('calendar', ''),
                             'Scale_factor': da.encoding.get('scale_factor', ''),
                             'Add_offset': da.encoding.get('add_offset', '')})
    return pd.DataFrame(rows)


def verify_metrics():
    ## Known numerical benchmarks: perfect fit, additive bias and reversed ordering.
    reference = xr.DataArray([1., 2., 3., 4.], dims='time')
    valid = xr.ones_like(reference, dtype=bool)
    perfect = metric_maps(reference, reference, valid, 2)
    np.testing.assert_allclose([perfect.KGE_Tang, perfect.RMSE, perfect.MBE, perfect.r], [1, 0, 0, 1])
    biased = metric_maps(reference + 1, reference, valid, 2)
    np.testing.assert_allclose([biased.KGE_Tang, biased.RMSE, biased.MBE, biased.r], [1 - 1 / np.sqrt(1.25), 1, 1, 1])
    reversed_order = metric_maps(5 - reference, reference, valid, 2)
    np.testing.assert_allclose([reversed_order.KGE_Tang, reversed_order.MBE, reversed_order.r], [-1, 0, -1])
    np.testing.assert_allclose([perfect.NRMSE, perfect.PBIAS], [0, 0])
    np.testing.assert_allclose([biased.NRMSE, biased.PBIAS], [0.4, 40])
    constant = metric_maps(reference * 0 + 1, reference, valid, 2)
    assert np.isnan(float(constant.KGE_Tang)) and np.isnan(float(constant.r))
    return 'Tang-KGE, RMSE, MBE and correlation benchmarks passed.'


# ============================================================
# 2. Read ESA fractional cover onto the model grid
# ============================================================
def load_pft_percentages(esa_file, grid, chunk_rows=256):
    """Area-weight ESA tree-cover percentages over each complete model grid cell.

    Polygon-clipped missing pixels count as zero vegetation cover. The denominator
    is the full model-cell area, not the remaining valid ESA area. No 99% rule.
    """
    if chunk_rows < 1: raise ValueError('chunk_rows must be >= 1.')
    lat, lon = np.asarray(grid.lat.values, float), np.asarray(grid.lon.values, float)
    if min(len(lat), len(lon)) < 2 or not np.all(np.diff(lat) > 0) or not np.all(np.diff(lon) > 0):
        raise ValueError('Target lat/lon must be ascending 1-D coordinates with at least two cells.')
    if lon.min() < -180 or lon.max() > 180:
        raise ValueError('Target longitude must be in [-180, 180].')

    target_lat_edges, target_lon_edges = cell_edges(lat, latitude=True), cell_edges(lon)
    fields, methods = {}, {}
    with xr.open_dataset(esa_file, decode_cf=True, cache=False) as ds:
        missing = [name for name in ESA_VARIABLES.values() if name not in ds]
        if missing: raise KeyError(f'ESA file missing variables: {missing}')
        source_lat, source_lon = np.asarray(ds.lat.values, float), np.asarray(ds.lon.values, float)
        lat_reversed, lon_reversed = source_lat[0] > source_lat[-1], source_lon[0] > source_lon[-1]
        src_lat = source_lat[::-1] if lat_reversed else source_lat
        src_lon = source_lon[::-1] if lon_reversed else source_lon
        if min(len(src_lat), len(src_lon)) < 2 or not np.all(np.diff(src_lat) > 0) or not np.all(np.diff(src_lon) > 0):
            raise ValueError('ESA source lat/lon must be monotonic and contain at least two centers.')
        if src_lon.min() < -180.01 or src_lon.max() > 180.01:
            raise ValueError('ESA source longitude must be in [-180, 180].')
        dy, dx = np.median(np.diff(src_lat)), np.median(np.diff(src_lon))
        iy0 = max(0, int(np.searchsorted(src_lat, target_lat_edges[0] - dy) - 1))
        iy1 = min(len(src_lat), int(np.searchsorted(src_lat, target_lat_edges[-1] + dy) + 1))
        ix0 = max(0, int(np.searchsorted(src_lon, target_lon_edges[0] - dx) - 1))
        ix1 = min(len(src_lon), int(np.searchsorted(src_lon, target_lon_edges[-1] + dx) + 1))
        if iy1 <= iy0 or ix1 <= ix0: raise ValueError('Clipped ESA data do not overlap the model grid.')
        lon_weights = overlap_matrix(src_lon[ix0:ix1], lon)
        shape = (len(lat), len(lon))
        sums = {i: np.zeros(shape, dtype='float64') for i in ESA_VARIABLES}
        all_lat_edges = cell_edges(src_lat, latitude=True)
        target_sin = np.sin(np.deg2rad(target_lat_edges))

        for start in range(iy0, iy1, chunk_rows):
            stop = min(start + chunk_rows, iy1)
            source_sin = np.sin(np.deg2rad(all_lat_edges[start:stop+1]))
            overlap = np.maximum(0, np.minimum(target_sin[1:, None], source_sin[None, 1:]) - np.maximum(target_sin[:-1, None], source_sin[None, :-1]))
            lat_weights = csr_matrix(overlap / np.diff(target_sin)[:, None])
            if lat_weights.nnz == 0: continue
            y_slice = slice(len(src_lat)-stop, len(src_lat)-start) if lat_reversed else slice(start, stop)
            x_slice = slice(len(src_lon)-ix1, len(src_lon)-ix0) if lon_reversed else slice(ix0, ix1)
            for index, name in ESA_VARIABLES.items():
                da = ds[name]
                if 'time' in da.dims:
                    if da.sizes['time'] != 1: raise ValueError(f'{name}: expected one ESA time step.')
                    da = da.isel(time=0, drop=True)
                if set(da.dims) != {'lat', 'lon'}: raise ValueError(f'{name}: expected lat/lon dimensions; got {da.dims}.')
                raw = da.isel(lat=y_slice, lon=x_slice).transpose('lat', 'lon').values
                if lat_reversed: raw = raw[::-1, :]
                if lon_reversed: raw = raw[:, ::-1]
                valid = np.isfinite(raw) & (raw >= 0) & (raw <= 100)
                sums[index] += lon_weights.dot(lat_weights.dot(np.where(valid, raw, 0).astype('float64')).T).T

        for index, name in ESA_VARIABLES.items():
            values = sums[index]  # overlap weights are fractions of FULL model-cell area
            fields[index] = xr.DataArray(values, dims=('lat', 'lon'), coords={'lat': grid.lat, 'lon': grid.lon}, name=name,
                                         attrs={'units': '%', 'source': Path(esa_file).name,
                                                'remapping': 'Spherical area-weighted percent of full model-cell area; clipped/missing pixels count as zero'})
            methods[index] = 'Spherical area-weighted percentage of full model cell (missing = zero)'
    return fields, methods


def build_model_pft_masks(pft_fractions, grid, minimum_percent, remap_coverage=None):
    """Select cells where mean ESA TREES-NE or TREES-BD cover exceeds threshold."""
    ne, bd = (pft_fractions[i].sel(lat=grid.lat, lon=grid.lon) for i in (1, 7))
    net, bdt = ne.notnull() & (ne > minimum_percent), bd.notnull() & (bd > minimum_percent)
    combined = net | bdt
    masks = {'LHC0000': combined, 'LHC0626': net, 'LHC0443': bdt, 'LHC0781': combined}
    methods = {1: 'ESA TREES-NE mean cover', 7: 'ESA TREES-BD mean cover'}
    return masks, {'PFT1': ne, 'PFT7': bd}, methods, None


def conus_grid_mask(shapefile, grid):
    """Center-in-polygon selection for the supplied CONUS/NEON domain."""
    import geopandas as gpd
    import regionmask
    regions = gpd.read_file(shapefile).to_crs('EPSG:4326')
    regions = regions.loc[regions.geometry.notna() & ~regions.geometry.is_empty].copy()
    if regions.empty:
        raise ValueError('No valid polygons in CONUS shapefile.')
    return regionmask.mask_geopandas(regions, grid.lon, grid.lat).notnull()


def plot_esa_model_masks(out_dir, shapefile, variable='et'):
    """Plot the exact coarse-grid masks saved and used by run_analysis()."""
    import geopandas as gpd
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    out_dir = Path(out_dir)
    regions = gpd.read_file(shapefile).to_crs('EPSG:4326')
    with xr.open_dataset(out_dir / f'{variable}_pft_coverage.nc') as ds:
        lon, lat = ds.lon.values, ds.lat.values
        extent = [lon[0] - (lon[1]-lon[0])/2, lon[-1] + (lon[-1]-lon[-2])/2,
                  lat[0] - (lat[1]-lat[0])/2, lat[-1] + (lat[-1]-lat[-2])/2]
        panels = [('LHC0626', 'PFT1 – Needleleaf evergreen', '#2166AC'),
                  ('LHC0443', 'PFT7 – Broadleaf deciduous', '#238B45'),
                  ('LHC0781', 'Combined – PFT1 or PFT7', '#7952A3')]
        fig, axes = plt.subplots(3, 1, figsize=(12, 11), sharex=True, sharey=True, constrained_layout=True)
        for ax, (model, title, color) in zip(axes, panels):
            mask = ds.model_mask.sel(model=model).values == 1
            shown = np.ma.masked_where(~mask, np.ones(mask.shape, dtype=np.uint8))
            cmap = ListedColormap([color]); cmap.set_bad((0, 0, 0, 0))
            ax.imshow(shown, extent=extent, origin='lower', cmap=cmap, vmin=0.5, vmax=1.5, interpolation='nearest', aspect='auto')
            regions.boundary.plot(ax=ax, edgecolor='black', linewidth=0.5)
            ax.set_xlim(regions.total_bounds[0]-1, regions.total_bounds[2]+1)
            ax.set_ylim(regions.total_bounds[1]-1, regions.total_bounds[3]+1)
            ax.set_title(f'{title} | {int(mask.sum())} selected cells', fontsize=12)
            ax.set_ylabel('Latitude (°)')
            ax.legend(handles=[Patch(facecolor=color, label='Selected cells')], loc='lower left', frameon=False)
        axes[-1].set_xlabel('Longitude (°)')
        output = out_dir / f'{variable}_ESA_PFT_model_masks.png'
        fig.savefig(output, dpi=300, bbox_inches='tight')
        plt.show()
        print(f'Saved: {output}')
    return fig
def plot_regional_monthly_climatology(data, out_dir, figsize=(12, 7), save=True, show=True):
    """Monthly ET/GPP climatology for Needleleaf, Broadleaf, and Combined domains."""
    out_dir = Path(out_dir)
    configurations = [('LHC0626', 'Needleleaf'), ('LHC0443', 'Broadleaf'), ('LHC0781', 'Combined')]
    ref_labels = {'FLUXCOM': 'FLUXCOM-X', 'AVHRR': 'AVHRR-GLASS'}
    ref_styles = [('--', 'o'), (':', 's'), ('-.', '^'), ((0, (5, 2, 1, 2)), 'D')]
    months = np.arange(1, 13)
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    summary_rows, climatology_rows = [], []
    fig, axes = plt.subplots(2, 3, figsize=figsize, dpi=300)

    for row, variable in enumerate(['et', 'gpp']):
        refs = REFERENCES[variable]
        arrays = {name: prepare_array(data[variable][name]) for name in MODELS + refs}
        grid = arrays['LHC0000']

        for ref in refs:
            arrays[ref] = remap_reference(arrays[ref], grid, minimum_coverage=0.99)

        with xr.open_dataset(out_dir / f'{variable}_pft_coverage.nc') as ds:
            masks = {model: ds.model_mask.sel(model=model).load().astype(bool) for model, _ in configurations}

        for col, (model, pft_name) in enumerate(configurations):
            ax = axes[row, col]
            sources = ['LHC0000', model] + refs

            times = pd.DatetimeIndex(arrays['LHC0000'].time.values)
            for name in sources[1:]:
                times = times.intersection(pd.DatetimeIndex(arrays[name].time.values))
            times = times.sort_values()
            if times.empty:
                raise ValueError(f'{variable}/{pft_name}: no common months.')

            paired = {name: arrays[name].sel(time=times) for name in sources}
            valid = xr.concat([np.isfinite(da) for da in paired.values()], dim='source').all('source')
            eligible = valid.sum('time') >= max(24, int(np.ceil(0.95 * len(times))))
            weights = cell_area(grid).where(masks[model] & eligible, 0)

            if not bool((weights > 0).any()):
                raise ValueError(f'{variable}/{pft_name}: no eligible cells.')

            for i, name in enumerate(sources):
                series = paired[name].where(valid).weighted(weights).mean(('lat', 'lon'))
                monthly = series.groupby('time.month').mean('time').reindex(month=months)
                annual = series.resample(time='YS').sum(min_count=12).dropna('time')
                jja = series.where(series.time.dt.month.isin([6, 7, 8]), drop=True)
                jja_annual = jja.groupby('time.year').mean('time')
                jja_counts = jja.groupby('time.year').count('time')
                jja_annual = jja_annual.where(jja_counts == 3).dropna('year')

                if name == 'LHC0000':
                    label, color, linestyle, marker, lw = 'Default', '#CC0000', '-', None, 2.2
                elif name == model:
                    label, color, linestyle, marker, lw = 'Optimized', '#0072B2', '-', None, 2.2
                else:
                    label, color, lw = ref_labels.get(name, name), '#000000', 1.35
                    linestyle, marker = ref_styles[refs.index(name)]

                ax.plot(months, monthly.values, color=color, linestyle=linestyle, marker=marker,
                        linewidth=lw, markersize=3.2, markevery=1, label=label, alpha=0.95)

                summary_rows.append({'Variable': variable.upper(), 'PFT': pft_name, 'Dataset': label,
                                     'Annual mean': float(annual.mean()), 'Annual SD': float(annual.std()),
                                     'JJA mean': float(jja_annual.mean()), 'JJA SD': float(jja_annual.std()),
                                     'Annual years': annual.sizes['time'], 'JJA years': jja_annual.sizes['year']})

                climatology_rows.extend({'Variable': variable.upper(), 'PFT': pft_name, 'Dataset': label,
                                         'Month': int(month), 'Climatology': float(value)}
                                        for month, value in zip(months, monthly.values))

            panel_letter = chr(97 + row * 3 + col)
            ax.set_title(f'({panel_letter}) {pft_name}', fontsize=11)
            ax.set_xlim(0.7, 12.3)
            ax.set_xticks(months, month_labels) #, rotation=45)
            ax.tick_params(labelsize=8)
            ax.grid(axis='y', linestyle=':', alpha=0.35)
            ax.spines[['top', 'right']].set_visible(False)

            if col == 0:
                ylabel = 'ET (mm month$^{-1}$)' if variable == 'et' else 'GPP (g C m$^{-2}$ month$^{-1}$)'
                ax.set_ylabel(ylabel, fontsize=10)

    for row in range(2):
        handles, labels = axes[row, 2].get_legend_handles_labels()
        axes[row, 2].legend(handles, labels, loc='upper right', fontsize=7,
                            ncol=1, labelspacing=0.15, handlelength=1.3, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.93, bottom=0.10, hspace=0.42, wspace=0.23)

    summary = pd.DataFrame(summary_rows)
    climatology = pd.DataFrame(climatology_rows)

    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / 'regional_monthly_climatology_by_pft.png', dpi=300, bbox_inches='tight')
        fig.savefig(out_dir / 'regional_monthly_climatology_by_pft.pdf', bbox_inches='tight')
        summary.to_csv(out_dir / 'regional_annual_JJA_summary_by_pft.csv', index=False)
        climatology.to_csv(out_dir / 'regional_monthly_climatology_by_pft.csv', index=False)

    if show: plt.show()
    else: plt.close(fig)

    return fig, summary, climatology
    
def run_analysis(data, out_dir, minimum_valid_fraction=0.95, minimum_months=24, remap_coverage=0.99,
                 esa_file=None, pft_min_percent=25, shapefile=None, rmse_metric='RMSE',
                 bias_metric='MBE', make_plots=False):
    """Reference-specific monthly periods and shared model support within each reference.

    LHC0626: ESA TREES-NE > threshold; LHC0443: ESA TREES-BD > threshold;
    LHC0781 and Default: union of both masks. Full CONUS maps omit PFT masks.
    """
    if not 0 < minimum_valid_fraction <= 1 or not 0 < remap_coverage <= 1 or minimum_months < 2:
        raise ValueError('Invalid coverage threshold or minimum month count.')
    if esa_file is not None and not 0 <= pft_min_percent < 100:
        raise ValueError('pft_min_percent must be between 0 (inclusive) and 100 (exclusive).')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    absolute_rows, change_rows, regional_rows, inventory, support_rows = [], [], [], [], []
    maps, periods, pft_maps = {}, {}, {}

    for variable, refs in REFERENCES.items():
        arrays = {name: prepare_array(data[variable][name]) for name in MODELS + refs}
        grid = arrays['LHC0000']
        area = cell_area(grid)
        conus = conus_grid_mask(shapefile, grid) if shapefile is not None else xr.ones_like(area, dtype=bool)
        for name, da in list(arrays.items()):
            inventory.append({'Variable': variable, 'Source': name, 'Start': str(pd.Timestamp(da.time.values[0]).date()),
                              'End': str(pd.Timestamp(da.time.values[-1]).date()), 'Months': da.sizes['time'],
                              'Lat_cells': da.sizes['lat'], 'Lon_cells': da.sizes['lon'], 'Input_units': da.attrs.get('units', ''),
                              'Assumed_analysis_units': UNITS[variable], 'Source_file': da.encoding.get('source', '')})
            if name in MODELS:
                if not np.array_equal(da.lat.values, grid.lat.values) or not np.array_equal(da.lon.values, grid.lon.values):
                    raise ValueError(f'{name}: model grids differ; explicit model remapping is required.')
            else:
                arrays[name] = remap_reference(da, grid, remap_coverage)

        if esa_file is None:
            model_masks = {name: conus.copy() for name in MODELS}
            percentages, methods, dominant = {}, {}, None
        else:
            pft_fractions, methods = load_pft_percentages(esa_file, grid)
            model_masks, percentages, _, dominant = build_model_pft_masks(pft_fractions, grid, pft_min_percent, remap_coverage)
            model_masks = {model: mask & conus for model, mask in model_masks.items()}
            if not any(bool(model_masks[name].any()) for name in MODELS[1:]):
                raise ValueError(f'{variable}: no cells exceed the ESA PFT threshold.')
            pft_maps[variable] = xr.Dataset({'conus_mask': conus.astype('int8'),
                                             'pft_percent': xr.concat([percentages[p] for p in ['PFT1', 'PFT7']],
                                                                      dim=pd.Index(['PFT1', 'PFT7'], name='pft')),
                                             'model_mask': xr.concat([model_masks[m].astype('int8') for m in MODELS],
                                                                     dim=pd.Index(MODELS, name='model'))})
            pft_maps[variable].attrs.update({'coverage_basis': 'Clipped ESA CCI fractional cover; missing pixels count as zero; full model-cell denominator',
                                             'threshold_operator': '>', 'threshold_percent': pft_min_percent,
                                             'combined_rule': 'TREES-NE > threshold OR TREES-BD > threshold',
                                             'default_rule': 'same as Combined',
                                             'alignment_methods': json.dumps(methods), 'esa_file': str(esa_file)})
            pft_maps[variable].to_netcdf(out_dir / f'{variable}_pft_coverage.nc')

        evaluated, full_evaluated, counts_by_ref, eligible_by_ref, complete_by_ref, valid_by_ref = {}, {}, {}, {}, {}, {}
        metric_support_by_ref, regional_series = {}, []
        periods[variable] = {}
        for ref in refs:
            # Each reference keeps its own months; all four models use precisely these same months.
            times = pd.DatetimeIndex(arrays[ref].time.values)
            for model in MODELS:
                times = times.intersection(pd.DatetimeIndex(arrays[model].time.values))
            times = times.sort_values()
            if len(times) < minimum_months:
                raise ValueError(f'{variable}/{ref}: only {len(times)} common months.')
            if not times.equals(pd.date_range(times[0], times[-1], freq='MS')):
                raise ValueError(f'{variable}/{ref}: common period contains missing monthly labels.')
            period = {'Start': str(times[0].date()), 'End': str(times[-1].date()), 'Months': len(times)}
            periods[variable][ref] = period
            paired = {name: arrays[name].sel(time=times) for name in MODELS + [ref]}
            valid = xr.concat([np.isfinite(da) for da in paired.values()], dim='source').all('source')
            counts = valid.sum('time')
            required = max(minimum_months, int(np.ceil(minimum_valid_fraction * len(times))))
            eligible = counts >= required
            complete = counts == len(times)
            scores = {model: metric_maps(paired[model], paired[ref], valid, required) for model in MODELS}
            metric_support = {metric: eligible & xr.concat([np.isfinite(scores[model][metric]) for model in MODELS],
                                                                dim='comparison').all('comparison') for metric in METRICS}
            counts_by_ref[ref], eligible_by_ref[ref], complete_by_ref[ref] = counts, eligible, complete
            valid_by_ref[ref], metric_support_by_ref[ref] = valid, metric_support
            baseline = scores['LHC0000']
            evaluated[ref], full_evaluated[ref] = {}, {}

            for model in MODELS:
                for metric in METRICS:
                    keep = metric_support[metric] & model_masks[model]
                    support_rows.append({'Variable': variable, 'Reference': ref, 'Model': model, 'Metric': metric,
                                         **period, 'Required_months': required, 'Cells': int(keep.sum()),
                                         'Area_km2': float(area.where(keep).sum() / 1e6),
                                         'Coverage_eligible_cells': int((eligible & model_masks[model]).sum()),
                                         'PFT_min_percent': pft_min_percent if esa_file is not None else np.nan})
                    if not bool(keep.any()):
                        warnings.warn(f'{variable}/{ref}/{model}/{metric}: no eligible cells.')

                score = scores[model].copy(deep=True)
                score_full = scores[model].copy(deep=True)
                for metric in METRICS:
                    score[metric] = score[metric].where(metric_support[metric] & model_masks[model])
                    score_full[metric] = score_full[metric].where(metric_support[metric] & conus)

                for field, metric, positive in [('Delta_KGE', 'KGE_Tang', True), ('RMSE_reduction', 'RMSE', False),
                                                ('AbsMBE_reduction', 'absMBE', False), ('Delta_r', 'r', True)]:
                    delta = scores[model][metric] - baseline[metric] if positive else baseline[metric] - scores[model][metric]
                    score[field] = delta.where(metric_support[metric] & model_masks[model])
                    score_full[field] = delta.where(metric_support[metric] & conus)

                evaluated[ref][model], full_evaluated[ref][model] = score, score_full
                for metric in METRICS:
                    keep, values = metric_support[metric] & model_masks[model], score[metric]
                    q25, median, q75 = weighted_quantiles(values.values, area.values)
                    denominator = float(area.where(keep).sum())
                    mean = float((values * area).sum() / denominator) if denominator else np.nan
                    absolute_rows.append({'Variable': variable, 'Reference': ref, 'Model': model, 'Metric': metric,
                                          'Units': '%' if metric == 'PBIAS' else UNITS[variable] if metric in ['RMSE', 'MBE', 'absMBE'] else '1',
                                          'Q25': q25, 'Median': median, 'Q75': q75, 'Area_weighted_mean': mean,
                                          'Cells': int(keep.sum()), 'Area_km2': denominator / 1e6, **period})
                if model != 'LHC0000':
                    for change, metric in [('Delta_KGE', 'KGE_Tang'), ('RMSE_reduction', 'RMSE'),
                                           ('AbsMBE_reduction', 'absMBE'), ('Delta_r', 'r')]:
                        keep, values = metric_support[metric] & model_masks[model], score[change]
                        q25, median, q75 = weighted_quantiles(values.values, area.values)
                        denominator = float(area.where(keep).sum())
                        fractions = {label: 100 * float(area.where(keep & condition).sum()) / denominator if denominator else np.nan
                                     for label, condition in [('Area_improved_pct', values > 0), ('Area_degraded_pct', values < 0), ('Area_equal_pct', values == 0)]}
                        change_rows.append({'Variable': variable, 'Reference': ref, 'Model': model, 'Change': change,
                                            'Q25': q25, 'Median': median, 'Q75': q75, **fractions,
                                            'Cells': int(keep.sum()), 'Area_km2': denominator / 1e6, **period})

                # Use cells meeting the same >=95% valid-month criterion as the grid-cell evaluation.
                # Missing cell-months remain excluded consistently across all models and the reference.
                regional_keep = eligible & model_masks[model]
                weights = area.where(regional_keep, 0)
                denom = float(weights.sum())
                if denom == 0:
                    warnings.warn(f'{variable}/{ref}/{model}: no eligible cells for regional monthly means.')
                    continue
                means = {name: paired[name].where(valid).weighted(weights).mean(('lat', 'lon'))
                         for name in [model, 'LHC0000', ref]}
                monthly_valid = np.isfinite(means[model]) & np.isfinite(means['LHC0000']) & np.isfinite(means[ref])
                regional_series.append(xr.Dataset({'simulation': means[model], 'default': means['LHC0000'],
                                                   'observation': means[ref]}).expand_dims(model=[model], reference=[ref]))
                regional_score = metric_maps(means[model], means[ref], monthly_valid, minimum_months)
                default_score = metric_maps(means['LHC0000'], means[ref], monthly_valid, minimum_months)
                
                regional_rows.append({
                    'Variable': variable, 'Reference': ref, 'Model': model,
                    **{metric: float(regional_score[metric]) for metric in METRICS},
                    **{f'Default_{metric}': float(default_score[metric]) for metric in METRICS},
                    'Delta_KGE': float(regional_score['KGE_Tang'] - default_score['KGE_Tang']),
                    'RMSE_reduction': float(default_score['RMSE'] - regional_score['RMSE']),
                    'AbsMBE_reduction': float(abs(default_score['MBE']) - abs(regional_score['MBE'])),
                    'Regional_mean_model': float(means[model].where(monthly_valid).mean()),
                    'Regional_mean_default': float(means['LHC0000'].where(monthly_valid).mean()),
                    'Regional_mean_reference': float(means[ref].where(monthly_valid).mean()),
                    'Cells': int(regional_keep.sum()), 'Area_km2': denom / 1e6,
                    'Valid_months': int(monthly_valid.sum()), **period
                })
                
                # regional_score = metric_maps(means[model], means[ref], monthly_valid, minimum_months)
                # regional_rows.append({'Variable': variable, 'Reference': ref, 'Model': model,
                #                       **{metric: float(regional_score[metric]) for metric in METRICS},
                #                       'Cells': int(regional_keep.sum()), 'Area_km2': denom / 1e6,
                #                       'Valid_months': int(monthly_valid.sum()), **period})

        # Only concatenate available model/reference series; no assumed complete 4 x 4 grid.
        if regional_series:
            all_months = pd.DatetimeIndex(sorted(set(np.concatenate([item.time.values for item in regional_series]))))
            aligned_series = [item.reindex(time=all_months) for item in regional_series]
            monthly = xr.combine_by_coords(aligned_series, combine_attrs='override', join='outer')
            monthly.to_netcdf(out_dir / f'{variable}_regional_mean_monthly.nc')

        def stack_scores(source):
            return xr.concat([xr.concat([source[ref][model] for model in MODELS], dim=pd.Index(MODELS, name='model'))
                              for ref in refs], dim=pd.Index(refs, name='reference'))

        full = stack_scores(full_evaluated)
        full['conus_mask'] = conus.astype('int8')
        full['cell_area_m2'] = area
        full.attrs.update({'spatial_mask': 'CONUS polygon only, no PFT filtering',
                           'temporal_support': 'reference-specific; identical across four model runs per reference',
                           'shapefile': str(shapefile) if shapefile is not None else 'none'})
        full.to_netcdf(out_dir / f'{variable}_metric_maps_full_conus.nc')

        combined = stack_scores(evaluated)
        def stack_ref(mapping):
            return xr.concat([mapping[ref] for ref in refs], dim=pd.Index(refs, name='reference'), join='outer')
        combined['common_month_count'] = stack_ref(counts_by_ref)
        combined['coverage_eligible'] = stack_ref(eligible_by_ref).astype('int8')
        combined['complete_temporal_coverage'] = stack_ref(complete_by_ref).astype('int8')
        # time arrays differ by reference, so missing months in this outer-joined array become 0
        combined['common_sample_valid'] = stack_ref(valid_by_ref).fillna(False).astype('int8')
        combined['cell_area_m2'] = area
        combined['conus_mask'] = conus.astype('int8')
        if dominant is not None:
            combined['dominant_pft'] = dominant
        combined['model_pft_mask'] = xr.concat([model_masks[m].astype('int8') for m in MODELS], dim=pd.Index(MODELS, name='model'))
        if percentages:
            combined['pft_percent'] = xr.concat([percentages[p] for p in ['PFT1', 'PFT7']], dim=pd.Index(['PFT1', 'PFT7'], name='pft'))
            combined['pft_percent'].attrs['units'] = '% of grid-cell area'
        for metric in METRICS:
            combined[f'support_{metric}'] = xr.concat([stack_ref({ref: metric_support_by_ref[ref][metric] & model_masks[model] for ref in refs})
                                                        for model in MODELS], dim=pd.Index(MODELS, name='model'))
        for field in ['RMSE', 'MBE', 'absMBE', 'RMSE_reduction', 'AbsMBE_reduction']:
            combined[field].attrs['units'] = UNITS[variable]
        combined['NRMSE'].attrs.update({'units': '1', 'normalization': 'RMSE / positive reference time-series mean (per grid cell)'})
        combined['PBIAS'].attrs.update({'units': '%', 'sign_convention': '100 * (model - reference) / positive reference time-series mean'})
        combined.attrs.update({'KGE_definition': 'Tang et al. 2021 KGE double prime', 'standard_deviation_ddof': 0,
                               'sampling': 'reference-specific matched months and common finite cell-months across four models',
                               'spatial_mask': 'CONUS and ESA tree cover above threshold' if esa_file is not None else 'CONUS only',
                               'pft_threshold_percent': pft_min_percent if esa_file is not None else 'none',
                               'reference_periods': json.dumps(periods[variable]),
                               'area_convention': 'whole spherical cells; no polygon fractions'})
        combined.to_netcdf(out_dir / f'{variable}_metric_maps_masked.nc')
        maps[variable] = combined

    summary, changes = pd.DataFrame(absolute_rows), pd.DataFrame(change_rows)
    regional, support, inventory = pd.DataFrame(regional_rows), pd.DataFrame(support_rows), pd.DataFrame(inventory)
    for name, frame in [('gridcell_summary', summary), ('paired_changes', changes), ('regional_mean_skill', regional),
                        ('evaluation_support', support), ('input_inventory', inventory)]:
        frame.to_csv(out_dir / f'{name}.csv', index=False)
    manuscript = summary.pivot(index=['Variable', 'Reference', 'Model'], columns='Metric', values='Median').reset_index()
    kge_changes = changes[changes.Change == 'Delta_KGE'][['Variable', 'Reference', 'Model', 'Median', 'Area_improved_pct']].rename(columns={'Median': 'Median_cell_Delta_KGE'})
    manuscript.merge(kge_changes, how='left', on=['Variable', 'Reference', 'Model']).to_csv(out_dir / 'performance_table_medians.csv', index=False)
    metadata = {'periods': periods, 'models': LABELS, 'references': REFERENCES, 'units': UNITS,
                'minimum_valid_fraction': minimum_valid_fraction, 'minimum_months': minimum_months, 'remap_coverage': remap_coverage,
                'esa_pft_file': str(esa_file) if esa_file is not None else None,
                'conus_shapefile': str(shapefile) if shapefile is not None else None,
                'pft_min_percent': pft_min_percent if esa_file is not None else None,
                'pft_coverage_basis': 'ESA CCI clipped fractional tree cover, full-model-cell coverage required',
                'model_spatial_masks': {'LHC0000': 'TREES-NE or TREES-BD > threshold', 'LHC0626': 'TREES-NE > threshold',
                                        'LHC0443': 'TREES-BD > threshold', 'LHC0781': 'TREES-NE or TREES-BD > threshold'} if esa_file is not None else None,
                'default_comparison': 'optimized minus matched Default on optimized mask; descriptive Default uses union',
                'remapping': 'reference: spherical area overlap; ESA: GDAL average in geographic coordinates (approximate)',
                'input_conversion': 'none; user-supplied monthly totals', 'KGE_sd_ddof': 0,
                'spatial_support': 'reference-specific common model support intersected with each PFT mask',
                'quantiles': 'inverse area-weighted empirical CDF',
                'NRMSE_definition': 'RMSE / reference time-series mean, dimensionless, per grid cell',
                'PBIAS_definition': '100 * (model mean - reference mean) / reference mean; positive is overestimation',
                'change_direction': 'positive is improvement for every saved change',
                'area_equal_definition': 'exactly zero numerical change; no practical-significance threshold',
                'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                             'xarray': xr.__version__, 'scipy': scipy.__version__}}
    if '__file__' in globals():
        metadata['analysis_code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out_dir / 'analysis_settings.json').write_text(json.dumps(metadata, indent=2))
    save_gridcell_values(maps, out_dir)
    figures = {}
    if make_plots:
        figures['box'] = performance_figure(maps, out_dir, kind='box', rmse_metric=rmse_metric, bias_metric=bias_metric)
        figures['violin'] = performance_figure(maps, out_dir, kind='violin', rmse_metric=rmse_metric, bias_metric=bias_metric)
    print(f'Saved reference-specific regional performance results to {out_dir.resolve()}')
    return {'summary': summary, 'changes': changes, 'regional': regional, 'support': support,
            'inventory': inventory, 'maps': maps, 'pft_maps': pft_maps, 'periods': periods, 'figures': figures}
