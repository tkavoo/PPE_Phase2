import json
import geopandas as gpd
from matplotlib.colors import ListedColormap, TwoSlopeNorm, Normalize
from matplotlib.ticker import MaxNLocator

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory
from pathlib import Path
from regional_performance_pft import prepare_array, remap_reference


MODELS = ('LHC0000', 'LHC0626', 'LHC0443', 'LHC0781')
LABELS = {'LHC0000': 'Default', 'LHC0626': 'Needleleaf', 'LHC0443': 'Broadleaf', 'LHC0781': 'Combined'}
COLORS = {'LHC0000': '#FF0000', 'LHC0626': '#0072B2', 'LHC0443': '#E69F00', 'LHC0781': '#009E73'}
REFERENCES = {'et': ['GLEAM', 'MODIS', 'FLUXCOM', 'ERA5-Land'], 'gpp': ['AVHRR', 'MODIS', 'FLUXCOM', 'GOSIF']}
TITLES = {'et': 'Evapotranspiration', 'gpp': 'Gross Primary Productivity'}
CHANGE_FIELDS = {'Delta_KGE': ('ΔKGE″', 'KGE_Tang'), 'RMSE_reduction': ('RMSE reduction', 'RMSE'),
                 'AbsMBE_reduction': ('|MBE| reduction', 'absMBE'), 'Delta_r': ('ΔPearson r', 'r')}


def _save_figure(fig, out_dir, filename, formats=('png', 'svg'), dpi=300):
    if out_dir is None: return
    path = Path(out_dir); path.mkdir(parents=True, exist_ok=True)
    for ext in formats: fig.savefig(path / f'{filename}.{ext}', dpi=dpi, bbox_inches='tight')


def _periods(out_dir):
    with open(Path(out_dir) / 'analysis_settings.json') as f: return json.load(f)['periods']


def _reference_labels(periods, variable, references):
    names = {'FLUXCOM': 'FLUXCOM-X', 'AVHRR': 'AVHRR-GLASS'}
    return [f'{names.get(ref, ref)}\n({periods[variable][ref]["Start"][:4]}–{periods[variable][ref]["End"][:4]})' for ref in references]


def _legend(fig, models, y=0.005, fontsize=10):
    handles = [Patch(facecolor=COLORS[m], edgecolor=COLORS[m], alpha=0.65, label=LABELS[m]) for m in models]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, y), ncol=len(models), frameon=False, fontsize=fontsize)


def calculate_monthly_metric(obs, sim, metric, min_reference=1e-8, nrmse_normalization='std'):
    """Calculate a metric across years for one calendar month at each grid cell."""
    metric = metric.upper()
    obs_mean, sim_mean = obs.mean('time'), sim.mean('time')
    error = sim - obs

    if metric == 'PBIAS':
        return (100 * (sim_mean - obs_mean) / obs_mean).where(abs(obs_mean) > min_reference)
    if metric == 'MBE':
        return error.mean('time')

    rmse = np.sqrt((error ** 2).mean('time'))
    if metric == 'RMSE':
        return rmse

    if metric == 'NRMSE':
        if nrmse_normalization == 'std':
            denominator = obs.std('time', ddof=0)
        elif nrmse_normalization == 'mean':
            denominator = abs(obs_mean)
        elif nrmse_normalization == 'range':
            denominator = obs.max('time') - obs.min('time')
        else:
            raise ValueError("nrmse_normalization must be 'std', 'mean', or 'range'.")
        return (rmse / denominator).where(denominator > min_reference)

    obs_std, sim_std = obs.std('time', ddof=0), sim.std('time', ddof=0)
    covariance = ((obs - obs_mean) * (sim - sim_mean)).mean('time')
    r = (covariance / (obs_std * sim_std)).where((obs_std > min_reference) & (sim_std > min_reference)).clip(min=-1, max=1)

    if metric == 'R':
        return r
    if metric == 'KGE':
        alpha, beta = sim_std / obs_std, (sim_mean - obs_mean) / obs_std
        kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + beta ** 2)
        return kge.where(obs_std > min_reference)

    raise ValueError(f'Unsupported metric: {metric}')


def plot_monthly_metrics(data, out_dir, metric='PBIAS', minimum_valid_fraction=0.95, minimum_years=10, remap_coverage=0.99,
                         min_reference=1e-8, nrmse_normalization='std', ylimits=None, show_improvement=False,
                         annotation_fontsize=6.5, figsize=(14, 11), save=True, figure_dir=None, figure_name=None,
                         table_name=None, formats=('svg',)):
    metric = metric.upper()
    supported = ['PBIAS', 'MBE', 'RMSE', 'NRMSE', 'KGE', 'R']
    if metric not in supported:
        raise ValueError(f'Metric must be one of {supported}')

    models = list(MODELS)
    optimized = models[1:]
    labels = {'LHC0000': 'Default', 'LHC0626': 'Needleleaf', 'LHC0443': 'Broadleaf', 'LHC0781': 'Combined'}
    colors = {'LHC0000': '#FF0000', 'LHC0626': '#0072B2', 'LHC0443': '#E69F00', 'LHC0781': '#009E73'}
    references = REFERENCES
    months = np.arange(1, 13)
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    higher_better = metric in ('KGE', 'R')
    absolute_better = metric in ('PBIAS', 'MBE')
    units = {'PBIAS': '%', 'MBE': {'et': 'mm month$^{-1}$', 'gpp': 'g C m$^{-2}$ month$^{-1}$'},
             'RMSE': {'et': 'mm month$^{-1}$', 'gpp': 'g C m$^{-2}$ month$^{-1}$'},
             'NRMSE': 'dimensionless', 'KGE': 'dimensionless', 'R': 'dimensionless'}

    out_dir = Path(out_dir)
    figure_dir = Path(figure_dir) if figure_dir is not None else out_dir
    if save:
        figure_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 2, figsize=figsize)
    offsets = np.linspace(-0.30, 0.30, len(models))
    width = 0.17
    results = []

    # ESA-based masks and grid-cell areas from regional analysis
    masks_by_variable, areas = {}, {}
    for variable in ('et', 'gpp'):
        with xr.open_dataset(out_dir / f'{variable}_metric_maps_masked.nc') as ds:
            masks_by_variable[variable] = {model: ds.model_pft_mask.sel(model=model).astype(bool).load() for model in models}
            areas[variable] = ds.cell_area_m2.load()

    for col, variable in enumerate(('et', 'gpp')):
        refs, masks, area = references[variable], masks_by_variable[variable], areas[variable]
        model_arrays = {model: prepare_array(data[variable][model]) for model in models}
        grid = model_arrays['LHC0000']

        for row, ref in enumerate(refs):
            ax = axes[row, col]
            transform = blended_transform_factory(ax.transData, ax.transAxes)
            reference_array = remap_reference(prepare_array(data[variable][ref]), grid, remap_coverage)

            times = pd.DatetimeIndex(reference_array.time.values)
            for model in models:
                times = times.intersection(pd.DatetimeIndex(model_arrays[model].time.values))
            times = times.sort_values()

            if times.empty:
                raise ValueError(f'{variable}/{ref}: no overlapping months.')

            arrays = {model: model_arrays[model].sel(time=times) for model in models}
            arrays[ref] = reference_array.sel(time=times)

            for month in months:
                if month % 2 == 0:
                    ax.axvspan(month - 0.5, month + 0.5, color='0.96', zorder=0)

                monthly = {name: da.where(da.time.dt.month == month, drop=True) for name, da in arrays.items()}
                n_years = monthly[ref].sizes['time']
                required = max(minimum_years, int(np.ceil(minimum_valid_fraction * n_years)))

                if n_years < required:
                    continue

                # Identical valid years across observations and all four simulations
                valid = xr.concat([np.isfinite(da) for da in monthly.values()], dim='source').all('source')
                eligible = valid.sum('time') >= required
                obs = monthly[ref].where(valid)

                metric_arrays = {}
                for model in models:
                    sim = monthly[model].where(valid)
                    result = calculate_monthly_metric(obs, sim, metric, min_reference=min_reference, nrmse_normalization=nrmse_normalization)
                    metric_arrays[model] = result.where(eligible)

                default_metric = metric_arrays['LHC0000']

                for model, offset in zip(models, offsets):
                    metric_map = metric_arrays[model].where(masks[model])
                    values = metric_map.values.ravel()
                    values = values[np.isfinite(values)]

                    if values.size == 0:
                        continue

                    # Area improved relative to Default, using matched grid cells
                    pct_improved, comparable_cells = np.nan, 0

                    if model != 'LHC0000':
                        common_mask = masks['LHC0000'] & masks[model] & np.isfinite(default_metric) & np.isfinite(metric_arrays[model])
                        current, baseline = metric_arrays[model].where(common_mask), default_metric.where(common_mask)

                        if higher_better:
                            improved = current > baseline
                        elif absolute_better:
                            improved = abs(current) < abs(baseline)
                        else:
                            improved = current < baseline

                        weights = area.where(common_mask, 0)
                        total_area = float(weights.sum())
                        comparable_cells = int(common_mask.sum())

                        if total_area > 0:
                            pct_improved = 100 * float(weights.where(improved, 0).sum()) / total_area

                    # Monthly spatial distribution
                    ax.boxplot([values], positions=[month + offset], widths=width, whis=(5, 95), showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=colors[model], edgecolor=colors[model], alpha=0.70, linewidth=1),
                               medianprops=dict(color='black', linewidth=1.1), whiskerprops=dict(color=colors[model], linewidth=0.9),
                               capprops=dict(color=colors[model], linewidth=0.9), zorder=3)

                    if show_improvement and model != 'LHC0000' and np.isfinite(pct_improved):
                        idx = optimized.index(model)
                        ax.text(month, 0.975 - idx * 0.055, f'{pct_improved:.0f}%', transform=transform, ha='center', va='top',
                                fontsize=annotation_fontsize, fontweight='bold', color=colors[model],
                                bbox=dict(facecolor='white', edgecolor='none', alpha=0.80, pad=0.3), zorder=8)

                    results.append({
                        'Variable': variable.upper(), 'Reference': ref, 'Month': month, 'Model': model, 'Metric': metric,
                        'Median': float(np.median(values)), 'Mean': float(np.mean(values)),
                        'Q25': float(np.percentile(values, 25)), 'Q75': float(np.percentile(values, 75)),
                        'Area_improved_pct': pct_improved, 'Cells': len(values),
                        'Comparable_cells': comparable_cells, 'Years': n_years
                    })

            # Subplot styling
            ref_name = {'FLUXCOM': 'FLUXCOM-X', 'AVHRR': 'AVHRR-GLASS'}.get(ref, ref)
            ax.set_title(f'{ref_name} ({times[0].year}–{times[-1].year})', fontsize=11)
            ax.set_xlim(0.4, 12.6)
            ax.set_xticks(months)
            ax.set_xticklabels(month_labels, fontsize=9)
            ax.axhline(1 if metric == 'KGE' else 0, color='0.20', linestyle='--', linewidth=1.1, zorder=1)

            if ylimits is not None and ylimits.get(variable) is not None:
                ax.set_ylim(*ylimits[variable])

            ax.grid(axis='y', linestyle=':', alpha=0.35)
            ax.spines[['top', 'right']].set_visible(False)

            ax.text(0.02, 0.98, f'({chr(97 + row * 2 + col)})', transform=ax.transAxes, ha='left', va='top',
                    fontsize=11, bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5), zorder=9)

            if col == 0:
                unit = units[metric]
                unit = unit[variable] if isinstance(unit, dict) else unit
                ylabel = f'{metric} ({unit})' if metric in ('PBIAS', 'MBE', 'RMSE') else metric
                ax.set_ylabel(ylabel, fontsize=11)

            if row == 3:
                ax.set_xlabel('Month', fontsize=11)

    # Figure headings and legend
    fig.text(0.27, 0.985, 'Evapotranspiration', ha='center', va='top', fontsize=13)
    fig.text(0.73, 0.985, 'Gross Primary Productivity', ha='center', va='top', fontsize=13)

    handles = [Patch(facecolor=colors[m], edgecolor=colors[m], alpha=0.70, label=labels[m]) for m in models]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.008), ncol=4, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.09, top=0.94, hspace=0.35, wspace=0.28)

    # Save figures and monthly summary
    if save:
        filename = figure_name or f'Fig_3.13_seasonal_{metric.lower()}_all_references'
        for suffix in formats:
            fig.savefig(figure_dir / f'{filename}.{suffix}', dpi=300, bbox_inches='tight')

    table = pd.DataFrame(results)
    if save:
        table.to_csv(figure_dir / (table_name or f'Fig_3.13_seasonal_{metric.lower()}_all_references.csv'), index=False)

    return fig, table

def plot_regional_pft_and_kge_changes(out_dir, shapefile, threshold=25.0, figure_dir=None,
                                      figure_name='Fig_3.12_kge_pft', formats=('png', 'svg'), save=True, show=False):
    out_dir = Path(out_dir)
    figure_dir = Path(figure_dir) if figure_dir is not None else out_dir
    if save: figure_dir.mkdir(parents=True, exist_ok=True)
    model_ids = ['LHC0626', 'LHC0443', 'LHC0781']
    model_labels = {'LHC0626': 'NET', 'LHC0443': 'BDT', 'LHC0781': 'Combined'}
    display_labels = {'NET': 'Needleleaf', 'BDT': 'Broadleaf', 'Combined': 'Combined'}
    colors = {'LHC0626': '#0072B2', 'LHC0443': '#E69F00', 'LHC0781': '#009E73'}
    map_colors = {'NET': '#0072B2', 'BDT': '#E69F00', 'Combined': '#009E73'}
    references = {'et': ['GLEAM', 'MODIS', 'FLUXCOM', 'ERA5-Land'],
                  'gpp': ['AVHRR', 'MODIS', 'FLUXCOM', 'GOSIF']}

    with open(out_dir / 'analysis_settings.json') as f:
        periods = json.load(f)['periods']

    with xr.open_dataset(out_dir / 'et_pft_coverage.nc') as source:
        pft = source.load()
    saved_threshold = float(pft.attrs.get('threshold_percent', np.nan))
    if np.isfinite(saved_threshold) and not np.isclose(saved_threshold, threshold):
        raise ValueError(f'Figure threshold {threshold}% differs from analysis threshold {saved_threshold}%. Re-run analysis to change masks.')
    if 'model_mask' not in pft or not {'lat', 'lon', 'model'}.issubset(pft.model_mask.dims):
        raise ValueError('et_pft_coverage.nc must contain model_mask(model, lat, lon).')
    masks = {label: pft.model_mask.sel(model=model).astype(bool) for model, label in model_labels.items()}
    if not np.array_equal(masks['Combined'].values, (masks['NET'] | masks['BDT']).values):
        raise ValueError('Combined ESA mask does not equal NET | BDT.')

    with xr.open_dataset(out_dir / 'gpp_pft_coverage.nc') as source:
        gpp_masks = source.model_mask.load()
    for model, label in model_labels.items():
        other = gpp_masks.sel(model=model).astype(bool)
        if not masks[label].lat.equals(other.lat) or not masks[label].lon.equals(other.lon):
            raise ValueError(f'ET and GPP PFT grids differ for {model}.')
        if not np.array_equal(masks[label].values, other.values):
            raise ValueError(f'ET and GPP ESA masks differ for {model}; cannot represent both with one map.')

    regions = gpd.read_file(shapefile).to_crs('EPSG:4326')
    regions = regions.loc[regions.geometry.notna() & ~regions.geometry.is_empty]
    bounds = regions.total_bounds

    fig = plt.figure(figsize=(14, 7.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.9], hspace=0.35)
    gs_maps = outer[0].subgridspec(1, 3, wspace=0.08)
    ax_map1 = fig.add_subplot(gs_maps[0, 0])
    ax_map2 = fig.add_subplot(gs_maps[0, 1], sharex=ax_map1, sharey=ax_map1)
    ax_map3 = fig.add_subplot(gs_maps[0, 2], sharex=ax_map1, sharey=ax_map1)
    gs_kge = outer[1].subgridspec(1, 2, wspace=0.45)
    ax_et = fig.add_subplot(gs_kge[0, 0])
    ax_gpp = fig.add_subplot(gs_kge[0, 1], sharex=ax_et)

    for ax, name, letter in zip([ax_map1, ax_map2, ax_map3], ['NET', 'BDT', 'Combined'], ['(a)', '(b)', '(c)']):
        mask = masks[name]
        field = xr.where(mask, 1.0, np.nan)
        ax.pcolormesh(field.lon, field.lat, field, shading='auto', cmap=ListedColormap([map_colors[name]]), vmin=0, vmax=1)
        regions.boundary.plot(ax=ax, color='0.35', linewidth=0.5, zorder=3)
        # ax.set_title(f'{name} (n={int(mask.sum())})', fontsize=11)
        ax.set_title(display_labels[name], fontsize=11)
        ax.set_xlim(bounds[0], bounds[2]); ax.set_ylim(bounds[1], bounds[3])
        ax.set_xlabel('Longitude', fontsize=9)
        ax.tick_params(labelsize=8, length=3)
        ax.text(0.02, 0.04, letter, transform=ax.transAxes, ha='left', va='bottom', fontsize=11)
    ax_map1.set_ylabel('Latitude', fontsize=9)

    def draw_kge_panel(ax, variable, panel_label):
        with xr.open_dataset(out_dir / f'{variable}_metric_maps_masked.nc') as source:
            ds = source.load()
        area = ds['cell_area_m2']
        refs = references[variable]
        offsets = np.linspace(-0.24, 0.24, len(model_ids))
        width = 0.19
        panel_changes = {}

        for y in range(len(refs)):
            if y % 2:
                ax.axhspan(y - 0.48, y + 0.48, color='0.96', zorder=0)

        for model, offset in zip(model_ids, offsets):
            distributions, positions = [], []
            for i, ref in enumerate(refs):
                default = ds['KGE_Tang'].sel(model='LHC0000', reference=ref)
                optimized = ds['KGE_Tang'].sel(model=model, reference=ref)
                difference = optimized - default
                valid = np.isfinite(difference)
                values = difference.where(valid).values.ravel()
                values = values[np.isfinite(values)]
                if values.size == 0:
                    continue
                weights = area.where(valid, 0)
                total_area = float(weights.sum())
                pct_improved = 100 * float(weights.where(difference > 0, 0).sum()) / total_area if total_area > 0 else np.nan
                distributions.append(values)
                positions.append(i + offset)
                panel_changes[(ref, model)] = {'median': float(np.median(values)), 'area_improved': pct_improved, 'cells': len(values)}
            if not distributions:
                continue
            ax.boxplot(distributions, positions=positions, vert=False, widths=width, whis=(5, 95), showfliers=False,
                       patch_artist=True, boxprops=dict(facecolor=colors[model], edgecolor=colors[model], alpha=0.65, linewidth=1),
                       medianprops=dict(color='black', linewidth=1.2), whiskerprops=dict(color=colors[model], linewidth=1),
                       capprops=dict(color=colors[model], linewidth=1), zorder=3)

        ax.axvline(0, color='0.25', linestyle='--', linewidth=1, zorder=1)
        ax.set_yticks(np.arange(len(refs)))
        ref_labels = [f'{"FLUXCOM-X" if ref == "FLUXCOM" else "AVHRR-GLASS" if ref == "AVHRR" else ref}\n'
                      f'({periods[variable][ref]["Start"][:4]}–{periods[variable][ref]["End"][:4]})' for ref in refs]
        ax.set_yticklabels(ref_labels, fontsize=10)
        ax.set_ylim(-0.5, len(refs) - 0.5); ax.invert_yaxis()
        ax.set_title({'et': 'Evapotranspiration', 'gpp': 'Gross Primary Productivity'}[variable], fontsize=12)
        ax.set_xlabel(r'$\Delta$KGE (Optimized $-$ Default)', fontsize=12)
        ax.grid(axis='x', linestyle=':', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
        ax.text(0.02, 0.04, panel_label, transform=ax.transAxes, ha='left', va='bottom', fontsize=11)
        return panel_changes

    et_changes = draw_kge_panel(ax_et, 'et', '(d)')
    gpp_changes = draw_kge_panel(ax_gpp, 'gpp', '(e)')
    handles = [Patch(facecolor=colors[m], edgecolor=colors[m], alpha=0.65, label=display_labels[model_labels[m]]) for m in model_ids]
    # handles = [Patch(facecolor=colors[m], edgecolor=colors[m], alpha=0.65, label=model_labels[m]) for m in model_ids]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.90, bottom=0.12, top=0.95)
    if save:
        for suffix in formats:
            fig.savefig(figure_dir / f'{figure_name}.{suffix}', dpi=300, bbox_inches='tight')
    if show: plt.show()
    return fig, masks, {'et': et_changes, 'gpp': gpp_changes}


# ---------------------------------------------------------------------------
# Regional metric distributions: saved ESA-masked evaluation (Figure 3.12)
# ---------------------------------------------------------------------------
def plot_regional_metric_performance(out_dir, figure_dir=None, figure_name='Fig_3.12_metric',
                                     formats=('png', 'svg'), metrics=('NRMSE', 'r', 'PBIAS'),
                                     figsize=(12, 11), save=True, show=False):
    """Plot saved grid-cell metrics. No metrics, masks or temporal support are recalculated."""
    out_dir = Path(out_dir)
    periods = _periods(out_dir)
    metric_labels = {'NRMSE': 'NRMSE', 'r': 'Pearson r', 'PBIAS': 'PBIAS [%]',
                     'KGE_Tang': 'KGE″', 'RMSE': 'RMSE', 'MBE': 'MBE'}
    fig, axes = plt.subplots(len(metrics), 2, figsize=figsize, squeeze=False)
    offsets = np.linspace(-0.30, 0.30, len(MODELS))
    results = {}
    for col, variable in enumerate(('et', 'gpp')):
        with xr.open_dataset(out_dir / f'{variable}_metric_maps_masked.nc') as source:
            ds = source[list(dict.fromkeys([*metrics, 'cell_area_m2']))].load()
        area = ds.cell_area_m2
        for row, metric in enumerate(metrics):
            if metric not in ds: raise KeyError(f'{variable}: {metric} is not in saved metric maps')
            ax = axes[row, col]; results[(variable, metric)] = {}
            for i in range(len(REFERENCES[variable])):
                if i % 2: ax.axhspan(i - 0.48, i + 0.48, color='0.96', zorder=0)
            for model, offset in zip(MODELS, offsets):
                distributions, positions = [], []
                for i, ref in enumerate(REFERENCES[variable]):
                    score = ds[metric].sel(model=model, reference=ref)
                    default = ds[metric].sel(model='LHC0000', reference=ref)
                    values = score.values.ravel(); values = values[np.isfinite(values)]
                    if not values.size: continue
                    pct = np.nan
                    if model != 'LHC0000':
                        valid = np.isfinite(score) & np.isfinite(default)
                        if metric in ('NRMSE', 'RMSE'): gain = default - score
                        elif metric in ('PBIAS', 'MBE'): gain = abs(default) - abs(score)
                        else: gain = score - default
                        weights = area.where(valid, 0); total = float(weights.sum())
                        if total > 0: pct = 100 * float(weights.where(gain > 0, 0).sum()) / total
                    distributions.append(values); positions.append(i + offset)
                    results[(variable, metric)][(ref, model)] = {'median': float(np.median(values)),
                                                                  'area_improved': pct, 'cells': len(values)}
                if distributions:
                    ax.boxplot(distributions, positions=positions, vert=False, widths=0.15, whis=(5, 95),
                               showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=COLORS[model], edgecolor=COLORS[model], alpha=0.65, linewidth=1),
                               medianprops=dict(color='black', linewidth=1.2),
                               whiskerprops=dict(color=COLORS[model], linewidth=1),
                               capprops=dict(color=COLORS[model], linewidth=1), zorder=3)
            if metric == 'PBIAS': ax.axvline(0, color='0.25', linestyle='--', linewidth=1)
            elif metric in ('r', 'KGE_Tang'): ax.axvline(1, color='0.5', linestyle=':', linewidth=1)
            ax.set_yticks(np.arange(len(REFERENCES[variable])))
            ax.set_yticklabels(_reference_labels(periods, variable, REFERENCES[variable]), fontsize=9)
            ax.set_ylim(-0.5, len(REFERENCES[variable]) - 0.5); ax.invert_yaxis()
            if row == 0: ax.set_title(TITLES[variable], fontsize=12)
            ax.set_xlabel(metric_labels.get(metric, metric), fontsize=10)
            ax.text(0.02, 0.04, f'({chr(97 + row * 2 + col)})', transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=11)
            ax.grid(axis='x', linestyle=':', alpha=0.3)
            ax.spines[['top', 'right']].set_visible(False)
    _legend(fig, MODELS)
    fig.subplots_adjust(left=0.15, right=0.90, bottom=0.10, top=0.95, hspace=0.35, wspace=0.38)
    if save: _save_figure(fig, figure_dir or out_dir, figure_name, formats)
    if show: plt.show()
    return fig, results


# ---------------------------------------------------------------------------
# Spatial maps: absolute metric fields or improvements relative to default
# ---------------------------------------------------------------------------
def load_metric_maps(out_dir, masked=True, variables=('et', 'gpp')):
    """Load only saved metric fields (not the large time-dependent sampling masks)."""
    suffix = '_metric_maps_masked.nc' if masked else '_metric_maps_full_conus.nc'
    fields = ('KGE_Tang', 'NRMSE', 'RMSE', 'r', 'PBIAS', 'MBE', 'absMBE',
              'Delta_KGE', 'RMSE_reduction', 'AbsMBE_reduction', 'Delta_r', 'cell_area_m2')
    result = {}
    for variable in variables:
        with xr.open_dataset(Path(out_dir) / f'{variable}{suffix}') as ds:
            result[variable] = ds[[f for f in fields if f in ds]].load()
    return result


def plot_spatial_metrics(maps, out_dir=None, metric='KGE_Tang', variables=('et', 'gpp'),
                         models=('LHC0000', 'LHC0626', 'LHC0443', 'LHC0781'),
                         references=None, boundaries=None, filename=None, limits=None,
                         percentile=98, cmap=None, figsize=None, formats=('png', 'svg'),
                         save=True, show=False):
    """Absolute metric maps: each row is a variable/model and columns are references.

    For example, use models=('LHC0000', 'LHC0626', 'LHC0443', 'LHC0781') to
    compare default with all three optimizations. Missing cells remain uncolored.
    """
    return _plot_spatial(maps, out_dir, field=metric, variables=variables, models=models,
                         references=references, boundaries=boundaries, filename=filename,
                         limits=limits, percentile=percentile, cmap=cmap, figsize=figsize,
                         formats=formats, save=save, show=show, is_change=False)


def plot_spatial_changes(maps, out_dir=None, change='Delta_KGE', variables=('et', 'gpp'),
                         models=('LHC0781',), references=None, boundaries=None, filename=None,
                         limits=None, percentile=98, cmap=None, figsize=None,
                         formats=('png', 'svg'), save=True, show=False):
    """Improvement maps from saved Step-1 fields; positive values always mean improvement."""
    if change not in CHANGE_FIELDS: raise ValueError(f'Unsupported change: {change}; choose {list(CHANGE_FIELDS)}')
    return _plot_spatial(maps, out_dir, field=change, variables=variables, models=models,
                         references=references, boundaries=boundaries, filename=filename,
                         limits=limits, percentile=percentile, cmap=cmap, figsize=figsize,
                         formats=formats, save=save, show=show, is_change=True)

def _plot_spatial(maps, out_dir, field, variables, models, references, boundaries,
                  filename, limits, percentile, cmap, figsize, formats, save, show, is_change):
    variables, models = tuple(variables), tuple(models)

    if not variables or not models or not 0 < percentile <= 100:
        raise ValueError("Invalid variables/models/percentile")
    if is_change and 'LHC0000' in models:
        raise ValueError("Change maps cannot include Default")
    if any(v not in maps for v in variables):
        raise KeyError("Requested variable missing from maps")

    refs = {v: list(references[v] if isinstance(references, dict) else references or REFERENCES[v]) for v in variables}
    ncols = max(len(refs[v]) for v in variables)
    rows = [(v, m) for v in variables for m in models]
    nrows = len(rows)

    # Geographic boundaries
    geometry = None
    if boundaries is not None:
        geometry = gpd.read_file(boundaries) if isinstance(boundaries, (str, Path)) else boundaries
        geometry = geometry.to_crs('EPSG:4326')
        geometry = geometry.loc[geometry.geometry.notna() & ~geometry.geometry.is_empty]

    # Color limits shared across models and references for each variable
    scales = {}
    for variable in variables:
        ds = maps[variable]
        if field not in ds:
            raise KeyError(f'{variable}: {field} is not in saved metric maps')

        values = ds[field].sel(model=list(models), reference=refs[variable]).values
        finite = values[np.isfinite(values)]
        if not finite.size:
            raise ValueError(f'{variable}/{field}: no finite values')

        if limits is not None and variable in limits:
            setting = limits[variable]
            lo, hi = setting if isinstance(setting, (tuple, list)) else (-setting, setting)
        elif is_change:
            limit = float(np.percentile(np.abs(finite), percentile)) or 1.0
            lo, hi = -limit, limit
        elif field in ('KGE_Tang', 'r'):
            lo, hi = float(np.percentile(finite, 100 - percentile)), 1.0
        elif field == 'PBIAS':
            limit = float(np.percentile(np.abs(finite), percentile)) or 1.0
            lo, hi = -limit, limit
        else:
            lo, hi = float(np.percentile(finite, 100 - percentile)), float(np.percentile(finite, percentile))

        if lo >= hi:
            hi = lo + 1.0
        scales[variable] = (lo, hi)

    # Common color scale for dimensionless changes across ET and GPP
    if is_change and field in ('Delta_KGE', 'Delta_r') and limits is None and len(variables) > 1:
        limit = max(max(abs(lo), abs(hi)) for lo, hi in scales.values())
        scales = {v: (-limit, limit) for v in variables}

    # GridSpec: map columns plus an independent colorbar column
    if figsize is None:
        figsize = (3.0 * ncols + 1.2, 2.15 * nrows + 0.7)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(nrows=nrows, ncols=ncols + 1,
                          width_ratios=[1] * ncols + [0.045], left=0.085, right=0.94, bottom=0.08, top=0.95, wspace=0.12, hspace=0.22)

    axes = np.empty((nrows, ncols), dtype=object)
    colorbar_axes = []

    for i in range(nrows):
        for j in range(ncols):
            axes[i, j] = fig.add_subplot(gs[i, j])
        colorbar_axes.append(fig.add_subplot(gs[i, -1]))

    # Spatial maps
    for i, (variable, model) in enumerate(rows):
        lo, hi = scales[variable]
        diverging = is_change or field in ('PBIAS', 'MBE')
        chosen_cmap = cmap or ('RdBu' if is_change else 'RdBu_r' if diverging else 'viridis')
        norm = TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi) if lo < 0 < hi and diverging else Normalize(vmin=lo, vmax=hi)
        mesh = None

        for j in range(ncols):
            ax = axes[i, j]
            if j >= len(refs[variable]):
                ax.set_visible(False)
                continue

            ref = refs[variable][j]
            da = maps[variable][field].sel(model=model, reference=ref).transpose('lat', 'lon')

            mesh = ax.pcolormesh(da.lon, da.lat, da.values, shading='auto', cmap=chosen_cmap, norm=norm, rasterized=True)

            if geometry is not None:
                geometry.boundary.plot(ax=ax, color='0.30', linewidth=0.45, zorder=3)

            ax.set_xlim(float(da.lon.min()), float(da.lon.max()))
            ax.set_ylim(float(da.lat.min()), float(da.lat.max()))

            # Approximate geographic aspect ratio for longitude-latitude coordinates
            mean_lat = float(da.lat.mean())
            ax.set_aspect(1 / np.cos(np.deg2rad(mean_lat)))

            ref_label = {'FLUXCOM': 'FLUXCOM-X', 'AVHRR': 'AVHRR-GLASS'}.get(ref, ref)
            ax.set_title(ref_label, fontsize=10, pad=6)

            if j == 0:
                ax.set_ylabel(f'{variable.upper()} | {LABELS[model]}\nLatitude', fontsize=9, labelpad=5)
            else:
                ax.tick_params(labelleft=False)

            if i == nrows - 1:
                ax.set_xlabel('Longitude', fontsize=9)
            else:
                ax.tick_params(labelbottom=False)

            ax.tick_params(labelsize=8, length=2, direction='out')
            # ax.spines[['top', 'right']].set_visible(False)

        # Colorbar in its own GridSpec column
        if mesh is not None:
            cbar = fig.colorbar(mesh, cax=colorbar_axes[i], orientation='vertical')
            unit = maps[variable][field].attrs.get('units', '')
            label = CHANGE_FIELDS[field][0] if is_change else field
            if unit and unit != '1':
                label = f'{label} ({unit})'
            cbar.set_label(label, fontsize=9, labelpad=7)
            cbar.ax.tick_params(labelsize=8, length=2)

    # GridSpec manages spacing; do not call tight_layout() or subplots_adjust()
    if save:
        _save_figure(fig, out_dir, filename or f'spatial_{field}_{"_".join(models)}', formats)
    if show:
        plt.show()

    return fig

