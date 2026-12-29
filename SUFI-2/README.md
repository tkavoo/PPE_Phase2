# SUFI-inspired multi-site calibration — reproducible workflow

Open **ppe_phase2_sufi2_clean.ipynb** in Jupyter from this directory. Keep the four Python modules in the same directory. No raw study data or precomputed results are bundled.

## Inputs and execution

The configuration cell uses the original HPC directory:
`/glade/work/tkavoo/PPE-Phase2/scripts/ppe_tools/analysis/SUFI-2`.

- `PPE-Results/pft{1,7}_param_matrix.csv`: PPE physical values (member column).
- `PPE-Results/pft{1,7}_objective.csv`: simulation ID and score, score_ET, score_NEE.
- `PPE-Results/pft{1,7}_param_bounds.csv`: parameter name (param), min, max, default.
- `{site}_Observed_f.csv`, `{site}_ET.csv`, `{site}_NEE.csv`: daily observations and predictions for behavioral-ensemble uncertainty and seasonal figures.
- `{site}_Observed.csv`: observations on which the supplied BMCC code operates; the file is intentionally distinct from the filtered observations above. BMCC reads the same model CSVs using a time column and exact successful-member names.
- `updated_cats.csv`: original parameter categories and colors.

Change DATA_DIR (and OUTPUT_ROOT/CATEGORY_FILE/UNCERTAINTY_DIR if needed) for another machine. Run the notebook top to bottom from a fresh kernel. The scripts do not regenerate the PPE or objective scores: those are required inputs. Existing result and figure names from the original workflow are retained and will be overwritten when rerun. Back up previous output directories if comparisons are needed.

Dependencies: Python, Jupyter/IPython, numpy, pandas, scipy, scikit-learn, matplotlib. Optional parquet audit exports require a parquet engine (e.g., pyarrow). Use the actual HPC environment for the final run; the notebook's original kernel metadata is retained.

## File responsibilities

- Notebook: grouped coordinate reconstruction, Equations 6–15 and 19–22, both-PFT execution, and calls to reporting, uncertainty, and plotting.
- sufi_reporting.py: optional finite-difference diagnostics and parameter identifiability/selected-parameter tables.
- sufi_uncertainty.py: Equations 16–18 and orchestration of the final generalized-Bayes analysis.
- bmcc_script.py: exact byte-for-byte copy of the supplied final implementation.
- sufi_plots.py: manuscript/supplementary figures from the computed outputs.

## Decisions

- One common buffer (original cell 37); retain all six finite-difference thresholds and three regression objectives. No change to the objective function, sampling design, uncertainty equations or Monte Carlo settings.
- Updated bounds and best values are physically clipped **before export**, using the exact sign rules from original cell 47: psi50, minpsi_hr, maxpsi_hr must be nonpositive; xl and xdrdt may cross zero; all others must be nonnegative. Prior bounds and default values are unchanged. Identifiability and figures consume the same clipped ranges. This is the intentional change relative to the old unclipped export.
- Behavioral uncertainty uses the original top 10% selection (default excluded), percentile bounds, daily/JJA masks and P/R-factor equations. BMCC uses all completed non-default members without performance-based screening, and retains the existing complete-member and temporal-support checks.
- The final BMCC analysis retains five-block predictive learning-rate calibration, one-SE selection, both resolutions, residual-model comparisons, sensitivity to fixed alpha and legacy ESS floors, and all original reporting outputs. The full-data coverage is different from withheld-block coverage. The older alternative primary workflows are removed.
- Figures from original cells 32, 33, 47, 59, 65, 76, and 78 are retained. The regional analysis and alternative figure versions are removed. Sobol plotting and Ridge/ExtraTrees exploratory cross-validation are not part of the main workflow; the original notebook preserves those analyses.
- The optional diagnostic switch is off by default. It writes compact finite-difference tables when enabled, with curvature rank and condition number. Parameter identifiability, the selected parameter table, and behavioral P/R factors are saved rather than relying on notebook printouts. The broken wide table using undefined variables is replaced by the complete identifiability CSV and existing selected-parameter summary.
- The BMCC progress messages are kept in a line-buffered run.log instead of notebook output.

## Validation

The complete study datasets were not available in the editing environment. Tests used synthetic inputs only (not included in the distribution):
- Both PFTs, 70 physical columns and 56 grouped sampling directions: original equations, sensitivity rankings, robustness tables, regression coefficients and clipped updated parameter values matched within floating-point tolerance.
- All six PFT × objective standardized regression CSVs matched the independent original batch implementation.
- Behavioral selection and full/JJA P/R factors ran successfully; identifiability and all retained figure functions ran successfully.
- A reduced, monthly synthetic BMCC run (one site and variable, four non-default members, two alphas, Gaussian error model, 500 draws) ran through blocked calibration, full-data inference and sensitivity analysis. The four reporting CSVs matched original cells 69–74 exactly. This is a test of the orchestration, not a recalculation of the paper's uncertainty results.
- Supplied bmcc_script.py is byte-identical. All notebook cells and Python modules compile. Notebook outputs and execution counts are cleared.

The actual HPC study data must be used for the final end-to-end verification.
