# Simulation workflows

The source archive preserves the original scene, linker, fit and seed choices. It retains the conventions used for each result: equal-noise simulations render once after adding light, the padded re-runs add camera noise to the same recorded frame, and the membrane and nuclear scripts use their recorded seam conventions. The installable package has a separate public API and distinguishes unsuccessful fits from estimates suitable for reporting.

Use `python simulations/reproduce.py OUTPUT_DIR stage` to stage a working tree outside the repository. That command does not read movies or run simulations. Runs use the explicit output directory, a single worker, and GNU g++ for the C++ simulator. The `clustered-summary` command recomputes the corrected analysis of the 40 archived conditions without rendering movies:

```sh
python simulations/reproduce.py ../overlay-reproduction clustered-summary
```

An archive filename in the following table is relative to the staged tree. Simulation generation and live-cell analysis are long-running; the codes in the table are entry points, not part of the installation tests.

| Result | Workflow names or source |
|---|---|
| 150 random conditions | `membrane-fields`, `nuclear-fields`, `random-condition-fits`; gate and radius analysis in `external/claude_checks_20261225/axis/`. The generators take a worker count and optional condition index range. |
| 40 new clustered conditions | `clustered A seconds` or `clustered B seconds`; `clustered-summary` (`sum2.py`) consumes stored estimates and fit diagnostics. |
| Equal and padded noise | `padded-membrane seconds`, `padded-nuclear seconds`, `padded-table-2 seconds`; the final simulations are in `external/claude_checks_20261226_review8/truenoise/` and require GNU g++ with libstdc++. |
| Published comparisons | `compare-software`; install optional dependencies as described in [DATA.md](../DATA.md). Raw historical external-fit intermediates and the Python TARDIS baseline are not included. |
| Imaging time | `imaging-time`, `imaging-time-four-shifts`, `padded-imaging-time`; use their source docstrings for arguments. |
| Higher density, other motions and other linkers | `density-range`, `other-motion`, `other-linker`; the original condition-generation and fit scripts, with archived scaled errors in the figure data. |
| Simulated rods and bacteria | `simulated-bacteria`; original generator plus first-program truth reader and second-program entry points from `two_programs_truth`. The padded noise runs require SciPy, and HDF5 workflows need `h5py` (separate optional analysis environment). |

The six plot scripts redraw the submitted panels from the bundled derived snapshots. The historical full sweeps, vendor methods, and live-cell examinations are not run by the smoke tests. Where the archive depends on unstaged intermediate files or auxiliary inputs, use the recorded summaries and provenance instead of treating an incomplete rerun as a new result.

## Final padded-noise results

These commands use the bundled aggregate fits and do not generate images:

```sh
python simulations/reproduce.py ../overlay-reproduction padded-summary gnu/padA.csv rule
python simulations/reproduce.py ../overlay-reproduction padded-summary gnu/padA.csv two
python simulations/reproduce.py ../overlay-reproduction padded-summary gnu/padB.csv rule
python simulations/reproduce.py ../overlay-reproduction padded-nuclear-comparison
python simulations/reproduce.py ../overlay-reproduction padded-imaging-time-summary
python simulations/reproduce.py ../overlay-reproduction padded-table-2-summary
```

`rule` means two linking distances or 0.8 µm, whichever is smaller; `two` always uses two linking distances. A warned fit counts as a failure. `padded-imaging-time-summary` writes the recomputed Fig. 3b data to the staged scratch directory. To summarize a new 64-seed imaging run, pass the absolute path of its `draws2/` output to that command. To generate the full imaging run, pass a wall-time budget in seconds, `64`, and `.125,.25,.5,1,1.5,2,3` to `padded-imaging-time`. For Table 2, the supplied per-seed solo-molecule references are in `results/table_2_reference.csv`; RMSE is computed after transforming the fits back from log or logit units.
