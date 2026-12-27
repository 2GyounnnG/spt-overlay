# spt-overlay

Self-calibration of crowding bias in single-molecule tracking by temporal image overlay. Add a time-shifted copy of the recorded images, match their noise, detect and link again, then measure how the estimates respond to the additional visible neighbours. Where justified, fit the extrapolated tracks to estimate what the same pipeline would read for molecules imaged alone.

AI systems wrote the code under Ruiqi Wang's direction. The two live-cell programs were written separately within the same project. **All four live-cell tests were undecided under their rules.**

## Install and run

Use Python 3.10–3.12. The plotting scripts need no raw movies or third-party tracking packages.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation --no-deps .
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/quickstart.py
```

The example renders a small simulated movie, detects and links spots in the recorded, padded and overlaid images, and fits equation (3). It prints the physical simulation inputs, the uncorrected fit and the corrected fit. The physical inputs are not the same target as an isolated-molecule estimate. The small example uses independent Gaussian padding; the archived live-cell paths use their own noise models. With the optional GNU kernel enabled, the default seed took **1.00 s** on an Apple Silicon Mac in a clean Python 3.12 environment (one numerical thread; time excludes installation and compilation).

For fixed-seed tests and the native kernel, use **GNU g++ with libstdc++**. On macOS select the versioned Homebrew compiler using `CXX` (for example, `g++-16`); the default Apple `g++` is Clang, whose C++ library uses a different Poisson draw sequence. The supplied probe is checked against the archived GNU draws.

```sh
export CXX=g++                  # GNU on Linux; use e.g. g++-16 on macOS
python -m overlay.build .build/forward_backward.so
export SPT_OVERLAY_KERNEL="$PWD/.build/forward_backward.so"
python -m unittest discover -s tests -v
python examples/quickstart.py
for figure in 1 2 3 4 5 6; do python "figures/fig${figure}.py"; done
```

`overlay/` contains the installable image, neighbour, weighting, fitting and jackknife routines plus the C++ likelihood kernel. `simulations/` and `live_cells/` provide the archived workflows; see their READMEs for input requirements and reproduction limits. The figure scripts read bundled derived data; table values and provenance are in [results/](results/README.md). Dataset access, attribution and third-party tools are listed in [DATA.md](DATA.md).

## When to stop at sensitivity

The paper currently recommends equation (3) only for membrane-protein-like movies: in sparse nuclear-factor-like simulations it removed at least three quarters of the bias in only 51% of estimates with resolved bias.

Prediction within the observed range is less demanding than extrapolation to zero. The paper's retrospective guidance is to consider zero only where the copy adds above about 70% of the spots at matched noise, treat 50–70% as uncertain and report sensitivity alone at lower gains. This is not a validated universal cutoff. Report spot gain, observed counts and the within-frame versus shifted-frame neighbour ratio. Look at multiple shifts. A small or unresolved effect, non-stationary imaging, clustering beyond the counting radius, interactions between molecules that move together, or a bad signed fit all limit what zero can mean. Check convergence, local curvature and bounds. The correction targets the single-molecule estimate of the chosen pipeline, including its remaining model and localisation bias.

Code: MIT, copyright Ruiqi Wang. The rendered example from a public movie in Figure 1b is attributed and separately licensed in [DATA.md](DATA.md).

## Citation

- **Paper:** Ruiqi Wang, *Self-calibration of crowding bias in single-molecule tracking by temporal image overlay* (2026), [10.5281/zenodo.25681711](https://doi.org/10.5281/zenodo.25681711).
- **Software and derived data:** Ruiqi Wang, *spt-overlay* v0.1.0 (2026), [10.5281/zenodo.25681750](https://doi.org/10.5281/zenodo.25681750).
