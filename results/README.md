# Results

`main_table_1.json`, `main_table_2.json` and `supplementary_table_1.json` through `supplementary_table_11.json` preserve the final preprint's table values, indexed by manuscript line. A fraction or range printed in one manuscript cell is kept as a string. The distinct parts of supplementary table 10 are in the same file. The 40 clustered conditions use the corrected `sum2` outcome: invalid joint fits fail for all four readouts at the affected radius.

The arrays behind each figure are in [`../figures/data/`](../figures/data/): Figure 1 uses the A084 step and signed-fit data and a rendered CC BY 4.0 illustration; Figure 2 uses the 150-condition and noise-padding fits; Figure 3 uses comparison, timing, density and motion summaries; Figure 4 uses pooled and per-pair membrane results; Figures 5 and 6 use the bacterial stretch and pair summaries. `figure_5.json` holds the first program's direct prediction intervals; `bacterial_stretches.json` supplies the second program's saved jackknife covariance for them.

The padded-noise results come from the final GNU/libstdc++ runs. See the [simulation commands](../simulations/README.md) for summaries of the 100 membrane-like conditions, 50 nuclear-factor-like conditions, the 64-seed imaging-time comparison, and the padded rows in Table 2. The manuscript reports same-field prediction within 6% of each rise.

`python results/tables.py supplementary 4` exports the displayed table. `python results/tables2.py` recomputes the padded-noise rows and the unselected equal-noise statistics. For the spot-loss terciles, a tie goes to the bin with the higher retained fraction; each estimate is counted once.

Figure 4c preserves the original +0.06 percentage-point horizontal plotting offset for the second-program diamonds. The exam ratios retain their archived scales.
