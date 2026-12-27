# Live-cell analyses

[Exam rules](rules.md) gives the English rendering of the four protocols, their source SHA-256 digests, and the distinction between observations under the rules and reanalyses afterwards. All four outcomes were undecided.

- First program: `archive/external/claude_checks_20261225/cd86_exam/`, `exam3/`, `bact/` and `exam4/` contain the image, noise, linking, fit and verdict scripts used at the corresponding stages.
- Second program: `archive/work/sp10f/cd86_exam/`, `ctla4_exam/`, `exam3/`, `line_in_data/` and `exam4/hmm_v2/` contain the separate detector, linker and estimation paths. The fourth exam used a replacement program after the movies were opened but before the preceding version had computed a rate on those movies. Supplementary Note 3 describes the deviation.

The staging command in [simulations/](../simulations/README.md) makes an external output tree; the original live-cell scripts expect the selected public films, noise calibration, approved-pair lists and derived intermediates in that tree. Some require `h5py`. Staging does not retrieve, open or analyse a recording. Only the already analysed movies are described as inputs; the original rules mentioning additional candidates are historical. The current repository includes the aggregate plot and table data but no original local movie files, coordinate tables, experiment logs or internal instructions. Use [DATA.md](../DATA.md) for accessions and download links.
