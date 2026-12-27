# Data and third-party software

Download public inputs from the repository listed below and keep them outside the code checkout. The listed workflows do not download whole collections. Select the documented condition or recording; no raw movies, detection coordinate tables, individual raw tracks or external analysis code are included here.

| Identifier and source | Dataset licence | Download and role |
|---|---|---|
| [S-BIAD1369](https://doi.org/10.6019/S-BIAD1369), Catapano et al. | CC BY 4.0 | Use the BioImage Archive file selector for U-2 OS CD86, CTLA4 and CTLA4-dHT7 recordings listed in the exam rules. |
| [S-BIAD4520](https://doi.org/10.6019/S-BIAD4520), Redchuk, Rehm, Sui and Mäkelä | CC0 | In the BioImage Archive file selector choose the fluorescence HDF5 files for JM190 and the analysed JM41 recordings. Use the exam rules for JM190 film and stretch selection. |
| [Zenodo 7548793](https://doi.org/10.5281/zenodo.7548793), Simon, Tinevez and van Teeffelen | CC BY 4.0 | Select `Example_movie_PBP1b_G0.tif` for the camera calibration/example, or the corresponding archive file containing that TIFF. |
| [Zenodo 2208323](https://doi.org/10.5281/zenodo.2208323), Hansen, Amitai, Cattoglio, Tjian and Darzacq | CC BY 4.0 | Download `2018_AnisotropyData.zip` and choose C59 Halo-mCTCF 133 Hz SPT data for the nuclear-factor setting. |
| [Zenodo 834781](https://doi.org/10.5281/zenodo.834781), Hansen, Woringer, Grimm, Lavis, Tjian and Darzacq | CC BY 4.0 | Choose the U-2 OS Halo-3xNLS data from the record's files for the historical point-list comparison. |
| [SciLifeLab 27637464](https://doi.org/10.17044/scilifelab.27637464.v1), Hävermark, Metelev, Lundin, Volkov and Johansson | CC BY 4.0 | Use the dataset file browser for the Trigger factor acquisition and matching SPT output. This is the historical point-list comparison, not an application of equation (3). |

Figure 1b's PNGs are adapted from Simon, Tinevez and van Teeffelen, *Dataset for publication: ExTrack characterizes transition kinetics and diffusion in noisy single-particle tracks*, Zenodo 7548793 ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The illustration subtracts a temporal background, uses matched display noise, combines two frames, crops the field and overlays detection markers and a scale bar. The figure replot uses the rendered adaptations.

The S-BIAD4520 strain table does not list JM190 or JM200, although the archive contains files for both. The archive has files matching the other 13 table entries, but none under the table's names for RpoC (CJW7519) or RpsB (CJW7528). By elimination JM190 may be either of those strains; its identity is inferred, and the files do not distinguish the two possibilities.

## Optional comparison software

Install these separately; they are not dependencies of the core package:

- [ExTrack](https://pypi.org/project/extrack/1.6.3/) and [saSPT](https://pypi.org/project/saspt/0.4.0/): `python -m pip install extrack==1.6.3 saspt==0.4.0` in a comparison environment.
- [Spot-On CLI](https://pypi.org/project/fastspt/16.1/): `python -m pip install fastspt==16.1` (GPLv3 or later). The archived calling scripts used compatibility fixes for sibling-module import paths and the old NumPy `float_` alias; the algorithm itself is unchanged. Upstream source and copies of modified upstream files are not distributed.
- [TARDIS v1.2.11](https://github.com/kjamartens/TARDIS-public/releases/tag/release_v1211): download the tagged release and follow the included MATLAB manual. The recorded baseline used a binned Python adaptation of upstream v1.2.11 (CC BY-NC-SA 4.0), with lags of 1–3 and 81–101 frames. The adaptation is not distributed here; the official release is not a bit-for-bit reproduction of that row.
- [FidlTrack](https://github.com/Avezovlab/FidlTrack/tree/c95d5279bbb22fc25db5ba896a54ef629aa04764): follow the installation instructions for that commit (MIT). To reproduce the comparison use module 3 and a 0.40 µm linking radius. No upstream notebook or vendor implementation is distributed here.
- [SPTnet](https://github.com/HuanglabPurdue/SPTnet): use the environment and Git LFS installation instructions in the upstream README (MIT). The repository doesn't include trained weights.
- [LapTrack](https://github.com/yfukai/laptrack): `python -m pip install laptrack`. The archived project linker implements the cost convention described by Fukai and Kawaguchi, [Bioinformatics 39, btac799](https://doi.org/10.1093/bioinformatics/btac799), without gap closing. The upstream BSD-3-Clause terms are included in [THIRD_PARTY.md](THIRD_PARTY.md).
