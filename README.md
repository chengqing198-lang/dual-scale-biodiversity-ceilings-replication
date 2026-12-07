# Satellite spatial grain raises biodiversity variance ceilings while local accuracy saturates

![Figure 1 — Global multi-scale sampling and structural state space](figures/Fig1_Global_Mollweide_StateSpace.png)

Replication scripts, audited benchmark tables, multi-resolution spatial variance-ceiling decompositions, zero-shot cross-database validation summaries, `159.20 mm` pure-vector Times New Roman figures, and methodological hardening audits (**Tables S8–S11**) for:

> **Wang, C.** (2026). *Satellite spatial grain raises biodiversity variance ceilings while local accuracy saturates*. Zenodo Preprint v1.3.0. Concept DOI: https://doi.org/10.5281/zenodo.24886869 (Software Concept DOI: https://doi.org/10.5281/zenodo.24887295; prior online release v1.1.0 Preprint DOI: https://doi.org/10.5281/zenodo.24898894, Software DOI: https://doi.org/10.5281/zenodo.24898561)

## What's New in v1.3.0 (Spatial-Support Reframing, Publication Typography & Methodological Hardening)
- **Unified Spatial-Support Narrative & Preprint Compilation**: Reframed the manuscript around multi-resolution spatial-support ceilings (`1 km → 100 m → 10 m → exact plot coordinates`, raising ANOVA within-study ceilings from `64.5–67.3%` to `84.7–89.1%` while realized out-of-study within-study $R^2$ saturates at `1.8–3.3%`), integrating the complete Main Text, five pure-vector figures, and Supplementary Information (`Note 1` + `Tables S1–S11`) into a single lossless ISO A4 preprint PDF.
- **Publication-Grade Pure-Vector Times New Roman Figures (`figures/`, `scripts_figures/line10_fig_style_lock.py`)**: Upgraded all five figures (`Fig. 1`–`Fig. 4` and `Extended Data Fig. 1`) under a shared `159.20 mm` print-scale typography lock (`Times New Roman`, minimum print font `7.0 pt`, `0` embedded bitmaps, `0.0 pt` panel-tag alignment deviation, exact `0.0` data divergence against audited tables).
- **Retrospective Timing & Lag Sensitivity (`tables_v12_hardening/Table_S8_Timing_And_Cohort_Lag_Sensitivity.csv`, `site_timing_epochs_predicts_and_biotime2.csv.gz`)**: Verified the `1984–2018` PREDICTS midpoint span and per-site feature epochs for all `37,540` sites (`31,097` PREDICTS + `6,443` BioTIME 2.0 / `45,750` site-years `1910–2023`), quantifying the `13-year` median lag to the fixed 2020–2021 satellite baseline alongside `≥ 2017` and `± 2-year` window sensitivities.
- **Between- vs Within-Study & Biome-Shortcut Audit (`Table_S9_Between_Within_And_Biome_Shortcut_Audit.csv`)**: Quantified standalone neural `M4`'s pooled-versus-local calibration gap (`+0.2053` pooled vs `−0.0001` within-study log-richness $R^2$) and confirmed via biome-centered 64-D focal probes (`r = +0.0300` raw vs `+0.0252` biome-centered) that multi-scale micro-habitat structure and regularized calibration rather than biome shortcuts carry the gain.
- **Zero-Shared-Coordinate, 162-Component Zero-Overlap Spatial CV & Strict Double-Nested Refits (`Table_S10a`, `Table_S10b`)**: Verified that 10-m `M5` log-richness gains persist after removing all `8,465` cross-fold repeated-coordinate rows (`16,396` sites, `+0.0336`), under `162` zero-overlap `(Study, site 5° cell)` connected components (`+0.0275`, 95% CI `[+0.0062, +0.0501]`, `P = 3.96e-8`), and under strict double-nested five-teacher CPU refits (`+0.0253`, exact `0.0` outer test-label perturbation drift across `4,958` fold-1 sites), while documenting regime-specific scaled-richness parity (`−0.0008` connected-component in S10a, `−0.0002` cross-study in S10b, vs `+0.0130` strict geographic-block in S10b).
- **Out-of-Fold Frozen Percolation Threshold Falsification (`Table_S11_OOF_Frozen_Percolation_Threshold_Validation.csv`)**: Demonstrated that training-selected natural-habitat hinges—including the in-sample `H* = 25%` residual minimum within `500 m`—improve held-out within-study $R^2$ in `0 of 18` evaluations (`0 of 6` at `500 m`, 500-replicate bootstrap 95% CIs spanning `[0.10, 0.80]`), falsifying global empirical habitat cutoffs.

![Extended Data Fig. 1 — FactorizedNeuralCHANS & M5 Hybrid Distillation Architecture](figures/ExtendedDataFig1_NeuralCHANS_Distillation_Architecture.png)

## Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python verify_replication_package.py
```

## Author, Funding & Licensing
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Center for Integrative Conservation, Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Center of Conservation Biology, Core Botanical Gardens, Chinese Academy of Sciences; University of Chinese Academy of Sciences.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
- **License**: Software code is MIT licensed; author-created figures, tables, and documentation are CC BY 4.0.
