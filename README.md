# Dual-scale predictability ceilings of local terrestrial biodiversity from space

![Figure 1 — Global multi-scale sampling and structural state space](figures/Fig1_Global_Mollweide_StateSpace.png)

Replication scripts, audited benchmark tables, variance-ceiling decompositions, zero-shot cross-database validation summaries, and `159.2 mm` pure-vector figures for:

> **Wang, C.** (2026). *Dual-scale predictability ceilings of local terrestrial biodiversity from space*. Zenodo Preprint v1.0.0. https://doi.org/10.5281/zenodo.24886870 (Concept DOI: https://doi.org/10.5281/zenodo.24886869)

## Key Findings
- **Dual-scale spatial variance ceilings (`31,097` PREDICTS sites across `718` studies)**: Refining Earth observation grain from `1 km` to `10 m` (`10,000×` area refinement) lifts the theoretical within-study $R^2$ ceiling from `64.5%–67.3%` to `84.7%–89.1%`, isolating a `10.5%–14.6%` irreconcilable same-coordinate floor alongside `39.3%–42.2%` between-study `Study_max` denominator variance.
- **Outperforming published global baselines & curing macro–micro dissociation**: On the exact 2026 cross-study benchmark (`24,861` sites, `445` studies), a pure space-borne `10-m` AlphaEarth linear probe (`+0.0223`) surpasses all three published 1-km models (`SBM -0.0304`, `BRM -0.2421`, `BTM -0.2795`), while `10-m` hybrid distillation (`P2_M5`) reaches `+0.0532` (`p = 3.87e-5` vs. `SBM`), turns strict `5°×5°` geographic-block pooled $R^2$ positive (`-0.0117` to `+0.0337`, `p = 8.23e-8`), and flips `log1p` richness within-study $R^2$ from negative (`-0.0185`) to `+0.0265` (`p = 1.26e-6`).
- **Coordinate-precision falsification, `H* = 25%` percolation cliff, & zero-shot `BioTIME 2.0` transfer**: Fine-grain gains concentrate in high-precision GPS studies (`+0.0171` to `+0.0325`) and vanish under coarse rounded coordinates; all three diversity metrics converge on an identical `500-m` natural-habitat threshold `H* = 25%` (`4.92×–5.44×` steeper loss below `H*`); and `10-m` satellite distillation transfers zero-shot to `5,982` `BioTIME 2.0` sites strictly `> 10 km` from any PREDICTS site (`+0.0120` vs. `-0.0082`, `p = 0.0089`).
- **Intrinsic local predictability ceiling**: Despite `10,000×` finer pixel area, out-of-study within-study $R^2$ saturates at `1.8%–3.3%`, establishing a physical and ecological predictability bound.

## Offline Verification
Run from the repository root (`Python >= 3.11`):

```bash
python verify_replication_package.py
```

## Upstream Open Datasets
- **Nyström et al. (2026) PREDICTS benchmark archive**: SciLifeLab Data Repository (`10.17044/scilifelab.31661575`, CC BY 4.0).
- **BioTIME 2.0**: Dornelas et al. (2025), Zenodo (`10.5281/zenodo.15222193`, CC BY 4.0).
- **EarthEnv 1-km Consensus Land Cover, Google AlphaEarth Foundations v1, ESA WorldCover 10-m v200, & ETH 10-m Global Canopy Height**: Accessed via public open-license repositories.

## Author, Funding & Licensing
- **Author & Correspondence**: Chenchen Wang (`ORCID: 0009-0005-4884-3861`, `wangchengzhi22@mails.ucas.ac.cn`), Xishuangbanna Tropical Botanical Garden, Chinese Academy of Sciences; Yunnan International Joint Laboratory of Southeast Asia Biodiversity Conservation; University of Chinese Academy of Sciences.
- **Funding**: This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.
- **AI Disclosure**: During the preparation of this work, the author used generative AI and AI-assisted tools solely to assist with software coding and to improve manuscript readability and language clarity. After using these tools, the author reviewed, verified, and edited all code and text as needed and takes full responsibility for the content of the publication.
- **License**: Software code is MIT licensed; author-created figures, tables, and documentation are CC BY 4.0.
