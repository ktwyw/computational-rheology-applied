# Licence for text, figures and data

Copyright (c) 2026 Yanwei Wang

The following material in this repository is licensed under the
[Creative Commons Attribution 4.0 International licence (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/):

- the explanatory text (Markdown cells) of the notebooks in `notebooks/` and `solutions/`;
- the figures and other outputs stored in those notebooks;
- `README.md` and the pages in `docs/`.

You are free to share and adapt this material for any purpose, provided that
you give appropriate credit, provide a link to the licence, and indicate if
changes were made. A suggested form of credit is given in `CITATION.cff`.

The source code (`computational_rheology_applied/`, `tests/`, `scripts/`, and the code cells of the
notebooks) is licensed separately under the MIT licence; see `LICENSE`.

All numerical results in the notebooks are computed within the notebooks
themselves. No measurements are used. The six sets of material parameters in
`computational_rheology_applied/constants_benchmarks.py` (`BENCHMARK_FLUIDS_DB`) are assumed values
of the order of those reported for fluids of each kind; they are not fitted to data
and are labelled as assumed where they are used. The stress data to which the
model of Lecture 16 is fitted, the probe trajectories of Lecture 16 and all other
random inputs are synthetic: they are generated in the notebooks from stated laws
and random-number seeds. The design study of Lecture 17 is an illustration with
assumed limits, not a design procedure.
