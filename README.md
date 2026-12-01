# Evolutionary Collective Modes

This is a repository for our manuscript "From genes to collective modes: biological constraints shape metabolic evolution."

# Simulations

Files relevant for analyzing and performing a simulation are in the `simulations` folder.

## Running a simulation.

Run `toynet_run_simulation.ipynb` in the `evcm_env.yaml` environment in the same directory as `evcm`. This notebook runs a short simulation of the original toy network in the manuscript and the augmented version where there are five genes for reaction 2.

## Analyzing a simulation.

`toynet_simulation_analysis.ipynb` generates most of Figure 2, which analyzes the results of simulation of the toy metabolic network. Again, run this notebook in the `evcm_env.yaml` environment in the same directory as `evcm`.

# Flux coupling analysis

Flux coupling analysis was performed using the PSAMM library [^1] and Claude Code. `fluxcouplinganalysis` contains chat transcripts, generated code, and outputs of flux coupling analysis.

[^1]: Steffensen JL, Dufault-Thompson K, Zhang Y. PSAMM: A Portable System for the Analysis of Metabolic Models. PLOS Computational Biology. 2016 Feb 1;12(2):e1004732. doi:10.1371/journal.pcbi.1004732

