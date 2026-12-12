# Vertebrate mutation spectrum: analysis code

Code for *Natural selection and life history shape the evolution of the vertebrate
mutation spectrum*. It starts from per-genome tables of heterozygous SNV counts
(triplet context, plus homopolymer-boundary SNVs by run lengths) and their target
counts, and reproduces the paper's statistics and figures.

## Layout

| | |
|---|---|
| `config.py` | paths and the constants that define the analysis (θ threshold, subsample size, long-tract cutoff) |
| `mutspec/` | shared library: input tables, class folding, composition correction, PGLS, logistic fits, plotting style |
| `analysis/` | numbered scripts; each reads `data/` and earlier outputs and writes tidy CSVs to `results/` |
| `figures/` | one script per figure; reads only `results/` |
| `tables/` | builds Supplementary Tables S1–S12 as one workbook from `results/` |
| `prep/` | one-off steps from public raw data to the small tables in `data/` |
| `data/` | inputs; layout in [`data/README.md`](data/README.md) |

## Running

```
conda env create -f environment.yml && conda activate vms
# unpack the data archive ([Zenodo DOI]) into data/
bash run_all.sh
```

Each script also runs alone, e.g. `python analysis/03_theta_regressions.py`. `VMS_DATA`
and `VMS_OUT` move the input and output directories. The paper's figures are set in
Helvetica Neue; point `VMS_FONT_DIR` at a folder holding its bold and italic faces to
reproduce them exactly (without it the figures are drawn in the default sans-serif). The
paper's maturity null distributions use `NSIM=20000` (steps 10 and 11; the default of
2,000 is quicker and gives the same conclusions). A full run takes about an hour on
8 cores, most of it in `04_slippage_fits.py` (restart-safe). Steps 08 and 18 need two files
that are not redistributed; `data/README.md` says where to get them.

The phylogeny is built by three scripts in `prep/`, in order: `open_tree_topology.py`
(Open Tree of Life topology), `timetree_node_ages.py` (TimeTree ages of its nodes) and
`date_tree.py` (chronogram of the panel; run after `analysis/01_panel.py`). Their outputs
are shipped in `data/tree/`.

## Analysis steps

| script | question | paper |
|---|---|---|
| `01_panel.py` | which genome represents each species | Methods |
| `02_spectra.py` | humanized 52-class and 60-part spectra per species | Fig 1A |
| `03_theta_regressions.py` | PGLS of every class share on log θ, all species and within orders | Fig 2D–E, 4D, S7; Table S2 |
| `04_slippage_fits.py` | logistic fit of boundary-SNV rate against tract length, per genome | Fig 4B; Table S8 |
| `05_pair_distances.py` | spectrum distance vs divergence time, by pair diversity; Mantel test | Fig 2A–C |
| `06_independent_contrasts.py` | rate of spectrum evolution vs node θ and sister |Δθ| | Results, Methods |
| `07_life_history.py` | θ slopes with life-history controls; mass and maturity effects; variance shares | Fig 3A; Tables S3, S4 |
| `07b_life_history_robustness.py` | mass axis within orders and with genome-composition covariates | Methods |
| `08_cosmic_signatures.py` | SBS36 and other COSMIC signatures vs the mass and θ responses (Pearson, permutation p) | Fig 3B; Table S5 |
| `09_axis_transfer.py` | hold-out-class replication of the θ, mass and maturity axes | Table S6 |
| `10_maturity_by_class.py` | maturity signal within mammals, birds and fish | Fig 3C; Tables S4, S7 |
| `11_parental_age.py` | maturity axis vs human and dog parental-age signatures | Fig 3D, S4 |
| `12_human_length_curve.py` | human boundary-SNV rate vs tract length; site frequency spectra by tract length | Fig 4A |
| `13_soma_germline_match.py` | colon somatic spectra vs matched germline spectra | Fig 5A; Table S10 |
| `14_tissue_division_clock.py` | long boundary SNV share vs stem-cell divisions per year | Fig 5B–C; Table S11 |
| `15_crc_msi.py` | long boundary SNV share by tumor repair class | Fig 5D, S10; Table S12 |
| `16_slippage_vs_theta.py` | amplitude, midpoint and steepness vs θ, artifact checks, curvature, body mass | Fig 4C, S6, S8, S9; Table S9 |
| `17_theta_thirds.py` | θ regressions within thirds of the θ range | Fig S2 |
| `18_linked_selection.py` | replication-timing mixture model; GC-decile standardization | Fig S1 |
| `19_boundary_sfs.py` | site frequency spectra of boundary SNVs and 1 bp indels by mutability | Fig S5 |
| `20_mass_within_orders.py` | mass effect per class within orders, cetaceans and terrestrial artiodactyls apart | Fig S3 |

`analysis/tree_robustness.py` is not numbered because it compares two finished runs: it
sets the results on the dated tree beside a second run made with `VMS_TREE=grafen` (its
header gives the commands).

Figure scripts in `figures/` read only `results/` (and small tables in `data/`) and are
named for the figure they draw. `tables/supplementary_tables.py` writes
`results/supplementary_tables.xlsx`, one sheet per table plus a contents sheet that
defines every column.

## Conventions

- **Classes are unpolarized.** The two haplotypes of an assembly give no ancestral
  state, so each of the 96 triplet channels is pooled with its mirror, leaving 52
  classes (`mutspec/classes.py`).
- **Everything is on human composition.** Counts become rates over the genome's own
  targets and are multiplied by human (hg38) target counts before shares are taken
  (`mutspec/spectrum.py`). Where long boundary SNVs are separated out, the correction
  is made per (n, m) run-length cell.
- **θ is never computed from the subsampled counts.** It comes from `data/genomes.tsv`.
- **PGLS** estimates Pagel's λ by maximum likelihood for every fit (`mutspec/phylo.py`).
- **One tree.** Every phylogenetic covariance, pair divergence time and contrast comes
  from the TimeTree-dated chronogram of the panel (`data/tree/dated.nwk`). Setting
  `VMS_TREE=grafen` reruns the regressions with Grafen branch lengths on the undated Open
  Tree topology, the robustness check reported in Methods.
- P values are Benjamini–Hochberg corrected within each set of tests that share a
  sample; the output tables carry both `p` and `q`.

## License

Code is released under the MIT License (`LICENSE`). The data tables in `data/` that we
produced (mutation and target counts, genome and panel tables, the dated tree, and the
derived summary tables) are released under CC BY 4.0 (`LICENSE-DATA`). Material compiled
from other sources keeps the terms of its source: the silhouettes in `data/phylopic/`
are public domain (per image in `ATTRIBUTION.tsv`), and the life-history values in
`data/traits/` come from the databases listed below, some of which (FishBase) allow
non-commercial reuse only.

Genomes whose data-use terms do not permit this analysis are left out of the repository
entirely: they are not in `data/genomes.tsv`, the trait table or the tree inputs. The
tree inputs therefore cover 533 species rather than every species with a genome; node
ages that TimeTree gave for splits from an omitted species are kept as stem calibrations
(column `up` of `data/tree/timetree_node_ages.tsv`), so `prep/date_tree.py` reproduces
`data/tree/dated.nwk` exactly.

## Data sources

Assemblies and variant calls: Lou et al. 2026 and the consortia credited in the paper.
Silhouettes: PhyloPic (credits in `data/phylopic/ATTRIBUTION.tsv`). Life history: AnAge, Amniote Life History Database, FishBase, ReptTraits, COMBINE, Bird
et al. 2020. Somatic data: Cagan et al. 2022, Moore et al. 2021, Abascal et al. 2021,
Kim et al. 2026. De novo mutations: Halldorsson et al. 2019, Zhang et al. 2025. Human
variation: HPRC (Liao et al. 2023). Signatures: COSMIC v3.4. Phylogeny: Open Tree of
Life, TimeTree 5.
