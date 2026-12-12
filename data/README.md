# Input data

Everything the analysis reads lives here. Large tables are deposited at [Zenodo DOI]
rather than in the repository; unpack the archive into this directory.

## `genomes.tsv`

One row per genome assembly (647 genomes, 606 species; 565 genomes of 529 species pass
the filters and make up the panel).

| column | meaning |
|---|---|
| `biosample` | BioSample accession; the key used everywhere |
| `theta` | genome-wide heterozygosity: heterozygous SNVs / callable sites (Lou et al. 2026, Table S2) |
| `species`, `class`, `order`, `family` | taxonomy from the assembly metadata |
| `class_group` | class used for grouping and color (`unassigned` where the metadata has none) |
| `short_boundary_het` | heterozygosity at homopolymer boundaries of total length 3–5 bp |
| `contig_n50_pri`, `contig_n50_alt`, `assembly_span_pri`, `assembly_span_alt` | assembly statistics of the two haplotypes |
| `assembly_name_pri`, `submitter`, `hifi` | assembly name, submitting center, whether built from PacBio HiFi reads |
| `exclude_reason` | empty for usable genomes; otherwise why the genome is left out (incomplete variant calls, no callable-region mask, no assembly metadata). Genomes whose data-use terms do not allow this use are not listed in this repository at all, and neither their species nor their counts appear in any file here |

## `counts_full/<biosample>.tsv` and `counts_sub/<biosample>.tsv`

Heterozygous SNV counts and target counts for one genome. `counts_full` has every
SNV; `counts_sub` has 223,220 SNVs drawn at random (`prep/subsample_counts.py`).
Tab-separated:

| column | meaning |
|---|---|
| `mutation_type`, `triplet` | one of 96 strand-folded channels: the triplet is C- or A-centered on the reference haplotype |
| `category` | `baseline` or `homopolymer` |
| `n`, `m` | homopolymer rows only: lengths of the extending and receding runs |
| `context` | the motif written out |
| `targets` | baseline: occurrences of the triplet in the callable part of the reference haplotype. homopolymer: number of Xⁿ Yᵐ boundaries there. Callable regions are estimated from the alignment blocks recorded in each genome's variant calls; four genomes scanned separately (thorny skate, Nile crocodile, leatherback turtle, naked mole-rat) use exact callable regions |
| `observed` | SNVs |

The 12 channels of the form X[Y>X]Y (an SNV that extends one homopolymer run into
the next) are held entirely in `homopolymer` rows, one per (n, m) cell, with run
lengths capped at 20. All other channels are `baseline` rows. Each SNV is counted
once.

## `tree/`

- `species_ott.tsv`: Open Tree taxonomy id of every species, and whether it came from an
  exact name match or was assigned by hand (with the reason).
- `topology.nwk`: Open Tree of Life synthetic tree (opentree16.1) induced on those ids
  (`prep/open_tree_topology.py`); tips are species names. Branch lengths are placeholders;
  Grafen lengths, used only for the robustness rerun, are computed in `mutspec/phylo.py`.
- `timetree_node_ages.tsv`: TimeTree 5 age of each branching node, identified by two tips
  whose MRCA it is (`prep/timetree_node_ages.py`). `age` is empty where TimeTree has no
  estimate or the estimate is not younger than the nearest dated ancestor.
- `dated.nwk`: chronogram of the panel in Myr (`prep/date_tree.py`): TimeTree ages where
  available, the remaining nodes interpolated. Used for every phylogenetic regression,
  pair divergence times and independent contrasts.

## `genome_sources.tsv`

One row per panel genome: INSDC accessions of the two haplotype assemblies, assembly name,
submitter, release date, BioProject, the sequencing programs read from the NCBI BioProject
lineage with the program papers cited in the main text, and the genome's own paper where
one was verified by hand (`dev/export_genome_sources.py`). Source of Supplementary Table S1.

## `phylopic/`

One silhouette per order drawn in the figures, from PhyloPic, with image identifier,
author and license in `ATTRIBUTION.tsv`.

## `reference/`

- `hg38_triplet32.csv`: counts of the 32 strand-folded triplets on hg38 autosomes,
  the composition all spectra are rescaled to.
- `genome_regional_gc.csv`: regional GC heterogeneity and CpG-island share for the
  genomes scanned (`prep/window_counts.py`).

## `traits/life_history.tsv`

One row per species: adult body mass, female age at maturity, longevity, fecundity and
related traits, each with its source (`prep/compile_traits.py`).

## `external/`

Per-trio de novo mutation counts by class with parental ages: `decode_trio_class_counts.tsv`
(Halldorsson et al. 2019) and `dog_trio_class_counts.tsv` (Zhang et al. 2025).

## `somatic/`

- `cagan_soma/<species>.tsv`, `cagan_germline_extra/`, `cagan_partners.tsv`: colon crypt
  SNV counts on callable targets (Cagan et al. 2022), the germline spectrum each is
  compared with, and two germline spectra from outside the panel (`prep/cagan_counts.py`).
- `human_tissues.tsv`: per tissue, SNVs, long boundary SNVs, CpG transitions and stem-cell
  divisions per year (`prep/human_tissue_counts.py`).
- `crc_tumors.tsv`: per tumor, SNV and indel calls, long boundary SNVs and clinical MSI
  status (`prep/crc_counts.py`).

## `hprc/`

Human tables from the HPRC pangenome (`prep/hprc_boundary_table.py`, `prep/hprc_rt_bin_counts.py`):
`boundary_cells_uncapped.tsv` and `boundary_cells.tsv` (boundaries, variants and summed
heterozygosity per (n, m) cell), `boundary_sfs.tsv` and `background_sfs.tsv` (allele-count
spectra from the VCF), `boundary_maf_sfs.tsv` (allele-count spectra of boundary SNVs and
1 bp indels from alignment columns), `rt_hg38.csv` (GM12878 replication timing in 50 kb bins on hg38).

## `windows/`

SNV and target counts by decile of 100 kb window GC for the genomes with regional data
(`prep/window_counts.py`).

## Files to obtain separately

Two inputs are not in the repository or the archive.

- `reference/COSMIC_v3.4_SBS_GRCh38.txt`, needed by `analysis/08_cosmic_signatures.py`.
  COSMIC's license does not allow redistribution. Download "SBS signatures, GRCh38,
  v3.4" from https://cancer.sanger.ac.uk/signatures/downloads/ and save it under this name.
- `hprc/rt_bin_counts.npz`, needed by `analysis/18_linked_selection.py` (Supplementary
  Fig. 1A). It is a derived table, human SNV and triplet-target counts per 50 kb bin by
  replication-timing third, rebuilt from two public sources:
  1. the six ENCODE GM12878 Repli-seq tracks
     (https://hgdownload.soe.ucsc.edu/goldenPath/hg19/encodeDCC/wgEncodeUwRepliSeq/) and
     UCSC's `hg19ToHg38.over.chain.gz` -> `prep/replication_timing_track.py`
     (its output, `hprc/rt_hg38.csv`, is shipped);
  2. the HPRC v1.1 Minigraph-Cactus GRCh38 VCF (`hprc-v1.1-mc-grch38.raw.vcf.gz`, from
     the HPRC pangenome release) and hg38 -> `prep/hprc_rt_bin_counts.py`.
  The header of each script gives the exact file names and commands.
