"""Author-side: writes data/genome_sources.tsv, the per-genome accessions and data sources
behind Supplementary Table S1.

The source is the data-reference table built outside the repository from NCBI assembly
reports (BioProject lineage gives the sequencing program) and a Europe PMC search for
papers naming each accession. Only genome papers that were checked by hand are carried
over (paper_status "verified"); automatic candidates are left out because a paper that
names an accession is often a later study that reused the genome, not its producer.

Usage: python dev/export_genome_sources.py <data_references_565.csv>
"""
import os
import sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg                                                     # noqa: E402

T = pd.read_csv(sys.argv[1], keep_default_na=False)
ok = T.paper_status == "verified"
for c in ("genome_paper", "doi", "pmid"):
    T.loc[~ok, c] = ""
cols = ["species", "class", "order", "family", "biosample", "representative_genome", "theta", "assembly_primary",
        "assembly_alternate", "assembly_name", "submitter", "release_date", "bioproject", "programs", "program_citations",
        "genome_paper", "doi", "pmid"]
T[cols].to_csv(cfg.data("genome_sources.tsv"), sep="\t", index=False)
print("%d genomes, %d species; %d with a verified genome paper; programs: %s"
      % (len(T), T.species.nunique(), ok.sum(), T.programs.str.split("; ").explode().value_counts().to_dict()))
