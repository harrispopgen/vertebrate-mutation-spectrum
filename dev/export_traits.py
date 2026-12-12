"""AUTHOR-SIDE ONLY. Links the raw trait databases and COSMIC from the working sandbox
into data/raw_traits/ and data/reference/, then runs prep/compile_traits.py.
Replace the symlinks with copies (where licenses allow) for deposition."""
import os
import shutil
import subprocess
import sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.path.expanduser("~/hprc_analysis/external")
LS = EXT + "/longevity_sources"
RAW = os.path.join(HERE, "data", "raw_traits")
os.makedirs(RAW + "/fishbase", exist_ok=True)
links = {"anage_data.txt": LS + "/anage_data.txt", "amniote.csv": EXT + "/amniote_db/amniote.csv",
         "synonyms_anage.csv": LS + "/anage_hits.csv", "synonyms_fishbase.csv": LS + "/fishbase_hits2.csv",
         "combine_trait_data_reported.csv": EXT + "/generation_length/combine2021/trait_data_reported.csv",
         "bird2020_tableS1.xlsx": EXT + "/generation_length/bird2020/cobi13486-sup-0001-tables1.xlsx",
         "longevity_curated.csv": os.path.expanduser("~/hprc_theta4e4_cleared/results_recall/longevity_compiled.csv"),
         "fishbase/species.parquet": LS + "/fishbase_parquet/species.parquet"}
for t in ("maturity", "fecundity", "estimate"):
    links["fishbase/%s.parquet" % t] = LS + "/fishbase_parquet_extra/%s.parquet" % t
for dst, src in links.items():
    dst = os.path.join(RAW, dst)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)
shutil.copy(os.path.expanduser("~/dog10k_spectra/data/cosmic/COSMIC_v3.4_SBS_GRCh38.txt"),
            os.path.join(HERE, "data", "reference", "COSMIC_v3.4_SBS_GRCh38.txt"))
subprocess.check_call([sys.executable, os.path.join(HERE, "prep", "compile_traits.py")])

# regional GC / CpG-island scan of the assemblies (streamed from NCBI in the sandbox;
# the scan script is not part of the release yet)
import glob
import pandas as pd
parts = [pd.read_csv(f) for f in glob.glob(os.path.expanduser("~/hprc_theta4e4/results/genome_regional_gc.csv*"))]
pd.concat(parts).drop_duplicates("species").to_csv(os.path.join(HERE, "data", "reference", "genome_regional_gc.csv"), index=False)
