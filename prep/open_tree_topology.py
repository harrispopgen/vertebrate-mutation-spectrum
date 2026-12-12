"""Topology: the Open Tree of Life synthetic tree induced on the species of data/genomes.tsv.

Input:  data/tree/species_ott.tsv   species, ott_id, how the id was assigned. Most ids
        are exact matches from Open Tree's name resolver; names it does not resolve to a
        tip (synonyms, split taxa, genus-only labels) were assigned by hand and say why.
Output: data/tree/topology.nwk      tips are species names; no branch lengths

Tips are named from the OTT id, never from the label text: the synthetic tree labels some
species with an older combination than the assembly metadata uses. A taxon the service
reports as `broken` is still on the tree, under the label of the node it was merged
into, and is named from that. Unary nodes (named higher taxa) are kept, because
prep/date_tree.py spaces undated nodes by edge count.

The synthetic tree is revised from time to time, so a rerun can differ from the
topology shipped with the paper (opentree16.1).
"""
import json
import os
import re
import sys
import urllib.request
from io import StringIO
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from Bio import Phylo
import config as cfg

API = "https://api.opentreeoflife.org/v3/tree_of_life/induced_subtree"


def induced_subtree(ott_ids):
    req = urllib.request.Request(API, data=json.dumps({"ott_ids": ott_ids}).encode(),
                                 headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read().decode())


def main():
    S = pd.read_csv(cfg.data("tree", "species_ott.tsv"), sep="\t")
    r = induced_subtree([int(i) for i in S.ott_id])
    if "newick" not in r:
        raise SystemExit("induced_subtree failed: %s" % str(r)[:500])
    name = dict(zip(S.ott_id, S.species))
    broken = {lab: name[int(str(k).replace("ott", ""))] for k, lab in (r.get("broken") or {}).items()}
    tree = Phylo.read(StringIO(r["newick"]), "newick")
    missing = set(S.species)
    for t in tree.get_terminals():
        m = re.search(r"ott(\d+)$", t.name or "")
        sp = name.get(int(m.group(1))) if m else None
        if sp is None:
            sp = next((s for lab, s in broken.items() if t.name == lab or (t.name or "").endswith("_" + lab)), None)
        if sp is None:
            raise SystemExit("tip %r matches no species" % t.name)
        t.name = sp.replace(" ", "_")
        missing.discard(sp)
    for c in tree.find_clades():
        c.branch_length = 1.0
        if c.clades:
            c.name = None
    Phylo.write(tree, cfg.data("tree", "topology.nwk"), "newick", format_branch_length="%.0f")
    print("%d tips; %d species not on the tree: %s" % (len(tree.get_terminals()), len(missing), sorted(missing)))


if __name__ == "__main__":
    main()
