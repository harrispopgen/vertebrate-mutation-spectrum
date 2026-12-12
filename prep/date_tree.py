"""Dates the Open Tree topology: TimeTree ages where available, BLADJ in between.

Input:  data/tree/topology.nwk            Open Tree synthetic tree for every genome's
                                          species, unary (named-taxon) nodes retained
        data/tree/timetree_node_ages.tsv  one row per dated node, identified by two tips
                                          whose MRCA it is (prep/timetree_node_ages.py). An
                                          optional column `up` places the node that many
                                          edges above the MRCA, on its stem; the two tips
                                          are then the same when the node is above a tip
        results/panel.csv                 the species to keep
Output: data/tree/dated.nwk               ultrametric chronogram of the panel (Myr)

Calibrations are attached on the full topology, the tree is pruned to the panel, and
undated nodes are then interpolated. Interpolation follows BLADJ (Webb et al. 2008): an
undated node sits on the path from its parent to a dated descendant (or a tip, age 0),
k + 1 edges long, and takes the first of k + 1 equal steps. Where the paths below a node
disagree, the node takes the OLDEST of the ages they imply. That choice is what keeps the
tree a chronogram: every path then has room for its own dated descendant. Taking the
path with the most edges instead, as an earlier version did, can place a node below a
calibration on a shorter path and produces negative branch lengths.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from Bio import Phylo
import config as cfg
from mutspec import phylo


def prune(tree, keep):
    """Drop tips outside `keep` and the chains left dangling above them. Unary nodes
    stay: BLADJ spaces nodes by edge count."""
    while True:
        cut = 0
        for p in tree.get_nonterminals():
            k = [c for c in p.clades if c.clades or c.name in keep]
            cut += len(p.clades) - len(k)
            p.clades = k
        if not cut:
            return tree


def bladj(tree, cal):
    """{clade: age}. `cal` maps internal clades to fixed ages, which must decrease from
    root to tip along every path; tips are age 0."""
    below = {}                # per clade: [(age of a dated descendant, edges down to it)], one per path kind
    for cl in tree.find_clades(order="postorder"):
        if not cl.clades:
            below[cl] = [(0.0, 0)]
        elif cl in cal:
            below[cl] = [(cal[cl], 0)]
        else:                 # keep, for each distinct edge count, the oldest target
            best = {}
            for c in cl.clades:
                for d, k in below[c]:
                    best[k + 1] = max(best.get(k + 1, 0.0), d)
            below[cl] = list(zip(best.values(), best.keys()))
    if tree.root not in cal:
        raise SystemExit("the root has no calibration")
    age = {tree.root: cal[tree.root]}
    for p in tree.find_clades(order="level"):
        for c in p.clades:
            if not c.clades:
                age[c] = 0.0
            elif c in cal:
                age[c] = cal[c]
            else:
                age[c] = max(age[p] - (age[p] - d) / (k + 1.0) for d, k in below[c])
    return age


def main():
    tree = phylo.load_tree("topology")
    tip = {t.name: t for t in tree.get_terminals()}
    T = pd.read_csv(cfg.data("tree", "timetree_node_ages.tsv"), sep="\t").dropna(subset=["age"])
    parent = {c: p for p in tree.find_clades() for c in p.clades}
    cal = {}
    for a, b, g, up in zip(T.tip_a, T.tip_b, T.age, T.up if "up" in T else [0] * len(T)):
        node = tree.common_ancestor(tip[a], tip[b])
        for _ in range(int(up)):                 # a stem node: `up` edges above the MRCA
            node = parent[node]
        cal[node] = float(g)
    prune(tree, set(pd.read_csv(cfg.out("panel.csv")).species))
    while len(tree.root.clades) == 1 and tree.root not in cal:      # stem above the first calibration
        tree.root = tree.root.clades[0]
    age = bladj(tree, cal)
    worst = 0.0
    for p in tree.find_clades():
        for c in p.clades:
            c.branch_length = age[p] - age[c]
            worst = min(worst, c.branch_length)
    assert worst >= 0, "non-monotone ages (%.3g): the calibrations conflict" % worst
    tree.root.branch_length = 0.0
    n_cal = sum(1 for c in tree.get_nonterminals() if c in cal)
    for c in tree.find_clades():
        c.name = c.name.replace(" ", "_") if not c.clades else None
        c.confidence = None
    Phylo.write(tree, cfg.data("tree", "dated.nwk"), "newick", format_branch_length="%.6f")
    print("%d tips, root %.1f Myr, %d of %d branching nodes dated by TimeTree"
          % (len(tree.get_terminals()), age[tree.root], sum(1 for c in cal if len(c.clades) > 1),
             sum(1 for c in tree.get_nonterminals() if len(c.clades) > 1)))


if __name__ == "__main__":
    main()
