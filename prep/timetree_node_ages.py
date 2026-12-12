"""TimeTree 5 ages for the branching nodes of the Open Tree topology.

Input:  data/tree/topology.nwk
Output: data/tree/timetree_node_ages.tsv   one row per branching node: two tips whose
        MRCA it is, the median TimeTree age over the pairs queried, and `age`, the value
        used (empty where there is no estimate or the estimate was dropped)

For each node with two or more daughters, up to NPAIR species pairs spanning its first
two daughters are looked up in TimeTree's pairwise table (Kumar et al. 2022), each
species used once; the node age is their median. Where Open Tree and TimeTree disagree
on topology a node can come back no younger than its nearest dated ancestor. Such nodes
are dropped, working from the root down so the deeper estimate wins, and left for
prep/date_tree.py to interpolate.

Queries are cached in data/raw_tree/ (species -> NCBI taxon id, taxon pair -> age), so
the script is restart-safe and repeat runs make no requests.
"""
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import config as cfg
from mutspec import phylo

NPAIR, NTRY = 3, 6
CACHE = cfg.data("raw_tree")


def get(url):
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            return urllib.request.urlopen(req, timeout=60).read().decode()
        except Exception:
            time.sleep(2 + 3 * k)
    return ""


def taxid(name, cache):
    if name not in cache:
        q = urllib.parse.quote('"%s"[Scientific Name]' % name)
        ids = re.findall(r"<Id>(\d+)</Id>", get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=taxonomy&term=" + q))
        cache[name] = int(ids[0]) if len(ids) == 1 else None
        time.sleep(0.35)
    return cache[name]


def pair_age(a, b, cache):
    key = "%d|%d" % (min(a, b), max(a, b))
    if key not in cache:
        lines = [l for l in get("https://timetree.org/api/pairwise/%d/%d" % (a, b)).strip().splitlines() if l]
        cache[key] = None
        if len(lines) >= 2 and lines[0].startswith("taxon_a_id"):
            try:
                cache[key] = float(dict(zip(lines[0].split(","), lines[1].split(",")))["precomputed_age"])
            except (KeyError, ValueError):
                pass
        time.sleep(0.4)
    return cache[key]


def load(name):
    p = os.path.join(CACHE, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def main():
    os.makedirs(CACHE, exist_ok=True)
    tree = phylo.load_tree("topology")
    tcache, pcache = load("ncbi_taxid.json"), load("timetree_pairs.json")
    nodes = [c for c in tree.get_nonterminals(order="preorder") if len(c.clades) >= 2]
    rows = {}
    for ix, cl in enumerate(nodes):
        kids = [[t.name for t in c.get_terminals()] for c in cl.clades[:2]]
        got, used = [], set()
        for a in kids[0][:NTRY]:
            for b in kids[1][:NTRY]:
                if len(got) >= NPAIR:
                    break
                if a in used or b in used:
                    continue
                ta, tb = taxid(a, tcache), taxid(b, tcache)
                g = pair_age(ta, tb, pcache) if ta and tb else None
                if g is not None:
                    used |= {a, b}
                    got.append(g)
        rows[cl] = dict(tip_a=kids[0][0], tip_b=kids[1][0], n_tips=len(cl.get_terminals()),
                        timetree_median=float(np.median(got)) if got else np.nan, n_pairs=len(got),
                        spread=max(got) - min(got) if got else np.nan, age=np.nan)
        if ix % 25 == 0 or ix == len(nodes) - 1:
            json.dump(tcache, open(os.path.join(CACHE, "ncbi_taxid.json"), "w"))
            json.dump(pcache, open(os.path.join(CACHE, "timetree_pairs.json"), "w"))
            print("%d/%d nodes" % (ix + 1, len(nodes)), flush=True)

    ceiling, dropped = {tree.root: np.inf}, 0          # a node must be younger than its nearest dated ancestor
    for cl in tree.find_clades(order="preorder"):
        cap = ceiling[cl]
        if cl in rows and np.isfinite(rows[cl]["timetree_median"]):
            if rows[cl]["timetree_median"] < cap:
                cap = rows[cl]["age"] = rows[cl]["timetree_median"]
            else:
                dropped += 1
        for c in cl.clades:
            ceiling[c] = cap
    T = pd.DataFrame(list(rows.values()))
    T.to_csv(cfg.data("tree", "timetree_node_ages.tsv"), sep="\t", index=False, float_format="%.6f")
    print("%d nodes: %d dated, %d without an estimate, %d dropped as older than an ancestor"
          % (len(T), T.age.notna().sum(), T.timetree_median.isna().sum(), dropped))


if __name__ == "__main__":
    main()
