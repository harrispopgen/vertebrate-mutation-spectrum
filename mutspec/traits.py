"""Life-history traits (data/traits/life_history.tsv, built by prep/compile_traits.py)."""
import numpy as np
import pandas as pd
import config as cfg

COLUMN = {"mass": "adult_mass_g", "maturity": "female_maturity_d", "longevity": "longevity_y",
          "fecundity": "annual_fecundity", "offspring": "offspring_rel_mass",
          "generation": "generation_length_d", "bmr": "bmr_w", "bmr_mass": "bmr_mass_g"}
LABEL = {"mass": "adult body mass", "maturity": "female age at maturity", "longevity": "maximum longevity",
         "fecundity": "annual fecundity", "offspring": "offspring / adult mass",
         "mass_fb": "adult body mass, fish from FishBase length-weight"}

MAMMAL = {"Primates", "Rodentia", "Chiroptera", "Carnivora", "Artiodactyla", "Eulipotyphla", "Lagomorpha",
          "Perissodactyla", "Diprotodontia", "Dasyuromorphia", "Afrosoricida", "Proboscidea", "Pilosa",
          "Cingulata", "Monotremata", "Didelphimorphia", "Pholidota", "Scandentia", "Macroscelidea",
          "Sirenia", "Hyracoidea", "Tubulidentata", "Dermoptera", "Peramelemorphia", "Microbiotheria",
          "Paucituberculata", "Notoryctemorphia"}
REPTILE = {"Squamata", "Testudines", "Crocodylia", "Rhynchocephalia"}


def load(species):
    """log10 traits aligned to `species` (NaN where missing). 'mass' is measured adult
    mass (AnAge, then Amniote); 'mass_fb' additionally fills fishes from FishBase
    length-weight relationships."""
    T = pd.read_csv(cfg.data("traits", "life_history.tsv"), sep="\t").set_index("species").reindex(list(species))
    out = pd.DataFrame({k: np.log10(T[c].where(T[c] > 0)).values for k, c in COLUMN.items()})
    m = T.adult_mass_g.fillna(T.adult_mass_fishbase_g)
    out["mass_fb"] = np.log10(m.where(m > 0)).values
    return out


def groups(S):
    """mammals / reptiles by order; birds and amphibians by the orders the panel assigns
    to those classes; everything else is fish. S needs `order` and `class_group`."""
    bo = set(S.order[S.class_group == "Aves"])
    ao = set(S.order[S.class_group == "Amphibia"])
    return np.where(S.order.isin(MAMMAL), "mammals",
                    np.where(S.order.isin(REPTILE), "reptiles",
                             np.where(S.order.isin(bo), "birds",
                                      np.where(S.order.isin(ao), "amphibians", "fish"))))


def zscore(v):
    v = np.asarray(v, float)
    return (v - v.mean(axis=0)) / v.std(axis=0)
