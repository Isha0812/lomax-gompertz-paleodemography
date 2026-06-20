"""
Simulate individual-level lifetime data from a published abridged life table.

Why simulate?
-------------
The Human Life-Table Database (HLD) publishes *aggregate* life tables
(age, q(x), l(x), d(x), ...) rather than individual death records --
exactly the situation archaeologists face with skeletal assemblages,
where the underlying "raw data" is usually published as an age-at-death
distribution rather than individual longitudinal records.

To fit a parametric hazard model (Lomax-Gompertz) via maximum likelihood,
we need individual (time, event) pairs. The standard approach -- used
throughout historical demography and paleodemography -- is to treat the
published l(x)/d(x) schedule as defining a population, draw a cohort of
individuals from it, and assign each an exact age at death by sampling
uniformly within their death interval. This preserves the empirical
hazard shape implied by the life table while producing data in the
format a hazard-regression / MLE pipeline expects.

This mirrors how paleodemographers work with skeletal age-at-death
distributions: ages are usually only known to fall within a bracket
(e.g. "20-29 years") based on osteological indicators, and a single
age is commonly imputed within that bracket for modelling purposes.
"""

import numpy as np
import pandas as pd


def simulate_from_life_table(lt: pd.DataFrame, n: int = 2000, seed: int = 42,
                              max_age_cap: float = 100.0) -> pd.DataFrame:
    """
    lt: dataframe with columns Age, AgeInt, d(x), l(x) for a single sex/period,
        sorted by Age ascending, following HLD convention (last row AgeInt=99
        is the open-ended terminal age group).
    n:  number of synthetic individuals to draw.

    Returns a dataframe with columns: age_at_death, event (always 1 here,
    since the life table already conditions on eventual death; censoring
    is not present in a closed cohort life table).
    """
    rng = np.random.default_rng(seed)

    lt = lt.sort_values("Age").reset_index(drop=True)
    d = lt["d(x)"].values.astype(float)
    age_start = lt["Age"].values.astype(float)
    age_int = lt["AgeInt"].values.astype(float)

    # terminal open interval: cap width so we can sample a finite age
    age_int = np.where(age_int >= 99, max_age_cap - age_start, age_int)

    probs = d / d.sum()
    interval_idx = rng.choice(len(lt), size=n, p=probs)

    ages = np.empty(n)
    for i, idx in enumerate(interval_idx):
        lo = age_start[idx]
        width = max(age_int[idx], 1e-6)
        # uniform draw within the death interval (standard paleodemographic
        # / actuarial convention for disaggregating grouped age-at-death data)
        ages[i] = rng.uniform(lo, lo + width)

    out = pd.DataFrame({
        "age_at_death": np.round(ages, 3),
        "event": 1,  # closed cohort: every simulated individual's death is observed
    })
    return out.sort_values("age_at_death").reset_index(drop=True)


if __name__ == "__main__":
    male = pd.read_csv("data/sweden_1751_1790_male.csv")
    female = pd.read_csv("data/sweden_1751_1790_female.csv")

    sim_male = simulate_from_life_table(male, n=2000, seed=42)
    sim_female = simulate_from_life_table(female, n=2000, seed=42)

    sim_male["sex"] = "male"
    sim_female["sex"] = "female"

    combined = pd.concat([sim_male, sim_female], ignore_index=True)
    combined.to_csv("data/simulated_lifetimes_sweden_1751_1790.csv", index=False)

    print(f"Simulated {len(sim_male)} male + {len(sim_female)} female lifetimes")
    print(combined.groupby("sex")["age_at_death"].describe())
