"""
Fit Lomax, Gompertz, and the compound Lomax-Gompertz model to the simulated
Swedish 1751-1790 lifetime data via maximum likelihood, and compare fit
quality using AIC/BIC.
"""

import numpy as np
import pandas as pd
from distributions import (
    fit_lomax, fit_gompertz, fit_lomax_gompertz,
    nll_lomax, nll_gompertz, nll_lomax_gompertz,
    aic, bic,
)


def fit_all(t, event, label):
    n = len(t)

    res_l = fit_lomax(t, event)
    res_g = fit_gompertz(t, event)
    res_lg = fit_lomax_gompertz(t, event)

    rows = []
    rows.append({
        "population": label, "model": "Lomax", "k": 2,
        "params": dict(a=res_l.x[0], b=res_l.x[1]),
        "nll": res_l.fun, "aic": aic(res_l.fun, 2), "bic": bic(res_l.fun, 2, n),
    })
    rows.append({
        "population": label, "model": "Gompertz", "k": 2,
        "params": dict(c=res_g.x[0], d=res_g.x[1]),
        "nll": res_g.fun, "aic": aic(res_g.fun, 2), "bic": bic(res_g.fun, 2, n),
    })
    rows.append({
        "population": label, "model": "Lomax-Gompertz", "k": 4,
        "params": dict(a=res_lg.x[0], b=res_lg.x[1], c=res_lg.x[2], d=res_lg.x[3]),
        "nll": res_lg.fun, "aic": aic(res_lg.fun, 4), "bic": bic(res_lg.fun, 4, n),
    })
    return rows, res_l, res_g, res_lg


if __name__ == "__main__":
    df = pd.read_csv("../data/simulated_lifetimes_sweden_1751_1790.csv")

    all_rows = []
    fits = {}
    for sex in ["male", "female"]:
        sub = df[df["sex"] == sex]
        t = sub["age_at_death"].values
        event = sub["event"].values
        rows, res_l, res_g, res_lg = fit_all(t, event, sex)
        all_rows.extend(rows)
        fits[sex] = {"lomax": res_l, "gompertz": res_g, "lomax_gompertz": res_lg}

    results = pd.DataFrame(all_rows)
    pd.set_option("display.width", 120)
    print(results.to_string(index=False))
    results.to_csv("../results/model_comparison.csv", index=False)

    print("\nFitted parameters:")
    for sex, d in fits.items():
        print(f"\n--- {sex} ---")
        print("Lomax (a,b):           ", d["lomax"].x)
        print("Gompertz (c,d):        ", d["gompertz"].x)
        print("Lomax-Gompertz (a,b,c,d):", d["lomax_gompertz"].x)
