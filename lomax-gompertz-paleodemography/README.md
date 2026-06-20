# Lomax-Gompertz Compound Survival Model: An Applied Demonstration for Paleodemography

This repository applies a compound hazard model — combining the Lomax and
Gompertz distributions — to historical mortality data, as a worked
demonstration of how the method could be used on archaeological skeletal
age-at-death data.

The underlying theory was originally presented as:

> **Lomax-Gompertz Distribution: A Compound Survival Model**
> International Conference of the Kerala Statistical Association, Vimala College, Thrissur, 2024

That paper derived the PDF, CDF, survival and hazard functions in closed
form and validated the model on general lifetime data using MLE, AIC/BIC,
and PP/QQ diagnostics. This repository re-implements and re-applies that
model to a dataset chosen specifically for its relevance to paleodemography,
and documents the full pipeline from raw life table to fitted model.

## Why this matters for archaeology

A central challenge in **paleodemography** — reconstructing mortality and
population dynamics from skeletal assemblages — is that human mortality
risk is rarely constant or monotone over the lifespan. It typically follows
a **bathtub-shaped hazard**:

- **High risk in infancy/early childhood** (vulnerability to infection,
  malnutrition, perinatal complications)
- **A low-risk plateau in adolescence/early adulthood**
- **Rising risk in later life** (senescence)

Standard single-mechanism survival distributions cannot capture this shape:

- The **Lomax distribution** has a *monotonically decreasing* hazard — it
  can represent the early-life decline in risk, but not the late-life rise.
- The **Gompertz distribution** has a *monotonically increasing* hazard —
  the classic model of biological senescence, but it cannot represent the
  early-life mortality spike.

The **Lomax-Gompertz compound model** combines both hazard mechanisms
additively (`h(x) = h_Lomax(x) + h_Gompertz(x)`), allowing the early-life
Lomax term to dominate while young, and the late-life Gompertz term to take
over with age — producing a non-monotone, bathtub-shaped hazard from two
analytically tractable, closed-form components.

This is directly relevant to **paleodemographic age-at-death modelling**,
where skeletal collections routinely show exactly this U-shaped mortality
signature, and to the well-known **osteological paradox** in skeletal
biology, where naively interpreting raw age-at-death distributions can be
misleading without an explicit hazard model to separate frailty effects
from chronological aging effects.

## What this repository does

Because individual-level archaeological skeletal age-at-death datasets are
not freely available for public re-distribution, this demonstration instead
uses a fully open, citable, and methodologically analogous dataset:
**historical national life tables**, which exhibit the same bathtub-hazard
regime that motivates the model.

| Step | Description |
|---|---|
| 1. Data | Sweden, 1751–1790 abridged life table (by sex), from the [Human Life-Table Database](https://www.lifetable.de/) |
| 2. Simulation | Individual-level lifetimes drawn from the published age-at-death distribution (standard practice when only grouped/aggregate data is available — directly analogous to age-bracket imputation in osteological aging) |
| 3. Fitting | Maximum Likelihood Estimation of Lomax-only, Gompertz-only, and Lomax-Gompertz compound models |
| 4. Validation | AIC/BIC model comparison, PP plots, QQ plots |
| 5. Result | The compound model fits decisively better than either component alone, recovering the bathtub hazard directly from the data |

### Why Sweden 1751–1790?

This period predates the demographic transition and shows classic
pre-industrial mortality: very high infant mortality (~22% probability of
death in year one of life), a sharp decline through childhood, and a
steady rise from middle age onward — a real-world bathtub hazard, not a
synthetic one. It is exactly the shape that archaeological skeletal
populations are also expected to show, while being fully open data with no
access restrictions, unlike most published skeletal datasets.

## Results

### Hazard curve fit (male population shown; female in `results/`)

![Hazard comparison](results/hazard_comparison_male.png)

The compound model (green) closely tracks the published empirical hazard
across the full age range, while Lomax alone (blue, dashed) collapses to
a roughly flat hazard — its known failure mode when forced to fit a
late-life rise — and Gompertz alone (orange, dashed) only captures a
gentle increase, missing the infant/early-childhood mortality spike
entirely.

### Model comparison (AIC/BIC)

![AIC comparison](results/aic_comparison.png)

| Population | Model | k | NLL | AIC | BIC |
|---|---|---|---|---|---|
| Male | Lomax | 2 | 9060.8 | 18125.6 | 18136.8 |
| Male | Gompertz | 2 | 9030.3 | 18064.6 | 18075.9 |
| Male | **Lomax-Gompertz** | 4 | **7944.5** | **15896.9** | **15919.3** |
| Female | Lomax | 2 | 9224.3 | 18452.6 | 18463.8 |
| Female | Gompertz | 2 | 9162.1 | 18328.2 | 18339.4 |
| Female | **Lomax-Gompertz** | 4 | **8061.9** | **16131.8** | **16154.2** |

The compound model improves AIC by roughly **2,100–2,200 points** over the
better of the two single-component models in both sexes — a decisive
improvement that comfortably outweighs the penalty for its two additional
parameters.

### PP/QQ diagnostics

![PP-QQ male](results/pp_qq_male.png)

Both plots track the 45° reference line closely across most of the age
range, with a modest deviation in the early-childhood region — likely
reflecting the coarse 1-2 year age grouping in the original life table
at young ages, which limits the precision of the simulated individual-level
ages there. This is reported transparently rather than smoothed over.

## Repository structure

```
lomax-gompertz-paleodemography/
├── README.md
├── requirements.txt
├── data/
│   ├── SWE_raw.csv                       # full HLD download, all periods/countries=SWE
│   ├── sweden_1751_1790_male.csv          # extracted period table, male
│   ├── sweden_1751_1790_female.csv        # extracted period table, female
│   └── simulated_lifetimes_sweden_1751_1790.csv
├── src/
│   ├── distributions.py    # Lomax, Gompertz, Lomax-Gompertz PDF/CDF/survival/hazard + MLE fitting
│   ├── simulate.py         # life table -> individual-level lifetime simulation
│   ├── fit.py               # fits all 3 models, outputs model_comparison.csv
│   └── plots.py              # generates all figures in results/
├── notebooks/
│   └── lomax_gompertz_fit.ipynb   # walkthrough notebook tying the pipeline together
└── results/
    ├── model_comparison.csv
    ├── hazard_comparison_male.png
    ├── hazard_comparison_female.png
    ├── pp_qq_male.png
    ├── pp_qq_female.png
    └── aic_comparison.png
```

## Reproducing this analysis

```bash
pip install -r requirements.txt
cd src
python simulate.py   # generates data/simulated_lifetimes_sweden_1751_1790.csv
python fit.py         # generates results/model_comparison.csv
python plots.py        # generates all figures in results/
```

## Honest limitations

- This uses **historical population life tables**, not actual skeletal
  age-at-death data. It demonstrates the method on a real, open,
  appropriately-shaped dataset rather than claiming to be a finished
  archaeological analysis.
- Individual lifetimes are **simulated** from the published aggregate
  table (uniform draw within each age interval), not observed directly —
  the same limitation that applies to most osteological age estimation,
  where skeletal age indicators only narrow an individual's age to a
  bracket rather than a precise figure.
- The next step toward a genuine archaeological application would be
  applying this same pipeline to a published skeletal age-at-death
  distribution (e.g. from a cemetery excavation report) where the
  age-bracket counts are available.

## Data source & citation

Sweden life tables: Human Life-Table Database (HLD), Max Planck Institute
for Demographic Research / University of California, Berkeley.
[https://www.lifetable.de/](https://www.lifetable.de/)

## Author

Isha Mohamed Rafi — MSc Statistics with Data Science, Rajagiri College of
Social Sciences. [GitHub](https://github.com/Isha0812) ·
[LinkedIn](https://linkedin.com/in/isha-rafi)
