# Dataset Card — AstroMind

**Kepler Objects of Interest (KOI) Cumulative Table**  
Final Generative AI project · Educational exoplanet classification

## Source and usage

NASA Exoplanet Archive / NExScI-Caltech/IPAC. [DOI: 10.26133/NEA4](https://doi.org/10.26133/NEA4). Public scientific table `cumulative`, retrieved via TAP on 30 November 2026 (exact access time not recorded). The archive is periodically updated; the project uses the original CSV snapshot. Public access is verified, but no separate explicit CC BY or other named license for this exact table was established. Follow the [archive acknowledgment guidance](https://exoplanetarchive.ipac.caltech.edu/docs/acknowledge.html). No personal data are used.

## Composition and target

9,564 raw rows; 153 original columns; each row represents a Kepler object of interest (not necessarily a unique star or a planet). Target: `koi_disposition` — FALSE POSITIVE 4,839 (50.6%), CONFIRMED 2,748 (28.7%), CANDIDATE 1,977 (20.7%). Nine numeric inputs: orbital period, transit duration, transit depth, estimated planet radius, equilibrium temperature, incident flux, stellar effective temperature, stellar radius and log surface gravity. See [official column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html).

## Preparation and evaluation

Select features, remove duplicate selected records and missing target/group IDs; fit median imputation only on training folds. Exclude disposition scores, pipeline disposition and false-positive flags from predictors; group by `kepid` so a star cannot span train and test. Fixed seed 42; approximately 80/20 holdout, 1,876 test rows; four-fold stratified group CV on training data. Random Forest selected by macro F1: CV accuracy 72.32% vs dummy baseline 50.15%; holdout accuracy 71.48%, macro F1 66.02%. Candidate recall: 43.6%.

## Limitations, bias and intended use

Kepler's target selection and transit detectability bias the data toward observable signals, especially larger and/or shorter-period planets. Classes are imbalanced; candidate labels may change with further analysis. Missing values and estimated parameters introduce uncertainty. Historical catalog labels are not a prospective discovery ground truth; performance may not transfer to new telescopes or unseen populations. Use for education only: not scientific confirmation, calibrated discovery probability or habitability prediction.

## Related project data

NLP: 372 project-authored synthetic English questions, six balanced labels, 300 train / 72 test. RAG: 13 project-authored summaries of NASA/Archive resources, 21 chunks, original URLs in `knowledge_base/SOURCES.md`, 20 authored evaluation questions. No personal records; synthetic question data do not represent real user traffic. Source rights remain with original providers; the project has not selected a general redistribution license.
