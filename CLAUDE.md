# Bucharest rent listings – Data Mining project

Team project (Master's, Data Mining, Sem I). We study the Bucharest rental market from listings scraped
from three platforms (Storia, OLX, Imobiliare.ro). The business questions are in `Hypothesis questions.md`:

1. What drives rent prices in Bucharest? (linear regression, read the coefficients)
2. When is a rent fair? (predicted vs actual price, residuals)
3. Agency or private landlord: who has the better deals?
4. How do listings cluster? (PCA + clustering, possibly on the text/image embeddings)
5. Do similar-looking properties cluster around the same price?

## What is in git and what is not

Only the notebooks and docs are tracked. **Data files are not in the repo** (too large: the raw dump is 3.6 GB,
`listings.csv` 2.5 GB). Get them from a teammate and place them in the folders below with the exact same names.
`.gitignore` excludes `Data/1. bronze`, `Data/2. silver`, `scripts/` and `extra_data_format.json`; never commit
CSV / NPY / backup files.

## Folder layout (medallion style)

```
Data/
  1. bronze/   raw Postgres dump (pg_dumpall, plain-text COPY format) of the original scraping database
  2. silver/   tables extracted from the dump, unfiltered
     listings.csv               92,937 rows × 27 cols, all cities, includes the `extras` JSON and image_urls
     listings_slim.csv          same rows without the heavy `extras` / `image_urls` columns
     listings_embedding.npy     (92937, 384) text embeddings, row i = row i of listings.csv
     listings_image_embedding.npy (92937, 512) image embeddings, same alignment
     crawl_run_logs.csv, availability_check_logs.csv   scraper run metadata
  3. gold/
     bucharest_listings.csv     Bucharest only, blanks filled from `extras` (77,701 rows × 35 cols)
     Data prep.ipynb            cleaning notebook: gold CSV -> platinum CSV
  4. platinum/
     bucharest_listings_cleaned.csv   final analysis table (65,836 rows × 51 cols)
     EDA.ipynb                  EDA + modelling (OLS, random forest, Gauss-Markov checks)
scripts/build_bucharest_curated.py   silver listings.csv -> gold bucharest_listings.csv (not tracked)
Hypothesis questions.md            the business questions (mixed English / Romanian notes)
```

Pipeline: `bronze dump -> silver CSVs -> scripts/build_bucharest_curated.py -> gold -> Data prep.ipynb -> platinum -> EDA.ipynb`.
Notebooks use paths relative to their own folder (e.g. `EDA.ipynb` reads `bucharest_listings_cleaned.csv`),
so run them with the notebook's folder as the working directory. For analysis work, start from the platinum CSV.

## How the data was built

**Gold (`build_bucharest_curated.py`)**
- Keeps Bucharest rows only. `row_id` is the row's position in silver `listings.csv`, so
  `np.load("listings_embedding.npy")[df.row_id]` gives the embeddings for those rows. Never re-number it.
- Fills only empty values from the `extras` JSON column, never overwrites. Every filled field is listed in
  `filled_from_extras` (semicolon-separated).
- `extras` comes in 4 shapes depending on source: Storia full API (`target`, `location.coordinates`, ...),
  older flat Storia (`building_floors_num`, ...), OLX (only `compartimentare`), Imobiliare (`listing_price`, ...).
- Added from extras: `sector`, `latitude`, `longitude`, `layout`, `building_type`, `construction_status`,
  `listed_at`, `imo_building_condition`.

**Platinum (`Data prep.ipynb`)**, in order:
1. Drop sale listings (regex on title/description for vanzare/vand/... without inchiriere).
2. `reference_price` = rent in EUR (RON / 5.349). Keep 190–15,000 EUR only.
3. `days_on_market` = last_seen_at − first_seen_at, in days. Mostly 0, because most listings were seen only once.
4. Drop stub rows (no title) and duplicates on title, description, platform, price, type, heating, district,
   year_built, seller_type (keep the most recent `last_seen_at`).
5. Clean `year_built`, `floor`, `total_floors`, `rooms`, `area_sqm`. Typos are fixed with explicit mappings;
   missing values are filled from "etaj X/Y", "P+N", "N camere" and "NN mp" patterns in the text.

## Derived-column conventions (platinum)

Each cleaned variable has the same family of columns:
- **group / interval** column, a categorical label: `build_period` (OLX intervals: `inainte de 1977`,
  `1977 – 1990`, `1990 – 2000`, `Dupa 2000`), `floor_group`, `building_height`, `area_group`.
- **`*_capped`**, a continuous version for modelling. When only an interval is known, the interval's **lower bound**
  is used. Caps: year 1940–2026, floor −1 (demisol) / 0 (parter) … 10, total floors ≤ 20, rooms 5+ = 5, area ≤ 200 sqm.
- **`*_is_exact`**: False when the capped value came from an interval label rather than an exact number.
  This explains the spikes at 1940/1977/1990/2000 in `year_built_capped`.
- `relative_height` = floor / total floors, in 0..1, NaN if either is unknown.
- `area_from_text` flags areas filled from the description.

Original raw columns (`year_built`, `floor`, `rooms`, `area_sqm`, ...) are kept unchanged next to the cleaned ones.

## Coverage caveats (important for any analysis)

Data availability differs a lot by platform (51,427 Storia, 11,337 OLX, 3,072 Imobiliare.ro rows in platinum):

| Field | Storia | OLX | Imobiliare |
|---|---|---|---|
| seller_type (agency/private) | 85% | 0% | 0% |
| latitude / longitude | 85% | 0% | 0% |
| heating | 73% | 0% | 0% |
| features (amenity tags) | 100% | 0% | 0% |
| sector | 98% | 0% | 82% |
| build_period | 81% | 53% | 0% |

So "agency vs private" can only be answered on Storia. Dropping NaN rows silently removes OLX and Imobiliare
listings. In models we encode missing categoricals as their own level (`"Necunoscut"` / `"unknown"`) instead of
dropping them. Amenities are taken from regex flags on title + description (same source on every platform), not
from Storia's `features`.

## Modelling conventions (EDA.ipynb)

- Target: `log(reference_price)`. Coefficients are read as % effects, `(exp(b) − 1) × 100`. The `log_area`
  coefficient is an elasticity (+1% area → +b% rent).
- OLS via `statsmodels.formula.api`, reference levels set with `Treatment(reference=...)`
  (e.g. district `Militari`, rooms `2`, build period `1977 – 1990`, seller `agency`).
- Assumption tests (`check_gauss_markov`): normality, heteroscedasticity and RESET all reject, which is expected
  with ~60k rows. Use robust errors: `.fit(cov_type="HC3")`. Area and rooms are correlated (0.85).
- Random forest: sklearn, NaNs passed through (needs sklearn ≥ 1.4), district target-encoded.
  Results so far: OLS R² ≈ 0.79, RF R² ≈ 0.86 on log rent (20% test split). The RF score is a bit optimistic
  because near-duplicate listings across platforms can end up in both train and test.

## Gotchas

- `pd.to_numeric` on a string-dtype column returns nullable `Float64`. Comparisons with NA then give `<NA>`, and
  `.mask()`/`.where()` treat that as True. Add `.astype("float64")` before comparisons.
- Category values are in Romanian (`Garsoniera`, `Parter`, `centralizata`, `Necunoscut` = unknown); code and
  comments are in English.
- Python packages used: pandas, numpy, matplotlib, scipy, statsmodels, scikit-learn.
- The docstring of `scripts/build_bucharest_curated.py` still mentions an old path (`Data/extracted/`). The real input is
  `Data/2. silver/listings.csv`.
