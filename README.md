# Scalable Product Duplicate Detection with Filtered Shingles

Code for the paper *Scalable Product Duplicate Detection with Filtered Shingles* (Eva Obbens), written for the course
Text Mining and Recommender Systems at Erasmus University Rotterdam.

## What this project does

Web shops describe the same products in different ways. Finding which listings describe the same product
(duplicate detection) requires comparing pairs of products, and the number of pairs grows quadratically with
the number of products. Locality-sensitive hashing (LSH) reduces this by only comparing candidate pairs.

In this project, each product title is represented by its set of character 3-shingles. Shingles that occur in
almost every title (such as those of "inch" and "hdtv") make unrelated TVs look similar, so they are removed
before minhashing: every shingle that occurs in more than a share `max_df` of the titles is dropped. The project
measures how this frequency filter changes the trade-off between the fraction of comparisons and the quality
of the duplicates found.

Main result on the TV dataset (1624 listings from four Web shops): the filter reaches the same F1-measure of
about 0.65 with 5.5% instead of 84% of the comparisons, and at about 2% of the comparisons it raises the
F1-measure from 0.37 to 0.61.

As baselines, the representations of MSMP (model words of the title) and MSMP+ (also the numbers in the
key-value pairs) are run through exactly the same minhashing, LSH and classification, so that only the
representation differs.

Minhashing and LSH are implemented from scratch; no LSH library is used.

## Method in short

1. **Title cleaning**: lowercase, remove web addresses and the listing's own shop name (derived from the shop
   field, so new shops need no code changes), unify units (`55"` → `55inch`, `120 Hz` → `120hz`), remove
   punctuation and hyphens within words. The key-value pairs (`featuresMap`) are not cleaned.
2. **Shingling and frequency filter**: each title becomes a set of 3-shingles; shingles that occur in more
   than a share `max_df` of the training titles are removed.
   Baselines: MSMP uses the set of model words of the cleaned title (words with both digits and other
   characters, e.g. `42lv3500`, `1080p`); MSMP+ adds the numbers in the key-value values (`55 inches` → `55`).
   Neither uses the frequency filter.
3. **Minhashing**: 120 hash functions `h(x) = (a·x + b) mod p` with `p = 2^31 − 1` give a signature per title.
4. **LSH**: the signature is split into `b` bands of `r` rows; products with an identical band become a
   candidate pair. Varying `r` gives different fractions of comparisons.
5. **Duplicate detection**: each candidate pair is classified by four rules, where the first rule that applies
   decides: (1) same shop → not a duplicate, (2) clearly different brand, size or resolution → not a duplicate,
   (3) both titles have a model code → duplicate if one code is a prefix of the other, (4) otherwise a weighted
   title and key-value similarity is compared with a threshold.

The `modelID` is only used to build the answer key for tuning and evaluation, never as input for the method.

## Repository structure

```
.
├── duplicate_detection.py   all code (see the sections below)
├── requirements.txt         required Python packages
├── results/                 output of the last run: figure, LaTeX tables, csv files
└── data/                    put the dataset here (not included, see below)
```

`duplicate_detection.py` is organised in sections, in the order of the pipeline:

| Section | Main functions |
|---|---|
| Parameters | all settings of the experiments, at the top of the file |
| Load data | `read_json`, `to_products` |
| Similarity measures | `qgram_sim`, `cosine_sim` |
| Title cleaning | `title_cleaning`, `shop_pattern`, `model_code` |
| Shingling and frequency filter | `shingle`, `build_vocabulary`, `frequent_shingles`, `filter_shingles` |
| Baselines (MSMP and MSMP+) | `title_model_words`, `value_model_words`, `baseline_representations` |
| Minhashing | `make_hash_functions`, `minhash_signature` |
| LSH | `lsh_candidates` |
| Key-value pairs | `build_key_neighbors`, `kvp_msm_sim`, `feature_conflict` |
| Duplicate detection | `pair_scores`, `predict_duplicates` |
| Evaluation | `true_duplicate_pairs`, `evaluate_lsh`, `evaluate_final`, `bootstrap_split`, `best_params` |
| Preparation | `prepare_data`, `make_signatures`, `make_baseline_signatures` |
| Output | `data_summary`, `plot_measures`, `latex_table_fraction`, `latex_table_full` |
| Failure analysis | `failure_analysis`, `deciding_rule`, `similar_ids` |
| Experiment | `run_experiments`, `write_outputs`, `main` |

## How to run

1. Install Python 3.9 or newer and the required packages:
   ```
   pip install -r requirements.txt
   ```
2. Put the dataset `TVs-all-merged.json` (provided with the course) in a folder `data/` next to the script.
3. Run:
   ```
   python duplicate_detection.py
   ```
   Or with other locations:
   ```
   python duplicate_detection.py --data path/to/TVs-all-merged.json --output results
   ```

To only run the failure analysis (a few minutes):
```
python duplicate_detection.py --failure-only
```

A full run (5 bootstraps × 6 representations (4 filter levels and 2 baselines) × 6 values of `r`, with and
without the same-shop rule) takes about an hour or more on a laptop. The script prints its progress with an estimate of the remaining time.
All randomness uses a fixed seed, so every run gives the same results.

The settings of the experiments (number of bootstraps, filter levels, values of `r`, the tuning grids for the
threshold and the weight) are collected at the top of `duplicate_detection.py` and can be changed there.

## Evaluation

- 5 bootstraps: 1624 listings are drawn with replacement; the unique drawn listings (about 63%) form the
  training set and the others the test set.
- The frequency filter is computed on the training titles, and the threshold and weight of rule 4 are tuned
  on the training data. All measures are computed on the test data and averaged over the bootstraps.
- The LSH step is evaluated by pair quality (PQ), pair completeness (PC) and F1*; the final classification
  by precision, recall and F1. All measures are reported against the fraction of comparisons.
- Failure analysis: for one setting (first bootstrap, `max_df = 0.2`, `r = 3`, with the same-shop rule), every
  error on the test set is labelled by the step that caused it: false positives by the rule that wrongly
  accepted them, false negatives by LSH (never a candidate pair) or by the rule that wrongly rejected them.
  False positives whose modelIDs only differ in notation (e.g. `LC-60LE750U` and `LC60LE750U`) are flagged, as
  these are most likely the same TV.

## Output

| File | Contents |
|---|---|
| `fig_measures_grid.pdf` / `.png` | Figure 1 of the paper: PQ, PC, F1* and F1 against the fraction of comparisons, for the filter levels and the baselines |
| `table_fraction.tex` | Table 1 of the paper: the baselines and filter levels at about 2% and 5% of comparisons |
| `table_full.tex` | all settings, with and without the same-shop rule |
| `results_per_bootstrap.csv` | every single run (bootstrap × representation × `r` × same-shop rule) |
| `results_mean_rule_True.csv` | mean over the bootstraps per setting, with the same-shop rule |
| `results_mean_rule_False.csv` | the same, without the same-shop rule |
| `failure_analysis.csv` | every error in the failure analysis, with its reason, titles and modelIDs |
| `summary.txt` | data statistics reported in the paper, the error counts of the failure analysis and the total run time |