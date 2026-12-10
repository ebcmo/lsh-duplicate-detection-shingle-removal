"""
Scalable product duplicate detection with LSH on filtered title shingles.

Code for the paper "Scalable Product Duplicate Detection with Filtered Shingles"
(Text Mining and Recommender Systems, Erasmus University Rotterdam).

Usage:
    python duplicate_detection.py
    python duplicate_detection.py --data path/to/TVs-all-merged.json --output results
    python duplicate_detection.py --failure-only
"""

import argparse
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


# ===== Parameters =====

# Fixed
K = 3
P = 2_147_483_647
N_HASHES = 120
SEED = 69
GAMMA = 0.75
FEATURE_RULES = {"brand": "words", "size": "numbers", "resolution": "numbers"}

# Varied
N_BOOTSTRAPS = 5
R_VALUES = [2, 3, 4, 5, 6, 8]
MAX_DFS = [1.0, 0.5, 0.2, 0.1]
SAME_SHOP_RULES = [True, False]
BASELINES = ["MSMP", "MSMP+"]

# Tuned on the training data of each bootstrap
THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
MUS = [0.1, 0.25, 0.5, 0.75, 0.9]

# Default locations
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "data" / "TVs-all-merged.json"
OUTPUT_DIR = SCRIPT_DIR / "results"


# Failure analysis setting
FAILURE_MAX_DF = 0.2
FAILURE_R = 3


# ===== Load data =====

def read_json(path):
    """Read the dataset."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def to_products(data):
    """Flatten the dataset to one entry per listing."""
    return [product for offers in data.values() for product in offers]


# ===== Similarity measures =====

def qgram_sim(s1, s2, q=3):
    """Q-gram similarity of two strings, as in MSM."""
    pad = "#" * (q - 1)
    g1 = Counter((pad + s1 + pad)[i:i + q] for i in range(len(s1) + q - 1))
    g2 = Counter((pad + s2 + pad)[i:i + q] for i in range(len(s2) + q - 1))
    n1, n2 = sum(g1.values()), sum(g2.values())
    distance = sum(abs(g1[g] - g2[g]) for g in g1.keys() | g2.keys())
    return (n1 + n2 - distance) / (n1 + n2) if n1 + n2 else 0


@lru_cache(maxsize=None)
def qgram_sim_cached(s1, s2):
    """Cached q-gram similarity."""
    return qgram_sim(s1, s2)


def cosine_sim(tokens1, tokens2):
    """Cosine similarity of two word lists."""
    v1, v2 = Counter(tokens1), Counter(tokens2)
    dot = sum(v1[t] * v2[t] for t in v1)
    norm1 = math.sqrt(sum(c * c for c in v1.values()))
    norm2 = math.sqrt(sum(c * c for c in v2.values()))
    return dot / (norm1 * norm2) if norm1 and norm2 else 0


# ===== Title cleaning =====

WEBSITE = re.compile(r"\b[a-z0-9-]+\.(com|net|org|nl|de|be|fr|eu|ca|co\.uk|uk)\b")

UNIT = re.compile(r"^\d+(\.\d+)?(inch|hz|p|k|d|w|cdm2|mm|lbs)?$")


def shop_pattern(shop):
    """Regex for the listing's own shop name."""
    name = shop.lower().split(".")[0]
    name = re.sub(r"[^a-z0-9]", "", name)
    letters = [re.escape(c) for c in name]
    return re.compile(r"\b" + r"[\s-]?".join(letters) + r"\b")


def title_cleaning(title, shop):
    """Clean a product title."""
    t = title.lower()
    t = WEBSITE.sub(" ", t)
    t = shop_pattern(shop).sub(" ", t)
    t = t.replace("\u201d", '"').replace("\u201c", '"')
    t = re.sub(r'(\d+(?:\.\d+)?)\s*(?:-?\s*inch(?:es)?|"|\')', r"\1inch ", t)
    t = re.sub(r"(\d+)\s*-?\s*(?:hz|hertz)\b", r"\1hz", t)
    t = re.sub(r"\bdiagonal(?:ly)?\b|\bdiag\b\.?", "diag", t)
    t = re.sub(r"\s[-\u2013/]\s?|[-\u2013/]\s", " ", t)
    t = re.sub(r"[-/]", "", t)
    t = re.sub(r"[()\[\],;]", " ", t)
    t = re.sub(r"(?<!\d)[.:]|[.:](?!\d)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def model_code(title):
    """Extract the model code from a cleaned title."""
    candidates = [w for w in title.split()
                  if len(w) >= 5
                  and re.search(r"[a-z]", w)
                  and re.search(r"\d", w)
                  and not UNIT.match(w)]
    return max(candidates, key=len) if candidates else None


# ===== Shingling and frequency filter =====

def shingle(text, k=K):
    """Set of k-character shingles of a text."""
    return {text[i:i + k] for i in range(len(text) - k + 1)}


def build_vocabulary(shingle_sets):
    """Map each distinct shingle to a row number."""
    all_shingles = set().union(*shingle_sets)
    return {sh: row for row, sh in enumerate(sorted(all_shingles))}


def shingles_to_rows(shingles, vocabulary):
    """Convert a shingle set to row numbers."""
    return {vocabulary[sh] for sh in shingles}


def frequent_shingles(shingle_sets, max_df):
    """Shingles that occur in more than a share max_df of the titles."""
    doc_freq = Counter(sh for shingles in shingle_sets for sh in shingles)
    n = len(shingle_sets)
    return {sh for sh, count in doc_freq.items() if count / n > max_df}


def filter_shingles(shingles, frequent):
    """Remove frequent shingles; keep the original set if none would be left."""
    kept = shingles - frequent
    return kept if kept else shingles


# ===== Baselines: model words of MSMP and MSMP+ =====

TITLE_MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(?:[0-9]+[^0-9, ]+|[^0-9, ]+[0-9]+)[a-zA-Z0-9]*")
VALUE_MODEL_WORD = re.compile(r"^(\d+(?:\.\d+)?)[a-zA-Z]*$")


def title_model_words(title):
    """Model words of a title (MSMP)."""
    return {m.group(0) for m in TITLE_MODEL_WORD.finditer(title)}


def value_model_words(features_map):
    """Numbers in the key-value values (MSMP+)."""
    words = set()
    for value in features_map.values():
        for token in str(value).lower().split():
            match = VALUE_MODEL_WORD.match(token)
            if match:
                words.add(match.group(1))
    return words


def baseline_representations(df):
    """Token sets of the MSMP and MSMP+ representations."""
    msmp = df["title_clean"].apply(title_model_words)
    msmp_plus = [words | value_model_words(fm) for words, fm in zip(msmp, df["featuresMap"])]
    representations = {"MSMP": list(msmp), "MSMP+": msmp_plus}
    return {name: pd.Series([words if words else {f"<no model words {i}>"} for i, words in enumerate(sets)],
                            index=df.index)
            for name, sets in representations.items()}


# ===== Minhashing =====

def make_hash_functions(n, p=P, seed=SEED):
    """Random hash functions h(x) = (a*x + b) mod p."""
    rng = random.Random(seed)
    return [(rng.randint(1, p - 1), rng.randint(0, p - 1)) for _ in range(n)]


def minhash_signature(rows, hash_functions, p=P):
    """Minhash signature of a set of rows."""
    return [min((a * r + b) % p for r in rows) for a, b in hash_functions]


# ===== LSH =====

def lsh_candidates(signatures, n_bands, rows_per_band):
    """Candidate pairs from LSH with b bands of r rows."""
    candidates = set()
    for band in range(n_bands):
        buckets = defaultdict(list)
        start, end = band * rows_per_band, (band + 1) * rows_per_band
        for product, sig in signatures.items():
            buckets[tuple(sig[start:end])].append(product)
        for products in buckets.values():
            if len(products) > 1:
                candidates.update(combinations(products, 2))
    return candidates


# ===== Key-value pairs (featuresMap) =====

def build_key_neighbors(feature_maps, gamma=GAMMA):
    """Similar key names per key (q-gram similarity above gamma)."""
    keys = sorted({key for fm in feature_maps for key in fm})
    neighbors = {key: {key: 1.0} for key in keys}
    for k1, k2 in combinations(keys, 2):
        sim = qgram_sim(k1.lower(), k2.lower())
        if sim > gamma:
            neighbors[k1][k2] = sim
            neighbors[k2][k1] = sim
    return neighbors


def kvp_msm_sim(fm1, fm2, neighbors):
    """MSM-style key-value similarity; None if no keys match."""
    sim_sum, weight_sum = 0.0, 0.0
    for k1, v1 in fm1.items():
        best_key, best_sim = None, 0.0
        for k2, key_sim in neighbors[k1].items():
            if k2 in fm2 and key_sim > best_sim:
                best_key, best_sim = k2, key_sim
        if best_key is not None:
            value_sim = qgram_sim_cached(str(v1).lower(), str(fm2[best_key]).lower())
            sim_sum += best_sim * value_sim
            weight_sum += best_sim
    return sim_sum / weight_sum if weight_sum > 0 else None


def feature_values(features_map, keyword):
    """Values whose key contains the keyword."""
    return [str(v) for key, v in features_map.items() if keyword in key.lower()]


def value_tokens(text, kind):
    """Words or numbers in a value."""
    pattern = r"[a-z]+" if kind == "words" else r"\d+"
    return set(re.findall(pattern, text.lower()))


def compare_feature(fm1, fm2, keyword, kind):
    """Compare one feature: True (match), False (conflict) or None (unknown)."""
    values1, values2 = feature_values(fm1, keyword), feature_values(fm2, keyword)
    if not values1 or not values2:
        return None
    t1 = set().union(*(value_tokens(v, kind) for v in values1))
    t2 = set().union(*(value_tokens(v, kind) for v in values2))
    if not t1 or not t2:
        return None
    return len(t1 & t2) > 0


def feature_conflict(fm1, fm2, rules=FEATURE_RULES):
    """True if brand, size or resolution clearly differs."""
    return any(compare_feature(fm1, fm2, keyword, kind) is False for keyword, kind in rules.items())


# ===== Duplicate detection =====

def pair_scores(candidates, df, neighbors):
    """Feature conflict, title similarity and key-value similarity per candidate pair."""
    titles, fms = df["title_words"], df["featuresMap"]
    return {(i, j): (feature_conflict(fms[i], fms[j]),
                     cosine_sim(titles[i], titles[j]),
                     kvp_msm_sim(fms[i], fms[j], neighbors))
            for i, j in candidates}


def predict_duplicates(scores, df, threshold, mu, same_shop_rule):
    """Classify candidate pairs with four rules; the first rule that applies decides."""
    codes, shops = df["model_code"], df["shop"]
    predicted = set()
    for (i, j), (conflict, title_sim, kvp_sim) in scores.items():
        if same_shop_rule and shops[i] == shops[j]:  # rule 1
            continue
        if conflict:  # rule 2
            continue
        a, b = codes[i], codes[j]
        if isinstance(a, str) and isinstance(b, str):  # rule 3
            if a.startswith(b) or b.startswith(a):
                predicted.add((i, j))
            continue
        sim = title_sim if kvp_sim is None else mu * title_sim + (1 - mu) * kvp_sim  # rule 4
        if sim >= threshold:
            predicted.add((i, j))
    return predicted


# ===== Evaluation =====

def true_duplicate_pairs(model_ids):
    """All pairs of listings with the same modelID."""
    groups = defaultdict(list)
    for product, model_id in model_ids.items():
        groups[model_id].append(product)
    return {pair for products in groups.values() for pair in combinations(products, 2)}


def evaluate_lsh(candidates, true_pairs):
    """Pair quality, pair completeness and F1*."""
    found = len(candidates & true_pairs)
    pq = found / len(candidates) if candidates else 0
    pc = found / len(true_pairs) if true_pairs else 0
    f1_star = 2 * pq * pc / (pq + pc) if pq + pc > 0 else 0
    return pq, pc, f1_star


def evaluate_final(predicted, true_pairs):
    """Precision, recall and F1."""
    tp = len(predicted & true_pairs)
    fp = len(predicted - true_pairs)
    fn = len(true_pairs - predicted)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
    return precision, recall, f1


def bootstrap_split(n, rng):
    """Bootstrap split into training and test indices."""
    drawn = {rng.randrange(n) for _ in range(n)}
    train = sorted(drawn)
    test = [i for i in range(n) if i not in drawn]
    return train, test


def best_params(scores, df, true_pairs, same_shop_rule):
    """Grid search for theta and mu on the training data."""
    best_t, best_mu, best_f1 = None, None, -1
    for t in THRESHOLDS:
        for mu in MUS:
            predicted = predict_duplicates(scores, df, t, mu, same_shop_rule)
            _, _, f1 = evaluate_final(predicted, true_pairs)
            if f1 > best_f1:
                best_t, best_mu, best_f1 = t, mu, f1
    return best_t, best_mu


# ===== Preparation =====

def prepare_data(path):
    """Load the data and precompute everything independent of the bootstrap."""
    products = to_products(read_json(path))
    df = pd.DataFrame({
        "shop": [p["shop"] for p in products],
        "title": [p["title"] for p in products],
        "modelID": [p["modelID"] for p in products],
        "featuresMap": [p["featuresMap"] for p in products],
    })
    df["title_clean"] = df.apply(lambda row: title_cleaning(row["title"], row["shop"]), axis=1)
    df["title_words"] = df["title_clean"].str.split()
    df["model_code"] = df["title_clean"].apply(model_code)
    df["shingles"] = df["title_clean"].apply(shingle)
    for name, sets in baseline_representations(df).items():
        df[name] = sets
    neighbors = build_key_neighbors(df["featuresMap"])
    vocabulary = build_vocabulary(df["shingles"])
    for name in BASELINES:
        for token in sorted(set().union(*df[name]) - vocabulary.keys()):
            vocabulary[token] = len(vocabulary)
    return df, neighbors, vocabulary


def make_signatures(df, train, vocabulary, hash_functions, max_df):
    """Minhash signatures of the filtered shingle sets."""
    frequent = frequent_shingles(list(df["shingles"].loc[train]), max_df)
    filtered = df["shingles"].apply(lambda sh: filter_shingles(sh, frequent))
    signatures = filtered.apply(lambda sh: minhash_signature(shingles_to_rows(sh, vocabulary), hash_functions))
    return signatures, len(frequent)


def make_baseline_signatures(df, name, vocabulary, hash_functions):
    """Minhash signatures of a baseline representation."""
    return df[name].apply(lambda words: minhash_signature(shingles_to_rows(words, vocabulary), hash_functions))


def setting_name(max_df):
    """Name of a filter level."""
    return "no filter" if max_df == 1.0 else f"max_df = {max_df}"


SETTINGS = [setting_name(max_df) for max_df in MAX_DFS] + BASELINES


# ===== Output =====

def fmt(seconds):
    """Format seconds as a duration."""
    seconds = int(seconds)
    h, m, s = seconds // 3600, seconds % 3600 // 60, seconds % 60
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def data_summary(df):
    """Data statistics."""
    true_pairs = true_duplicate_pairs(df["modelID"])
    same_shop = [pair for pair in true_pairs if df["shop"][pair[0]] == df["shop"][pair[1]]]
    doc_freq = Counter(sh for shingles in df["shingles"] for sh in shingles)
    top3_share = min(count for _, count in doc_freq.most_common(3)) / len(df)
    lines = [
        f"products: {len(df)}",
        f"products per shop: {df['shop'].value_counts().to_dict()}",
        f"distinct modelIDs (unique TVs): {df['modelID'].nunique()}",
        f"true duplicate pairs: {len(true_pairs)}, of which within the same shop: {len(same_shop)}",
        f"distinct shingles (k = {K}): {len(doc_freq)}, average per title: {df['shingles'].apply(len).mean():.1f}",
        f"the three most common shingles occur in at least {top3_share:.0%} of the titles",
    ]
    for max_df in MAX_DFS:
        if max_df < 1.0:
            frequent = {sh for sh, count in doc_freq.items() if count / len(df) > max_df}
            share = df["shingles"].apply(lambda s: len(s & frequent) / len(s) if s else 0).mean()
            lines.append(f"max_df = {max_df}: removes {len(frequent)} shingles, {share:.0%} of an average title")
    for name in BASELINES:
        real = df[name].apply(lambda words: {w for w in words if not w.startswith("<no model words")})
        lines.append(f"{name}: {len(set().union(*real))} distinct model words, average per product: "
                     f"{real.apply(len).mean():.1f}, products without model words: {(real.apply(len) == 0).sum()}")
    return lines


def mean_and_std(df_results, rule):
    """Mean and standard deviation over the bootstraps per setting."""
    part = df_results[df_results["same_shop_rule"] == rule].drop(columns=["bootstrap", "same_shop_rule", "max_df"])
    if part.empty:
        return None, None
    group = ["setting", "r", "b"]
    order = {name: i for i, name in enumerate(SETTINGS)}

    def ordered(table):
        table = table.reset_index()
        return table.sort_values(["setting", "r"], key=lambda col: col.map(order) if col.name == "setting" else col,
                                 ignore_index=True)

    return ordered(part.groupby(group).mean()), ordered(part.groupby(group).std())


def plot_measures(df_mean, path):
    """Plot PQ, PC, F1* and F1 against the fraction of comparisons."""
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    markers = ["o", "s", "^", "D", "x", "+"]
    colors = ["C0", "C1", "C2", "C3", "0.35", "0.0"]
    fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.2), sharex=True)
    for ax, metric in zip(axes.flat, ["PQ", "PC", "F1*", "F1"]):
        for i, name in enumerate(SETTINGS):
            part = df_mean[df_mean["setting"] == name].sort_values("fraction")
            if part.empty:
                continue
            ax.plot(part["fraction"], part[metric], marker=markers[i % len(markers)], color=colors[i % len(colors)],
                    linestyle="--" if name in BASELINES else "-", markersize=2.5, linewidth=1, label=name)
        ax.set_xscale("log")
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1])
        ax.tick_params(length=2, width=0.6, pad=1.5)
        ax.grid(alpha=0.3, linewidth=0.5)
        top_left = metric in ("PC", "F1")
        ax.text(0.03 if top_left else 0.97, 0.92, metric, transform=ax.transAxes, fontweight="bold",
                ha="left" if top_left else "right", va="top")
    for ax in axes[1]:
        ax.set_xlabel("fraction of comparisons", labelpad=1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               handlelength=2.0, columnspacing=1.2, borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.8, h_pad=0.4)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def latex_table_fraction(mean_with, mean_without, targets=(0.02, 0.05)):
    """LaTeX table of all representations at fixed fractions of comparisons."""
    without = mean_without.set_index(["setting", "r"]) if mean_without is not None else None
    used, rows, missing = set(), [], []
    for target in targets:
        rows.append("\\midrule")
        first = True
        for setting in [name for name in BASELINES + SETTINGS[:len(MAX_DFS)] if name in set(mean_with["setting"])]:
            part = mean_with[mean_with["setting"] == setting]
            row = part.loc[(part["fraction"] - target).abs().idxmin()]
            key = (setting, row["r"])
            name = setting.replace("max_df = ", "")
            if key in used:
                shown = setting if not setting.startswith("max_df") else f"$\\mathit{{max\\_df}} = {name}$"
                missing.append(f"{shown} has no setting near {100 * target:.0f}\\%")
                continue
            used.add(key)
            label = f"$\\approx${100 * target:.0f}\\%" if first else ""
            if setting == SETTINGS[0] and any(b in set(mean_with["setting"]) for b in BASELINES):
                rows.append("\\cmidrule(lr){2-7}")
            f1_without = f"{without.loc[key, 'F1']:.2f}" if without is not None and key in without.index else "--"
            rows.append(f"{label} & {name} & {100 * row['fraction']:.1f} & {row['PQ']:.4f} & {row['PC']:.2f} & "
                        f"{row['F1']:.2f} & {f1_without} \\\\")
            first = False
    note = "; " + ", ".join(missing) + " (see the full results on GitHub)" if missing else ""
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Results of the baselines and the filter levels at about "
        + " and ".join(f"{100 * t:.0f}\\%" for t in targets)
        + f" of comparisons (mean over {N_BOOTSTRAPS} bootstraps){note}.}}",
        "\\label{tab:fraction}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        " & & & & & \\multicolumn{2}{c}{$F1$} \\\\",
        "\\cmidrule(lr){6-7}",
        "Target & Representation & Fraction (\\%) & PQ & PC & with rule & without rule \\\\",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    return "\n".join(lines)


def latex_table_full(mean_with, std_with, mean_without, std_without):
    """LaTeX table of all settings."""
    lines = [
        "\\begin{table}[h]",
        "\\centering",
        f"\\caption{{Results for all settings (mean over {N_BOOTSTRAPS} bootstraps): the filter levels "
        "($\\mathit{max\\_df}$) and the baselines, with the fraction of comparisons (\\%), "
        "PQ, PC, $F1^*$, "
        "and precision, recall and $F1$ with and without the same-shop rule, with the standard deviation over the "
        "bootstraps in brackets. Fraction, PQ, PC and $F1^*$ do not depend on the same-shop rule.}",
        "\\label{tab:all}",
        "\\footnotesize",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llrccccccccc}",
        "\\toprule",
        " & & & & & & \\multicolumn{3}{c}{with same-shop rule} & \\multicolumn{3}{c}{without same-shop rule} \\\\",
        "\\cmidrule(lr){7-9} \\cmidrule(lr){10-12}",
        "Repr. & $r$ & Frac. & PQ & PC & $F1^*$ & Prec. & Rec. & $F1$ & Prec. & Rec. & $F1$ \\\\",
        "\\midrule",
    ]
    with_ = mean_with.set_index(["setting", "r"])
    sd_with = std_with.set_index(["setting", "r"])
    without = mean_without.set_index(["setting", "r"]) if mean_without is not None else None
    sd_without = std_without.set_index(["setting", "r"]) if std_without is not None else None
    for i, setting in enumerate(name for name in SETTINGS if name in set(mean_with["setting"])):
        if i > 0:
            lines.append("\\midrule")
        for j, r in enumerate(sorted(mean_with.loc[mean_with["setting"] == setting, "r"].unique())):
            key = (setting, r)
            row = with_.loc[key]
            name = setting.replace("max_df = ", "").replace("no filter", "none") if j == 0 else ""
            line = (f"{name} & {int(r)} & {100 * row['fraction']:.1f} & {row['PQ']:.4f} & {row['PC']:.2f} & "
                    f"{row['F1*']:.3f} & {row['precision']:.2f} & {row['recall']:.2f} & "
                    f"{row['F1']:.2f} ({sd_with.loc[key, 'F1']:.2f}) & ")
            if without is not None and key in without.index:
                w = without.loc[key]
                line += (f"{w['precision']:.2f} & {w['recall']:.2f} & "
                         f"{w['F1']:.2f} ({sd_without.loc[key, 'F1']:.2f}) \\\\")
            else:
                line += "-- & -- & -- \\\\"
            lines.append(line)
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


# ===== Failure analysis =====

def deciding_rule(score, codes, shops, i, j, threshold, mu, same_shop_rule):
    """Classify one pair and return the rule that decided."""
    conflict, title_sim, kvp_sim = score
    if same_shop_rule and shops[i] == shops[j]:
        return False, "rule 1: same shop"
    if conflict:
        return False, "rule 2: feature conflict"
    a, b = codes[i], codes[j]
    if isinstance(a, str) and isinstance(b, str):
        if a.startswith(b) or b.startswith(a):
            return True, "rule 3: model codes match"
        return False, "rule 3: model codes differ"
    sim = title_sim if kvp_sim is None else mu * title_sim + (1 - mu) * kvp_sim
    if sim >= threshold:
        return True, "rule 4: similarity above threshold"
    return False, "rule 4: similarity below threshold"


def similar_ids(id1, id2):
    """True if two modelIDs differ only in notation."""
    a, b = re.sub(r"[^a-z0-9]", "", str(id1).lower()), re.sub(r"[^a-z0-9]", "", str(id2).lower())
    return a in b or b in a


def failure_analysis(df, neighbors, vocabulary, max_df=FAILURE_MAX_DF, rows_per_band=FAILURE_R):
    """Label every error in the first bootstrap by the step that caused it."""
    rng = random.Random(SEED)
    train, test = bootstrap_split(len(df), rng)
    hash_functions = make_hash_functions(N_HASHES)
    signatures, _ = make_signatures(df, train, vocabulary, hash_functions, max_df)
    n_bands = N_HASHES // rows_per_band
    train_candidates = lsh_candidates(signatures.loc[train], n_bands, rows_per_band)
    test_candidates = lsh_candidates(signatures.loc[test], n_bands, rows_per_band)
    train_true = true_duplicate_pairs(df["modelID"].loc[train])
    test_true = true_duplicate_pairs(df["modelID"].loc[test])
    threshold, mu = best_params(pair_scores(train_candidates, df, neighbors), df, train_true, True)

    scores = pair_scores(test_candidates | test_true, df, neighbors)
    codes, shops = df["model_code"], df["shop"]
    rows = []
    for (i, j), score in scores.items():
        is_true = (i, j) in test_true
        if (i, j) not in test_candidates:
            if is_true:
                rows.append(("false negative", "not a candidate pair (LSH)", i, j))
            continue
        predicted, reason = deciding_rule(score, codes, shops, i, j, threshold, mu, True)
        if predicted and not is_true:
            rows.append(("false positive", reason, i, j))
        elif is_true and not predicted:
            rows.append(("false negative", reason, i, j))

    errors = pd.DataFrame([{
        "type": kind, "reason": reason,
        "modelIDs_differ_only_in_notation": (similar_ids(df["modelID"][i], df["modelID"][j])
                                             if kind == "false positive" else None),
        "shop_1": df["shop"][i], "shop_2": df["shop"][j],
        "modelID_1": df["modelID"][i], "modelID_2": df["modelID"][j],
        "model_code_1": codes[i], "model_code_2": codes[j],
        "title_1": df["title"][i], "title_2": df["title"][j],
    } for kind, reason, i, j in rows])

    lines = [f"failure analysis: first bootstrap, max_df = {max_df}, r = {rows_per_band}, same-shop rule, "
             f"tuned threshold = {threshold}, mu = {mu}",
             f"test duplicates: {len(test_true)}, candidate pairs: {len(test_candidates)}"]
    if len(errors):
        for (kind, reason), count in errors.groupby(["type", "reason"]).size().items():
            lines.append(f"  {kind:15s} {reason:40s} {count}")
        fp = errors[errors["type"] == "false positive"]
        if len(fp):
            lines.append(f"  false positives whose modelIDs differ only in notation: "
                         f"{int(fp['modelIDs_differ_only_in_notation'].sum())} of {len(fp)}")
    return errors, lines


# ===== Experiment =====

def run_experiments(df, neighbors, vocabulary):
    """Run all settings in all bootstraps."""
    hash_functions = make_hash_functions(N_HASHES)
    rng = random.Random(SEED)
    n_steps = N_BOOTSTRAPS * len(SETTINGS) * len(R_VALUES)
    steps_done, start = 0, time.perf_counter()
    results = []

    for boot in range(N_BOOTSTRAPS):
        train, test = bootstrap_split(len(df), rng)
        train_true_pairs = true_duplicate_pairs(df["modelID"].loc[train])
        test_true_pairs = true_duplicate_pairs(df["modelID"].loc[test])
        test_total_pairs = len(test) * (len(test) - 1) // 2

        for setting in SETTINGS:
            t0 = time.perf_counter()
            if setting in BASELINES:
                max_df, n_removed = None, 0
                signatures = make_baseline_signatures(df, setting, vocabulary, hash_functions)
            else:
                max_df = MAX_DFS[SETTINGS.index(setting)]
                signatures, n_removed = make_signatures(df, train, vocabulary, hash_functions, max_df)
            signature_time = time.perf_counter() - t0

            for rows_per_band in R_VALUES:
                n_bands = N_HASHES // rows_per_band
                train_candidates = lsh_candidates(signatures.loc[train], n_bands, rows_per_band)
                t0 = time.perf_counter()
                test_candidates = lsh_candidates(signatures.loc[test], n_bands, rows_per_band)
                lsh_time = time.perf_counter() - t0
                pq, pc, f1_star = evaluate_lsh(test_candidates, test_true_pairs)

                train_scores = pair_scores(train_candidates, df, neighbors)
                t0 = time.perf_counter()
                test_scores = pair_scores(test_candidates, df, neighbors)
                score_time = time.perf_counter() - t0

                for same_shop_rule in SAME_SHOP_RULES:
                    t, mu = best_params(train_scores, df, train_true_pairs, same_shop_rule)
                    t0 = time.perf_counter()
                    predicted = predict_duplicates(test_scores, df, t, mu, same_shop_rule)
                    decision_time = score_time + time.perf_counter() - t0
                    precision, recall, f1 = evaluate_final(predicted, test_true_pairs)
                    results.append({
                        "bootstrap": boot, "same_shop_rule": same_shop_rule, "setting": setting, "max_df": max_df,
                        "removed_shingles": n_removed, "r": rows_per_band, "b": n_bands,
                        "test_products": len(test), "test_duplicates": len(test_true_pairs),
                        "candidates": len(test_candidates), "fraction": len(test_candidates) / test_total_pairs,
                        "PQ": pq, "PC": pc, "F1*": f1_star, "threshold": t, "mu": mu,
                        "precision": precision, "recall": recall, "F1": f1,
                        "signature_time": signature_time, "lsh_time": lsh_time, "decision_time": decision_time,
                    })

                steps_done += 1
                elapsed = time.perf_counter() - start
                remaining = elapsed / steps_done * (n_steps - steps_done)
                print(f"[{steps_done:3d}/{n_steps}] bootstrap {boot + 1}, {setting}, r = {rows_per_band}"
                      f" | elapsed {fmt(elapsed)} | about {fmt(remaining)} left", flush=True)

    return pd.DataFrame(results)


def write_outputs(df_results, summary, failure_lines, output_dir, total_time):
    """Write the figure, tables, csv files and summary."""
    df_results.to_csv(output_dir / "results_per_bootstrap.csv", index=False)
    mean_with, std_with = mean_and_std(df_results, True)
    mean_without, std_without = mean_and_std(df_results, False)
    if mean_with is None:
        raise SystemExit("The figure and the tables need SAME_SHOP_RULES to include True.")
    mean_with.to_csv(output_dir / "results_mean_rule_True.csv", index=False)
    if mean_without is not None:
        mean_without.to_csv(output_dir / "results_mean_rule_False.csv", index=False)

    plot_measures(mean_with, output_dir / "fig_measures_grid")
    (output_dir / "table_fraction.tex").write_text(latex_table_fraction(mean_with, mean_without))
    (output_dir / "table_full.tex").write_text(latex_table_full(mean_with, std_with, mean_without, std_without))

    report = ["===== data =====", *summary, "", "===== failure analysis =====", *failure_lines, "",
              f"total run time: {fmt(total_time)} ({N_BOOTSTRAPS} bootstraps)"]
    (output_dir / "summary.txt").write_text("\n".join(report))


def main():
    parser = argparse.ArgumentParser(description="Duplicate detection with LSH on filtered title shingles.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="path to TVs-all-merged.json")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="folder for the figure, tables and csv files")
    parser.add_argument("--failure-only", action="store_true",
                        help="only run the failure analysis (a few minutes instead of the full experiment)")
    args = parser.parse_args()

    start = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Loading and preparing {args.data} ...", flush=True)
    df, neighbors, vocabulary = prepare_data(args.data)
    summary = data_summary(df)
    print("\n".join(summary), "\n", flush=True)

    print(f"Failure analysis (first bootstrap, max_df = {FAILURE_MAX_DF}, r = {FAILURE_R}) ...", flush=True)
    errors, failure_lines = failure_analysis(df, neighbors, vocabulary)
    errors.to_csv(args.output / "failure_analysis.csv", index=False)
    print("\n".join(failure_lines), "\n", flush=True)
    if args.failure_only:
        print(f"Done in {fmt(time.perf_counter() - start)}. Errors written to: "
              f"{(args.output / 'failure_analysis.csv').resolve()}")
        return

    print(f"Running {N_BOOTSTRAPS} bootstraps x {len(SETTINGS)} representations x {len(R_VALUES)} values of r ...",
          flush=True)
    df_results = run_experiments(df, neighbors, vocabulary)

    write_outputs(df_results, summary, failure_lines, args.output, time.perf_counter() - start)
    print(f"\nDone in {fmt(time.perf_counter() - start)}. Figure, tables and csv files written to: "
          f"{args.output.resolve()}")


if __name__ == "__main__":
    main()