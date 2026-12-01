"""
Parameter sweep over the closed-compositional-world benchmark:
varies number of attributes, ground-truth rule complexity (number of
disjunctive terms), training-set density, and label noise. For each
configuration, runs many random worlds/seeds and measures:

  (1) how often 1-NN reaches high held-out accuracy without any explicit
      structure (a proxy for "faking" generalisation via local density
      in Hamming space rather than recovering the rule),
  (2) how often the symbolic-search procedure settles on an
      "underdetermined" rule: near-perfect training fit that does not
      reach near-perfect held-out accuracy,
  (3) at what training density these two problems become rare.

All attributes are binary. Ground-truth rules are DNF: a disjunction of
`complexity` conjunctive terms, each term a conjunction of exactly 2
distinct-attribute literals (kept fixed at 2 to isolate the effect of the
*number* of terms from the effect of term size -- a documented scope
choice).

Symbolic search is a greedy separate-and-conquer (set-covering) rule
learner rather than exhaustive enumeration, since exhaustive search over
the candidate-conjunction space is intractable once n_attrs > ~5. This is
a standard, auditable rule-induction procedure (in the spirit of CN2 /
AQ-family covering algorithms), not a hand-tuned solver for this task.
"""

import itertools
from pathlib import Path
import random
import numpy as np
import pandas as pd

RNG_SEED = 12345

# ---------------------------------------------------------------------------
# World generation
# ---------------------------------------------------------------------------

def make_world(n_attrs, complexity, rng, min_pos_frac=0.15, max_pos_frac=0.65, max_tries=200):
    """Binary world with n_attrs attributes (each 2 values) and a DNF rule
    of `complexity` terms, each a 2-literal conjunction over distinct
    attributes. Retries until the positive class fraction is non-degenerate."""
    n_entities = 2 ** n_attrs
    # entity matrix: each row is an entity, each column an attribute value 0/1
    # attribute i has values {0,1}; entity encoding = all binary vectors of length n_attrs
    entities = np.array(list(itertools.product([0, 1], repeat=n_attrs)), dtype=np.int8)

    # one-hot encoding: for each attribute, 2 columns (value=0, value=1)
    onehot = np.zeros((n_entities, 2 * n_attrs), dtype=bool)
    for a in range(n_attrs):
        onehot[:, 2 * a + 0] = entities[:, a] == 0
        onehot[:, 2 * a + 1] = entities[:, a] == 1

    literals = [(a, v) for a in range(n_attrs) for v in (0, 1)]  # index into onehot columns
    lit_col = {lit: i for i, lit in enumerate(literals)}

    for _ in range(max_tries):
        terms = []
        for _t in range(complexity):
            attrs_chosen = rng.sample(range(n_attrs), 2)
            term = [(a, rng.choice([0, 1])) for a in attrs_chosen]
            terms.append(term)
        cols_per_term = [[lit_col[l] for l in term] for term in terms]
        label = np.zeros(n_entities, dtype=bool)
        for cols in cols_per_term:
            label |= onehot[:, cols].all(axis=1)
        pos_frac = label.mean()
        if min_pos_frac <= pos_frac <= max_pos_frac:
            return onehot, label.astype(int), terms, literals, lit_col
    # fall back to whatever we last generated if no non-degenerate rule found
    return onehot, label.astype(int), terms, literals, lit_col


# ---------------------------------------------------------------------------
# Symbolic search: greedy separate-and-conquer rule induction
# ---------------------------------------------------------------------------

def candidate_conjunctions(literals, n_attrs):
    """All single literals and all 2-literal conjunctions over distinct
    attributes (mirrors the original pilot's bounded hypothesis space)."""
    singles = [[lit] for lit in literals]
    pairs = []
    for l1, l2 in itertools.combinations(literals, 2):
        if l1[0] != l2[0]:
            pairs.append([l1, l2])
    return singles + pairs


def satisfies(onehot, cols):
    return onehot[:, cols].all(axis=1)


def induce_rule_greedy(onehot_train, y_train, candidates, lit_col, max_terms):
    """Greedy set-covering: repeatedly add the conjunction that covers the
    most currently-uncovered positives with zero false positives on the
    training set for the configured worlds, stopping when no admissible
    term adds coverage or the term budget is exhausted."""
    uncovered = (y_train == 1).copy()
    chosen = []
    for _ in range(max_terms):
        if not uncovered.any():
            break
        best_cand, best_score, best_fp, best_len = None, -1, None, None
        for cand in candidates:
            cols = [lit_col[l] for l in cand]
            pred = satisfies(onehot_train, cols)
            tp_new = int((pred & uncovered).sum())
            fp = int((pred & (y_train == 0)).sum())
            if tp_new == 0:
                continue
            # In this sweep (at most 256 entities), any FP makes the
            # score lower than -1, so only zero-FP terms are accepted.
            score = tp_new - 1000 * fp
            if (score > best_score) or (score == best_score and len(cand) < (best_len or 99)):
                best_cand, best_score, best_fp, best_len = cand, score, fp, len(cand)
        if best_cand is None:
            break
        chosen.append(best_cand)
        cols = [lit_col[l] for l in best_cand]
        pred = satisfies(onehot_train, cols)
        uncovered &= ~pred
    return chosen


def rule_predict(onehot, rule, lit_col):
    if not rule:
        return np.zeros(onehot.shape[0], dtype=bool)
    pred = np.zeros(onehot.shape[0], dtype=bool)
    for term in rule:
        cols = [lit_col[l] for l in term]
        pred |= satisfies(onehot, cols)
    return pred


def canonical(rule):
    return frozenset(frozenset(term) for term in rule)


# ---------------------------------------------------------------------------
# Single-run evaluation
# ---------------------------------------------------------------------------

def one_nn_predict(X_train, y_train, X_query):
    # Hamming distance via one-hot vectors (equivalent to attribute mismatches *2)
    preds = np.zeros(X_query.shape[0], dtype=int)
    for i in range(X_query.shape[0]):
        d = (X_train != X_query[i]).sum(axis=1)
        nn = np.argmin(d)
        preds[i] = y_train[nn]
    return preds


def run_one(n_attrs, complexity, density, noise, seed):
    rng = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    onehot, label, true_terms, literals, lit_col = make_world(n_attrs, complexity, rng)
    n_entities = onehot.shape[0]

    idx = np.arange(n_entities)
    np_rng.shuffle(idx)
    n_train = max(int(round(density * n_entities)), 2 * complexity + 2)
    n_train = min(n_train, n_entities - 4)  # leave a held-out set
    train_idx, heldout_idx = idx[:n_train], idx[n_train:]

    y_train_clean = label[train_idx]
    y_heldout = label[heldout_idx]

    # apply label noise to training labels only
    y_train = y_train_clean.copy()
    if noise > 0:
        flip_mask = np_rng.rand(len(y_train)) < noise
        y_train[flip_mask] = 1 - y_train[flip_mask]

    onehot_train = onehot[train_idx]
    onehot_heldout = onehot[heldout_idx]

    # --- 1-NN baseline ---
    nn_preds = one_nn_predict(onehot_train, y_train, onehot_heldout)
    nn_heldout_acc = (nn_preds == y_heldout).mean()
    nn_train_preds = one_nn_predict(onehot_train, y_train, onehot_train)  # trivially perfect (self-match)

    # majority-class baseline for reference
    majority_acc = max(y_heldout.mean(), 1 - y_heldout.mean())

    # --- symbolic search (greedy set covering) ---
    candidates = candidate_conjunctions(literals, n_attrs)
    max_terms = complexity + 2  # small slack over true complexity
    rule = induce_rule_greedy(onehot_train, y_train, candidates, lit_col, max_terms)
    train_pred = rule_predict(onehot_train, rule, lit_col)
    heldout_pred = rule_predict(onehot_heldout, rule, lit_col)
    sym_train_acc = (train_pred == y_train).mean()
    sym_heldout_acc = (heldout_pred == y_heldout).mean()
    exact_match = canonical(rule) == canonical(true_terms)
    # Compare across the entire clean Boolean world, including training inputs.
    full_pred = rule_predict(onehot, rule, lit_col)
    functional_match = bool(np.array_equal(full_pred, label))

    underdetermined = (sym_train_acc >= max(0.95, 1 - noise - 0.02)) and (sym_heldout_acc < 0.95)
    nn_spurious = (nn_heldout_acc >= 0.9) and (not exact_match) and (density <= 0.30)

    return dict(
        n_attrs=n_attrs, complexity=complexity, density=density, noise=noise, seed=seed,
        n_entities=n_entities, n_train=n_train, n_heldout=len(heldout_idx),
        nn_heldout_acc=nn_heldout_acc, sym_train_acc=sym_train_acc, sym_heldout_acc=sym_heldout_acc,
        majority_acc=majority_acc, exact_match=exact_match, underdetermined=underdetermined,
        nn_spurious=nn_spurious,
        functional_match=functional_match, realised_density=n_train / n_entities,
    )


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

N_ATTRS = [4, 6, 8]
COMPLEXITY = [1, 2, 3]
NOISE = [0.0, 0.1]
DENSITY = [0.08, 0.15, 0.25, 0.4, 0.6]
N_SEEDS = 15

rows = []
run_id = 0
for n_attrs in N_ATTRS:
    for complexity in COMPLEXITY:
        for noise in NOISE:
            for density in DENSITY:
                for s in range(N_SEEDS):
                    seed = RNG_SEED + run_id
                    run_id += 1
                    rows.append(run_one(n_attrs, complexity, density, noise, seed))

df = pd.DataFrame(rows)
output_path = Path(__file__).resolve().parent / "sweep_results.csv"
df.to_csv(output_path, index=False)
print(f"Saved results to: {output_path}")
print(f"Total runs: {len(df)}")
print(df.head())