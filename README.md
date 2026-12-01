# Machine Epistemology

**Independent undergraduate AI research · Symbolic rule learning · Generalisation · Experimental evaluation**

**Central question:** When a model predicts correctly, what evidence shows that it has identified the underlying rule rather than merely fitting observed examples?

**Start here:** [Experiment 1 notebook](Identify_Hidden_Rules_Machine_Epistemology.ipynb) · [1,350-run sweep code](Machine_Epistemology_world_sweep.py) · [Sweep results CSV](sweep_results.csv) · [Reproduction dependencies](requirements.txt)

**Status:** Two controlled synthetic experiments completed; broader concept-formation and transfer investigations remain research directions. This repository distinguishes empirical results from proposed follow-up work.

---

Exploratory research into rule identification, generalisation, and conceptual abstraction in artificial agents.

Research Overview

Machine Epistemology is an ongoing independent research project investigating how artificial learning systems identify underlying rules from limited observations.

A central question is whether successful predictions demonstrate that a system has identified the correct underlying explanation, or whether alternative explanations remain consistent with the available evidence.

The project explores this distinction through controlled computational experiments, symbolic rule learning, and model evaluation.

Experiment 1 — Hidden Rule Identification

Objective

To investigate whether a learning algorithm can identify the correct underlying classification rule from a limited number of observations.

Methodology

A synthetic environment was constructed containing:

16 possible objects, represented by four binary attributes (A, B, C and D).

A hidden classification rule: A = 1 AND B = 1.

24 candidate rules consisting of conjunctions of two attribute conditions.

An initial training set of six randomly selected objects.

A seventh example deliberately selected to distinguish competing explanations.

The learner evaluated candidate rules against the observed training data.

Results

Measurement

Six examples

Seven examples

Rules consistent with training data

2

1

Correct predictions on shared held-out data

6/9

9/9

Held-out accuracy

66.67%

100%

Both learners were evaluated on the same nine objects that neither had seen during training.

Interpretation

The initial training observations were consistent with two different candidate rules. Both explained the observed data, but only one matched the hidden generating rule.

The deliberately selected seventh observation distinguished these competing explanations.

This illustrates why fitting the available observations is not necessarily equivalent to identifying the underlying rule.

Limitations

This experiment is a small, controlled demonstration rather than evidence of general autonomous conceptual discovery.

The hypothesis space was restricted to 24 predefined rules. The seventh example was deliberately selected rather than randomly sampled, and the six-example learner's selection depended on the rule-search ordering.

The experiment does not establish that similar improvements would occur across larger or more complex learning environments.

Repository Contents

Identify_Hidden_Rules_Machine_Epistemology.ipynb — Python experiment and explanations.

machine_epistemology_experiment_1.csv — Numerical results.

machine_epistemology_experiment_1.png — Visual comparison of prediction accuracy.

Reproducing the Experiment

Download the Jupyter notebook or open it in Google Colab.

Ensure the required Python libraries are available, including pandas and Matplotlib.

Execute the notebook cells in order.

Examine the candidate-rule comparisons, held-out predictions and generated results.

Future Research

Planned investigations include repeated trials across different training samples, additional model baselines, noisy observations, and tests of generalisation and transfer.

These experiments will investigate the conditions under which predictive success does or does not provide reliable evidence of underlying rule identification.

Research Status

Ongoing independent exploratory research.

The repository contains an introductory experiment and a completed 1,350-run parameter sweep, with additional research directions described below.


---
## Experiment 2 — Repeated hidden-rule world sweep (1,350 runs)

The [world-sweep Python script](Machine_Epistemology_world_sweep.py) extends the introductory demonstration to repeated simulated environments. **This study has been implemented and executed**; it is separate from the proposed future experiments on open-ended concept construction.

### Research question

How do held-out prediction accuracy, *functional recovery*, and *exact syntactic* recovery of a hidden Boolean rule change when the amount of training data, rule complexity, number of attributes, or label noise changes?

### Method

The script generates binary worlds with 4, 6, or 8 attributes (16, 64, or 256 possible entities). Hidden classification rules are disjunctions of 1–3 two-literal conjunctions (DNF). It compares:

- **1-nearest-neighbour (1-NN)** predictions from the closest labelled training example, measured by Hamming distance.
- **Greedy symbolic rule induction**, which chooses candidate one- or two-literal conjunctions to cover positive training examples, subject to a term budget (the generating complexity plus two). Within the configured worlds, the scoring rule admits only terms with zero false positives on the observed training labels; it stops if no admissible term covers additional positives.
- A **majority-class** reference computed from the held-out label distribution (an oracle reference, not a trained baseline).

The parameter grid is: 3 attribute counts × 3 hidden-rule complexities × 2 training-label noise levels (0% or independently flipped with 10% probability) × 5 *nominal* training densities (8%, 15%, 25%, 40%, 60%) = **90 configurations**, each run with **15 different seeds**, for **1,350 runs**. Only training labels receive noise; held-out labels stay clean.

The script records held-out accuracy for both learners, symbolic training accuracy, exact syntactic rule matching, functional recovery against the entire clean Boolean world, realised training density, and two operational flags. Functional recovery is evaluated only after training and does not change the learned rule. See the code for their precise thresholds. The minimum training size and the requirement to reserve a held-out set mean **actual realised training densities sometimes differ from nominal density settings**.

### Reproduced findings

Means grouped by *nominal* training density, across the remaining parameters:

| Training label noise | Nominal density | Symbolic held-out accuracy | Exact syntactic rule match | Functional recovery |
| --- | ---: | ---: | ---: | ---: |
| 0% | 8% | 75.5% | 20.0% | 23.0% |
| 0% | 15% | 82.6% | 39.3% | 45.9% |
| 0% | 25% | 86.2% | 52.6% | 60.0% |
| 0% | 40% | 91.9% | 65.9% | 74.8% |
| 0% | 60% | 94.1% | 76.3% | 85.2% |
| 10% | 8% | 66.0% | 3.0% | 5.2% |
| 10% | 15% | 69.3% | 10.4% | 10.4% |
| 10% | 25% | 71.4% | 10.4% | 11.1% |
| 10% | 40% | 70.5% | 13.3% | 14.8% |
| 10% | 60% | 69.7% | 17.0% | 17.0% |

Across all 1,350 runs, 416 achieved exact canonical matching and 469 achieved functional recovery. All exact matches were functionally correct; 53 functionally correct rules were not exact matches. The augmented sweep was rerun with the original seeds and learner; every original CSV field reproduced byte-for-byte when the two new columns were removed. The rerun used NumPy 2.3.5 and pandas 2.2.3.

These are descriptive results from controlled synthetic worlds, not evidence of human-like understanding or general autonomous concept discovery. ### Limitations

- **Exact syntactic matching is not logical equivalence.** A learned rule can describe exactly the same Boolean function but fail the exact-match metric because it is written differently. The functional metric checks predictions against all clean labels (including training inputs); it establishes equivalence only within the defined Boolean domain, not recovery of a unique generating representation or transfer to other domains.
- The worlds are deliberately small, use a restricted hidden-rule family, and the greedy solver is not guaranteed to discover an optimal rule.
- The `underdetermined` flag is a training-versus-held-out accuracy diagnostic, **not a direct proof that the correct rule is unidentifiable**.
- The `nn_spurious` flag includes *symbolic learner* exact-match failure in its definition; it **does not directly measure** whether 1-NN has or lacks an internal rule representation.
- Minimum training size is `2 * complexity + 2`, with at least four held-out entities. For 16 entities and complexity 3, nominal densities of 8%, 15%, 25% and 40% all yield 50% realised density. Compare `realised_density` when interpreting density effects; seeds differ across configurations, so these are not paired-world comparisons.
- The greedy learner has no explicit noise-tolerance mechanism: corrupted negative labels can exclude otherwise useful conjunctions. The noise results describe this learner, not symbolic learning in general. The learner also receives a term budget derived from the generating complexity.
- Ground-truth DNF terms can be redundant or repeated; canonical matching ignores term order, literal order and duplicate terms. Neither metric establishes unique identifiability.
- Nominal densities, sampled training counts, noisy-label realisations, and a restricted Boolean hypothesis space limit how widely these findings generalise.

### Reproduce the world sweep

Requires Python 3 and the dependencies in [`requirements.txt`](requirements.txt). From the repository root:

```bash
python -m pip install -r requirements.txt
python Machine_Epistemology_world_sweep.py
```

The [verified results CSV](sweep_results.csv) is included for inspection. The script also writes `sweep_results.csv` alongside the Python file and prints `Total runs: 1350`. Each row contains the run configuration, seed, sample sizes and outcome metrics. The file is automatically regenerated when the script is executed. The original experiment used a machine-specific output path; the published script uses a portable script-relative path. This revision adds evaluation columns and corrects the learner documentation without changing experimental settings or model behaviour.

### CSV column dictionary

| Column | Meaning |
| --- | --- |
| `n_attrs` | Number of binary attributes. |
| `complexity` | Number of generated DNF terms, before deduplication. |
| `density` | Nominal training-set fraction. |
| `noise` | Independent training-label flip probability. |
| `seed` | Random seed for world generation, sampling and noise. |
| `n_entities`, `n_train`, `n_heldout` | Counts of all, training and held-out entities. |
| `nn_heldout_acc` | 1-NN accuracy on clean held-out labels. |
| `sym_train_acc` | Symbolic accuracy on observed (possibly noisy) training labels. |
| `sym_heldout_acc` | Symbolic accuracy on clean held-out labels. |
| `majority_acc` | Majority-class fraction in the held-out labels (oracle reference). |
| `exact_match` | Learned and generating DNF match after canonicalisation. |
| `underdetermined` | Symbolic training accuracy at least `max(0.95, 1 - noise - 0.02)` and held-out accuracy below 0.95. |
| `nn_spurious` | 1-NN held-out accuracy at least 0.90, symbolic exact match false, and nominal density at most 0.30. |
| `functional_match` | Learned rule agrees with every clean label in the finite world. |
| `realised_density` | `n_train / n_entities`. |

Accuracy and density values in the CSV are fractions in [0, 1]; the three flags and functional match are Boolean.

### Current research status

The introductory study and the 1,350-run parameter sweep are **completed computational experiments**. Boolean-function equivalence has now been evaluated for the existing sweep. Subsequent work on stronger baselines, active example selection, reusable abstractions, cross-world transfer, and broader evidence of structure learning is **planned or in progress**, not established by the results above.
