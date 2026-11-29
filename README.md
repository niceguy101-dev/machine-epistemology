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

How do held-out prediction accuracy and *exact syntactic* recovery of a hidden Boolean rule change when the amount of training data, rule complexity, number of attributes, or label noise changes?

### Method

The script generates binary worlds with 4, 6, or 8 attributes (16, 64, or 256 possible entities). Hidden classification rules are disjunctions of 1–3 two-literal conjunctions (DNF). It compares:

- **1-nearest-neighbour (1-NN)** predictions from the closest labelled training example, measured by Hamming distance.
- **Greedy symbolic rule induction**, which chooses candidate one- or two-literal conjunctions to cover positive training examples, subject to a term budget.
- A **majority-class** baseline for reference.

The parameter grid is: 3 attribute counts × 3 hidden-rule complexities × 2 training-label noise levels (0% or independently flipped with 10% probability) × 5 *nominal* training densities (8%, 15%, 25%, 40%, 60%) = **90 configurations**, each run with **15 different seeds**, for **1,350 runs**. Only training labels receive noise; held-out labels stay clean.

The script records held-out accuracy for both learners; symbolic training accuracy; exact syntactic rule matching; and two operational flags. See the code for their precise thresholds. The minimum training size and the requirement to reserve a held-out set mean **actual realised training densities sometimes differ from nominal density settings**.

### Reproduced findings

Means grouped by *nominal* training density, across the remaining parameters:

| Training label noise | Nominal density | Symbolic held-out accuracy | Exact syntactic rule match |
| --- | ---: | ---: | ---: |
| 0% | 8% | 75.5% | 20.0% |
| 0% | 60% | 94.1% | 76.3% |
| 10% | 8% | 66.0% | 3.0% |
| 10% | 60% | 69.7% | 17.0% |

These are descriptive results from controlled synthetic worlds, not evidence of human-like understanding or general autonomous concept discovery. **Important limitations:**

- **Exact syntactic matching is not logical equivalence.** A learned rule can describe exactly the same Boolean function but fail the exact-match metric because it is written differently. The reported match rate must not be read as the rate of functionally correct rule identification.
- The worlds are deliberately small, use a restricted hidden-rule family, and the greedy solver is not guaranteed to discover an optimal rule.
- The `underdetermined` flag is a training-versus-held-out accuracy diagnostic, **not a direct proof that the correct rule is unidentifiable**.
- The `nn_spurious` flag includes *symbolic learner* exact-match failure in its definition; it **does not directly measure** whether 1-NN has or lacks an internal rule representation.
- Nominal densities, sampled training counts, noisy-label realisations, and a restricted Boolean hypothesis space limit how widely these findings generalise.

### Reproduce the world sweep

Requires Python 3 and the dependencies in [`requirements.txt`](requirements.txt). From the repository root:

```bash
python -m pip install -r requirements.txt
python Machine_Epistemology_world_sweep.py
```

The [verified results CSV](sweep_results.csv) is included for inspection. The script also writes `sweep_results.csv` alongside the Python file and prints `Total runs: 1350`. Each row contains the run configuration, seed, sample sizes and outcome metrics. The file is automatically regenerated when the script is executed. For reference, the uploaded original script wrote this CSV to a machine-specific directory; this published copy changes **only the output-file location**, without changing experimental settings, models, or metrics.

### Current research status

The introductory study and the 1,350-run parameter sweep are **completed computational experiments**. Subsequent work on stronger baselines, Boolean-function equivalence, active example selection, reusable abstractions, cross-world transfer, and broader evidence of structure learning is **planned or in progress**, not established by the results above.
