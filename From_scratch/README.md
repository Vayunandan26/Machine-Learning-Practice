# Machine Learning From Scratch

Implementations of core machine learning algorithms in Python, written from scratch to understand how they work internally.

## Why this project

Libraries such as scikit-learn let you train a model in a few lines, but they hide what happens inside. Writing each algorithm yourself makes the maths, the training process and the failure cases visible.

## Algorithms

### Supervised learning

| Folder | Algorithm | Core idea | Typical use |
|---|---|---|---|
| `Linear_Regression/` | Linear regression | Fits a line or hyperplane that minimises squared error | Predicting numbers, such as prices |
| `Logistic_Regression/` | Logistic regression | Passes a linear score through the sigmoid to get a probability | Binary classification |
| `Naive_bayes/` | Naive Bayes | Applies Bayes' theorem, assuming features are independent within a class | Text and spam classification |
| `SVM/` | Support vector machine | Finds the boundary with the widest margin between classes | Classification with clear separation |
| `decision_trees/` | Decision tree | Splits the data repeatedly on the most informative feature | Interpretable predictions |
| `random_forest/` | Random forest | Combines many trees trained on random samples and features | Reducing the overfitting of a single tree |
| `knn/` | k-nearest neighbours | Predicts from the closest training examples | Simple baselines on small datasets |

### Unsupervised learning

| Folder | Algorithm | Core idea | Typical use |
|---|---|---|---|
| `k_means/` | k-means | Alternates between assigning points to the nearest centre and updating the centres | Grouping unlabelled data |

## Getting started

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies.

```bash
git clone https://github.com/Vayunandan26/from-scratch.git
cd from-scratch
uv sync
```

## Usage

Run any script with `uv run`:

```bash
uv run activation_fxns/sigmoid.py
```