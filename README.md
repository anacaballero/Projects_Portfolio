# Applied Data Science — Project Portfolio

Applied projects across demand forecasting, risk classification, and statistical analysis.

---

## Bike-Sharing Demand Forecasting

Neural network for time-series demand prediction, applied to a public bike rental system to optimize fleet allocation across stations.

**Problem:** Operators need to pre-position bikes based on expected demand. Under-stocking loses customers; over-stocking wastes capital. The model predicts hourly ridership from weather, time-of-day, and calendar features.

**Approach:** Feedforward neural network with full manual implementation — forward pass, backpropagation, and stochastic gradient descent. Feature engineering includes one-hot encoding of cyclical time variables and min-max normalization of continuous inputs.

**Stack:** `Python` `NumPy` `pandas` `matplotlib`

---

## Loan Repayment Classification

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anacaballero/Projects_Portfolio/blob/master/loan_repayment_classification.ipynb)

Notebook: [`loan_repayment_classification.ipynb`](loan_repayment_classification.ipynb) · [view it with the interactive charts](https://nbviewer.org/github/anacaballero/Projects_Portfolio/blob/master/loan_repayment_classification.ipynb) (GitHub's preview does not show Plotly charts)

**Question:** Can the information available when a loan is issued predict whether it will be paid off or go to collection?

**Data:** 346 loans (260 paid off, 86 in collection). Features: principal, term, age, education, gender, scheduled loan length and `is_weekend` (issued on a Saturday or Sunday).

**Approach:** stratified 80/20 split; preprocessing inside scikit-learn pipelines to avoid leakage; a majority-class baseline; eleven classifiers compared with stratified 5-fold cross-validation and six of them tuned with `GridSearchCV`; the model is chosen by cross-validated macro-F1 before the test set is opened. A controlled ablation shows that `is_weekend` raises cross-validated ROC AUC from 0.52 to 0.72.

**Result:** tuned logistic regression reaches a test macro-F1 of 0.643 and ROC AUC of 0.794 (baseline: 0.431 and 0.500). It catches 16 of the 17 loans that went to collection, while flagging 23 of the 53 paid-off loans.

**Caveat:** all loans were issued in a single week of September 2016, so the weekend effect may be specific to that batch and would need checking on other weeks.

**Stack:** `Python` `pandas` `NumPy` `scikit-learn` `Plotly` `matplotlib` `Google Colab`

---

## Statistical Inference Studies (R)

Three inferential analyses on large public datasets:

**BRFSS dataset** — Health and BMI distributions across the US population by gender; significance testing of demographic differences.

**GSS (1972–2012)** — Political leaning differences by race; hypothesis testing and confidence interval estimation.

**Movie audience scores** — Linear regression model for predicting ratings; feature selection, multicollinearity analysis, and model diagnostics.

**Stack:** `R` `ggplot2` `dplyr` `tidyr`
