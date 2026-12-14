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

Notebook: [`loan_repayment_classification.ipynb`](loan_repayment_classification.ipynb). Dataset and task from the final project of IBM's *Machine Learning with Python* course (Coursera).

**Question:** Can the fields recorded when a loan is issued tell apart loans that were paid off (`PAIDOFF`) from loans that went to collection (`COLLECTION`)?

**Data:** 346 historical loans: 260 paid off and 86 in collection (75% / 25%). Predictors: principal, term, applicant age, education, gender, and the scheduled number of days between the effective date and the due date. Identifier columns and raw dates are left out.

**Method**

- Stratified 80/20 split: 276 loans for training and model selection, 70 loans held out for the final test.
- All preprocessing (imputation, scaling, one-hot encoding) sits inside scikit-learn pipelines, so every cross-validation fold fits it on its own training rows only. No information leaks from validation or test data.
- A majority-class baseline as the minimum reference any model has to beat.
- Eleven classifiers compared on the same stratified 5-fold cross-validation: logistic regression, k-nearest neighbours, decision tree, random forest, extra trees, gradient boosting, AdaBoost, Gaussian naive Bayes, LDA, RBF SVM and a small MLP.
- `GridSearchCV` tuning for six of them: logistic regression, KNN, decision tree, random forest, gradient boosting and RBF SVM.
- Selection metric: mean macro-F1, which gives both outcomes equal weight; the cost of each type of error is unknown. The model is chosen on cross-validation before the test set is opened.
- Test evaluation: accuracy, macro-F1, F1 for `PAIDOFF`, ROC AUC, average precision, confusion matrix, ROC and precision-recall curves, plus a learning curve and the fitted decision trees.

**Results**

| Model | CV macro-F1 (mean ± SD) | Test macro-F1 | Test ROC AUC |
|---|---:|---:|---:|
| Majority baseline | 0.429 ± 0.002 | 0.431 | 0.500 |
| Tuned KNN (k = 7, distance-weighted), selected by CV | 0.525 ± 0.033 | 0.456 | 0.384 |

Across all candidates, test ROC AUC ranged from 0.35 to 0.59.

**Conclusion:** the cross-validation lead of the selected model did not hold on the held-out loans. Its test ROC AUC is below chance, and no candidate clearly beats the majority baseline. With these fields and 346 loans the notebook finds no reliable signal, and it reports that rather than picking a model by its test score.

**Limitations:** the test set has only 70 loans (17 in collection), so test metrics are noisy. The costs of a wrong approval and a wrong rejection are unknown, so no decision threshold is set. Gender and education are used only as in the course exercise; any real lending use would need a fairness and governance review.

**Stack:** `Python` `pandas` `NumPy` `scikit-learn` `Plotly` `matplotlib` `Google Colab`

The Plotly charts are interactive and appear when the notebook runs in Colab; GitHub's preview does not render them.

---

## Statistical Inference Studies (R)

Three inferential analyses on large public datasets:

**BRFSS dataset** — Health and BMI distributions across the US population by gender; significance testing of demographic differences.

**GSS (1972–2012)** — Political leaning differences by race; hypothesis testing and confidence interval estimation.

**Movie audience scores** — Linear regression model for predicting ratings; feature selection, multicollinearity analysis, and model diagnostics.

**Stack:** `R` `ggplot2` `dplyr` `tidyr`
