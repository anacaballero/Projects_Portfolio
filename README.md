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

**Data:** 346 historical loans: 260 paid off and 86 in collection (75% / 25%). Predictors: principal, term, applicant age, education, gender, the scheduled number of days between the effective date and the due date, and `is_weekend` (the loan was issued on a Saturday or Sunday). Identifier columns and raw dates are left out.

**Method**

- Stratified 80/20 split: 276 loans for training and model selection, 70 loans held out for the final test.
- All preprocessing (imputation, scaling, one-hot encoding) sits inside scikit-learn pipelines, so every cross-validation fold fits it on its own training rows only. No information leaks from validation or test data.
- Feature engineering: `is_weekend` comes from the effective date, which is known when the loan is issued. In the training rows, 94% of weekday loans were paid off against 60% of weekend loans. A controlled ablation (same model, same folds, only `is_weekend` added) raised cross-validated ROC AUC from 0.52 to 0.72 for logistic regression and from 0.49 to 0.71 for a shallow decision tree, with the test set still closed.
- A majority-class baseline as the minimum reference any model has to beat.
- Eleven classifiers compared on the same stratified 5-fold cross-validation: logistic regression, k-nearest neighbours, decision tree, random forest, extra trees, gradient boosting, AdaBoost, Gaussian naive Bayes, LDA, RBF SVM and a small MLP.
- `GridSearchCV` tuning for six of them: logistic regression, KNN, decision tree, random forest, gradient boosting and RBF SVM.
- Selection metric: mean macro-F1, which gives both outcomes equal weight; the cost of each type of error is unknown. The model is chosen on cross-validation before the test set is opened.
- Test evaluation: accuracy, macro-F1, F1 for `PAIDOFF`, ROC AUC, average precision, confusion matrix, ROC and precision-recall curves, plus a learning curve and the fitted decision trees.

**Results**

| Model | CV macro-F1 (mean ± SD) | Test macro-F1 | Test ROC AUC |
|---|---:|---:|---:|
| Majority baseline | 0.429 ± 0.002 | 0.431 | 0.500 |
| Tuned logistic regression (C = 0.01, balanced class weights), selected by CV | 0.621 ± 0.082 | 0.643 | 0.794 |

On the 70 test loans, the selected model caught 16 of the 17 loans that went to collection, at the cost of flagging 23 of the 53 paid-off loans as risky.

**Conclusion:** the day of the week on which a loan was issued carries most of the signal. With it, the selected model clearly beats the baseline on held-out loans. However, every loan in the file was issued within a single week (seven dates, 8 to 14 September 2016), so "weekend" here means "issued on 10 or 11 September". The relationship may reflect that particular batch rather than a durable lending pattern, and it would need confirming on loans from other weeks before anyone relied on it.

**Limitations:** the test set has only 70 loans (17 in collection), so test metrics are noisy. The random split puts loans from the same dates in both training and test. The costs of a wrong approval and a wrong rejection are unknown, so no decision threshold is set. Gender and education are used only as in the course exercise; any real lending use would need a fairness and governance review.

**Stack:** `Python` `pandas` `NumPy` `scikit-learn` `Plotly` `matplotlib` `Google Colab`

The Plotly charts are interactive and appear when the notebook runs in Colab; GitHub's preview does not render them.

---

## Statistical Inference Studies (R)

Three inferential analyses on large public datasets:

**BRFSS dataset** — Health and BMI distributions across the US population by gender; significance testing of demographic differences.

**GSS (1972–2012)** — Political leaning differences by race; hypothesis testing and confidence interval estimation.

**Movie audience scores** — Linear regression model for predicting ratings; feature selection, multicollinearity analysis, and model diagnostics.

**Stack:** `R` `ggplot2` `dplyr` `tidyr`
