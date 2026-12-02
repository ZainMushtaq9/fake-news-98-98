# Fake News Detection with TF-IDF and Classic ML
An ML notebook, with a full 30-cell EDA,
model training and validation.
The baseline's TF-IDF + MultinomialNB pipeline is verified as-is (same TF-IDF settings, same 80/20 split with seed 0, same MultinomialNB). Two changes: the TF-IDF vectoriser is fitted on the training set only (the baseline fits it on the full data before the split), and a Logistic Regression model is added alongside Naive Bayes. The LSTM/deep-learning part is not run — there is no GPU here. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added.
- **Dataset:** Fake news classification — 44,898 articles: 23,481 fake, 21,417 real
- **Notebook:** `fake-news-98-98.ipynb` (42 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=8980, seed 0)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.9883** | 0.9882 | 0.9884 | 0.9883 | 0.9988 |
| MultinomialNB | 0.9315 | 0.9315 | 0.9312 | 0.9313 | 0.9813 |
Per class (Logistic Regression): fake (0): precision 0.9914, recall 0.9862, F1 0.9888; real (1): 0.9849 / 0.9907 / 0.9878. Confusion matrix (test, n=8980): [[4629, 65], [40, 4246]].
MultinomialNB 5-fold CV on the training set: mean **0.9354**, std 0.0039; fold scores 0.9361, 0.9388, 0.9360, 0.9382, 0.9280. Majority-class dummy baseline: 0.5227. Most indicative fake words (Naive Bayes log-odds): myanmar 4.71, rohingya 4.43, reuters 4.33, catalan 4.10.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Top words](outputs/figures/eda11_top_words.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Most indicative words](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `fake-news-98-98.ipynb` — clean notebook: 42 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), TF-IDF + MultinomialNB and Logistic Regression, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/Fake.csv` — fake articles (23,481 rows)
- `data/True.csv` — real articles (21,417 rows)
- `outputs/figures/` — 27 PNG charts
- `outputs/tables/` — 35 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 37-fake-news-98-98
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
fake-news-98-98.ipynb \
--output fake-news-98-98.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in about 20 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
