# Fake News Detection with TF-IDF and Classic Machine Learning

Classify news articles as fake or real from TF-IDF text features — 99.44% accurate on the test set, with the coefficient audit showing the model leans on outlet fingerprints.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| Linear SVC | 0.9944 | 0.9945 | 0.9941 | 0.9943 | 0.9996 |
| Logistic Regression C=10 | 0.9923 | 0.9926 | 0.9920 | 0.9923 | 0.9996 |
| Logistic Regression | 0.9876 | 0.9880 | 0.9871 | 0.9875 | 0.9992 |
| SGD Log Loss | 0.9813 | 0.9821 | 0.9804 | 0.9812 | 0.9984 |
| MultinomialNB | 0.9375 | 0.9370 | 0.9371 | 0.9370 | 0.9843 |

- Test set: **7,821 held-out articles**; only **44 misclassified** (7,777 correct).
- The strongest signal is an outlet fingerprint: the word "reuters" carries the largest Logistic Regression coefficient (22.092), and 99.96% of articles containing a link are real.
- The best model (Linear SVC) has no cross-validation score — only Logistic Regression (0.9825) and MultinomialNB (0.9379) were cross-validated.
- Final live demo in the notebook: **2/3 CORRECT** — the one miss is a fake article called real.

## Data

News articles in two files: `Fake.csv` (23,481 articles) and `True.csv` (21,417 articles), with title, text, subject, date and label. After dropping duplicate texts, 39,105 articles remain (real 21,197, fake 17,908). The files are **not** shipped in the repository — place them beside the notebook before running. Missing values 0; TF-IDF vocabulary 20,000 terms, English stop words removed.

![Test accuracy by model](figures/model-comparison.png)

![Confusion matrix, Linear SVC](figures/confusion-matrix.png)

![Words pushing towards real vs fake, Logistic Regression coefficients](figures/word-coefficients.png)

![Accuracy by word-count band](figures/accuracy-by-word-count-band.png)

## Files

- `37-fake-news-98-98-github.ipynb` — the full analysis, 32 code cells, executed with stored outputs (0 errors).
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's plot outputs: accuracy-by-word-count-band.png, confusion-matrix.png, model-comparison.png, word-coefficients.png.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Place `Fake.csv` and `True.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=0`), so a rerun gives the same numbers.
