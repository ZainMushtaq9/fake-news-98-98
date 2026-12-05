# Fake News Detection with TF-IDF and Classic Machine Learning

## 1. Title

Fake News Detection with TF-IDF and Classic Machine Learning: 99.44% Accuracy, Built on Outlet Fingerprints

## 2. Abstract

This project classifies news articles as fake (label 0) or real (label 1) from their text, using TF-IDF features (20,000 terms, English stop words removed) and five classic models. The data are 44,898 articles from two files — 23,481 fake and 21,417 real — cleaned to 39,105 by dropping duplicate texts. The split is stratified 80/20 (31,284 train / 7,821 test).

Linear SVC is best: test accuracy **0.9944**, macro precision 0.9945, macro recall 0.9941, macro F1 0.9943, ROC-AUC 0.9996. Logistic Regression with C=10 reaches 0.9923 and plain Logistic Regression 0.9876. Only 44 of 7,821 test articles are misclassified. The headline is real on this test set — and the report states plainly what it is made of: the strongest signals are outlet fingerprints, not truth. The word "reuters" carries the largest Logistic Regression coefficient (22.092), weekday names and "said" push towards real, and 99.96% of articles containing a link are real. The final three-sample demo scores 2/3. The data files are not shipped in the repository.

## 3. Gap

Fake-news detection is usually reported as a clean text-classification win: TF-IDF plus a linear model, accuracy above 99%, done. That framing skips the question of what the model actually learned. In this dataset the two classes come from different places with different house styles, and the text carries the address of its origin. The word "reuters" is the single strongest predictor of "real" (coefficient 22.092, ahead of "said" at 18.301); weekday names (wednesday, tuesday, thursday, friday, monday) all push towards real; and a hyperlink is almost a label by itself — 99.96% of articles containing one are real, while 85.5% of fake articles contain none.

What was missing was an audit of the signal, not another point of accuracy: which words drive the decision, how the model behaves on short versus long articles, and whether the best model was ever cross-validated. A detector that recognises the Reuters byline will fail on fake news that copies a real outlet's style — and on real news from an outlet it has never seen.

## 4. Innovation

The innovation is the audit wrapped around a standard pipeline:

- **Coefficient audit.** The Logistic Regression coefficients are printed per word, top 15 in each direction, so the reader can see the model is keying on "reuters", "said", "washington" and weekday names for real, and on "video", "just", "image", "featured" and "getty" for fake.
- **Error by length band.** Accuracy is reported per word-count band (under 50 words 0.9960, 50–200 0.9981, 200–500 0.9931, over 500 0.9938) instead of one global number, checking that short articles — where style signals are thinnest — are not the failure point. They are not: the worst band is still 0.9931.
- **Duplicate-text cleaning.** 5,793 rows are dropped as duplicate texts before the split (44,898 → 39,105), so the test set cannot contain near-copies of training articles that would flatter the score. Exact duplicate rows in the raw file number only 209; the larger drop is duplicate article texts.
- **Two baselines, not one.** The majority-class dummy (0.542 after cleaning) and the full model table are both shown, so the 0.9944 is read against a 0.523 raw majority and a 0.9375 Naive Bayes floor.

## 5. Methodology

1. **Load** `Fake.csv` and `True.csv` (combined 44,898 rows × 5 columns): title, text, subject, date, label (0 = fake, 1 = real).
2. **Explore**: dtypes, missing values (0 in every column), exact duplicate rows (209, 0.47%), unique titles (38,729) and texts (38,646), subjects (8 values, top politicsNews 11,272), class balance (fake 23,481 / 52.3%, real 21,417 / 47.7%), word-count and character-count means by class (fake 429.02 words, real 394.81), and the link indicator (has_http).
3. **Clean**: drop duplicate article texts — rows before cleaning 44,898, after cleaning 39,105; labels after cleaning real 21,197, fake 17,908; missing values after cleaning 0; duplicate texts after cleaning 0.
4. **Split**: stratified 80/20 split, `random_state=0`: train 31,284 articles, test 7,821 articles; fake share 0.4579 in train, 0.4580 in test.
5. **Vectorise**: TF-IDF on article text, `max_features=20000`, English stop words removed; vocabulary size of the fitted vectoriser is 20,000. The same vectoriser is fitted inside each pipeline on training text only.
6. **Train** five models, all with `random_state=0` where applicable: MultinomialNB; Logistic Regression; Logistic Regression with C=10; Linear SVC; SGD with log loss.
7. **Validate** with 3-fold stratified cross-validation — run for MultinomialNB (folds 0.9378, 0.9345, 0.9415; mean 0.9379, std 0.0029) and Logistic Regression (folds 0.9820, 0.9817, 0.9840; mean 0.9825, std 0.0010). The best model (Linear SVC) has no cross-validation score; that gap is flagged in Section 8.
8. **Evaluate** on the 7,821 held-out test articles: accuracy, macro precision, recall, F1 and ROC-AUC per model, classification report and confusion matrix for the best model, Logistic Regression coefficient audit (top 15 words each direction), train-vs-test accuracy gap for the best model, majority-class dummy baseline, error rate by word-count band, and per-class results. All metrics are saved to `results_summary.csv`.

## 6. Dataset

Two files of news articles: fake articles and real articles, labelled 0 and 1 and concatenated. The files are **not** shipped in the repository; the notebook loads the local files `Fake.csv` and `True.csv` placed beside it.

| Item | Value |
|---|---|
| Files | `Fake.csv` + `True.csv` (44,898 rows × 5 columns combined) |
| Fake articles | 23,481 (52.3%) |
| Real articles | 21,417 (47.7%) |
| Columns | title, text, subject, date, label |
| Subjects | 8 (top: politicsNews, 11,272) |
| Dates | 2,397 distinct values |
| Missing values | 0 |
| Exact duplicate rows (raw) | 209 (0.47%) |
| Rows after cleaning | 39,105 (real 21,197, fake 17,908) |
| Majority-class baseline accuracy (raw) | 0.523 |
| Train / test articles | 31,284 / 7,821 |

Fake articles are longer on average (429.02 words, 2,578.70 characters) than real ones (394.81 words, 2,444.36 characters). Articles under 50 words number 1,288 and are 90.3% fake; articles over 1,000 words number 1,162 and are 51.03% fake. The link indicator is the sharpest single signal in the file: 85.5% of fake articles contain no link against 6.3% of real ones, and of the articles that do contain a link, 99.96% are real.

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the decimals shown.

### Model comparison (test set, n = 7,821)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (3-fold) |
|---|---|---|---|---|---|---|
| Linear SVC | 0.9944 | 0.9945 | 0.9941 | 0.9943 | 0.9996 | — |
| Logistic Regression C=10 | 0.9923 | 0.9926 | 0.9920 | 0.9923 | 0.9996 | — |
| Logistic Regression | 0.9876 | 0.9880 | 0.9871 | 0.9875 | 0.9992 | 0.9825 |
| SGD Log Loss | 0.9813 | 0.9821 | 0.9804 | 0.9812 | 0.9984 | — |
| MultinomialNB | 0.9375 | 0.9370 | 0.9371 | 0.9370 | 0.9843 | 0.9379 |

Best model by test accuracy: **Linear SVC (0.9944)**. The majority-class dummy scores 0.542 after cleaning, so the models are doing real work — but the gap between Naive Bayes (0.9375) and the linear models (0.98–0.99) is the TF-IDF vocabulary doing its job on style markers, not necessarily on truth.

![Test accuracy by model](figures/model-comparison.png)

### Classification report — Linear SVC, test set (n = 7,821)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| fake (0) | 0.9964 | 0.9913 | 0.9938 | 3,582 |
| real (1) | 0.9927 | 0.9969 | 0.9948 | 4,239 |
| **Accuracy** | | | **0.9944** | **7,821** |
| Macro avg | 0.9945 | 0.9941 | 0.9943 | 7,821 |
| Weighted avg | 0.9944 | 0.9944 | 0.9944 | 7,821 |

Confusion matrix (rows true, columns predicted): fake correctly identified 3,551, fake misclassified as real 31; real misclassified as fake 13, real correctly identified 4,226. Total correct 7,777 of 7,821 — 44 errors.

![Confusion matrix, Linear SVC](figures/confusion-matrix.png)

### Words pushing the decision (Logistic Regression coefficients)

| Words pushing towards real | Coefficient | Words pushing towards fake | Coefficient |
|---|---|---|---|
| reuters | 22.092 | video | −9.627 |
| said | 18.301 | just | −7.373 |
| washington | 6.779 | image | −6.622 |
| wednesday | 5.359 | featured | −6.403 |
| tuesday | 5.119 | gop | −6.128 |
| thursday | 4.852 | read | −5.704 |
| republican | 4.811 | hillary | −5.292 |
| friday | 4.253 | watch | −4.807 |

"reuters" outweighs every other word by more than three to one. Weekday names and "said" are newsroom style, not content. The fake side is dominated by engagement bait ("video", "watch", "image", "featured", "getty", "pic") and one politician's name ("hillary" −5.292, "gop" −6.128). This is the table that qualifies the 0.9944: the model separates the two files' house styles superbly, and its behaviour on text from a third source is untested.

![Words pushing towards real vs fake, Logistic Regression coefficients](figures/word-coefficients.png)

### Accuracy by word-count band (test set)

| Band | Accuracy |
|---|---|
| under 50 words | 0.9960 |
| 50–200 words | 0.9981 |
| 200–500 words | 0.9931 |
| over 500 words | 0.9938 |

No band drops below 0.9931 — the model is not failing on short articles, where style signals are thinnest.

![Accuracy by word-count band](figures/accuracy-by-word-count-band.png)

## 8. Validation

- **Cross-validation:** 3-fold CV was run for MultinomialNB (mean 0.9379, std 0.0029; test 0.9375) and Logistic Regression (mean 0.9825, std 0.0010; test 0.9876). CV and test agree within 0.006 for both, so those test scores are not lucky splits. **Flag for the final sweep: the best model (Linear SVC, 0.9944) has no cross-validation score**, and neither do Logistic Regression C=10 or SGD Log Loss. The headline 0.9944 rests on a single 7,821-article test set.
- **Train/test gap:** Linear SVC train accuracy (sample) 1.0, test 0.9944, gap 0.0056. The notebook's verdict is "fit looks balanced". The small gap is reassuring, but a training-sample accuracy of 1.0 on 20,000 TF-IDF features is expected for a linear model and does not prove generalisation to new outlets.
- **Overfit / underfit verdict:** no overfitting by the train–test gap (0.0056), and no underfitting — even the weakest model (Naive Bayes, 0.9375) beats the 0.542 dummy by a wide margin. The risk is not overfitting to the training rows; it is overfitting to the two sources' styles, which the train–test split cannot detect because both files come from the same sources.
- **Honest reading of 0.9944:** the score is real on this test set, and its limits are the outlet fingerprints in Section 7. The model has never been tested on real news from an outlet absent from training, or on fake news written in a real outlet's style. Until that test exists, 0.9944 is a statement about separating these two files, not about detecting fake news in the wild.
- **Data quality:** 0 missing values; 209 exact duplicate rows in the raw file; 5,793 duplicate texts removed in cleaning; duplicate texts after cleaning 0.

## 9. Final prediction demo

The last notebook cell runs the best model (Linear SVC, test accuracy 0.9944) live on the first three held-out test articles, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | 0 (fake) | 0 (fake) | CORRECT |
| 2 | 1 (real) | 0 (fake) | WRONG |
| 3 | 0 (fake) | 0 (fake) | CORRECT |

**Correct: 2 / 3.** The one miss is a fake article the model called real — the error direction that matters most for a fake-news detector.

## 10. Future plan

1. **Cross-validate the best model:** run 3-fold CV for Linear SVC and Logistic Regression C=10 — the headline 0.9944 currently has no CV behind it.
2. **Strip the outlet fingerprints:** remove source-indicative tokens (outlet names, bylines, weekday/date artefacts, link markers) and re-measure; the drop in accuracy is the honest measure of how much of the 0.9944 was style.
3. **Test on a third source:** evaluate on real and fake articles from outlets absent from both training files, which is the only test that measures fake-news detection rather than source recognition.
4. **Adversarial style test:** rewrite fake articles in Reuters style (and real articles in tabloid style) and check whether the model's verdicts flip with the style.
5. **Add content features:** named-entity consistency, quote sourcing, numeric-claim density — signals about the article's claims rather than its packaging.
6. **Calibrate and threshold:** the SVC decision function is not a probability; calibrate it and pick an operating point from the cost of a missed fake article versus a falsely flagged real one.

## 11. References

- Fake news article files — `Fake.csv` (23,481 articles) and `True.csv` (21,417 articles): title, text, subject, date, label. The files are **not** shipped in the repository; the notebook loads the local files. (Data provenance; no external notebook or author is referenced here.)
- Scikit-learn — TfidfVectorizer, MultinomialNB, LogisticRegression, LinearSVC, SGDClassifier, StratifiedKFold cross-validation, classification metrics.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `37-fake-news-98-98-github.ipynb` — 32 code cells, all executed with stored outputs (execution counts 1–32, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the two CSV files.
- **Files needed in the same folder:** `Fake.csv` and `True.csv` (44,898 rows combined). The notebook loads local files only — no download step and no external data path. The data files are not shipped in the repository; place them beside the notebook before running.
- **Environment:** Python 3.12 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Random seeds are fixed (`random_state=0`) for the split and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 80/20 split, `random_state=0`; train 31,284 articles, test 7,821 articles. Duplicate article texts are dropped before the split (44,898 → 39,105 rows). TF-IDF: `max_features=20000`, English stop words removed.
- **Expected outputs:** Linear SVC test accuracy 0.9944 (macro F1 0.9943); Logistic Regression C=10 test 0.9923; Logistic Regression CV 0.9825; final demo 2/3 CORRECT.
- **Figures:** the notebook was executed with the Matplotlib Agg backend, so its `plt.show()` calls stored no image outputs. The four figures in `figures/` were therefore plotted afterwards from the notebook's stored numeric outputs and `results_summary.csv` (test accuracy by model from the five test scores; confusion matrix from the stored [[3551, 31], [13, 4226]]; word coefficients from the stored Logistic Regression values; accuracy by word-count band from the stored band values). No number in any figure differs from the stored outputs.
