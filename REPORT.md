# Fake News Detection with TF-IDF and Classic ML
## Complete Report
**Notebook:** `fake-news-98-98.ipynb` (42 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 0
**What this run does:** the baseline's TF-IDF + MultinomialNB pipeline is verified as-is — same TF-IDF settings (English stop words, max 15,000 features), same 80/20 split (seed 0), same MultinomialNB. Two changes: the TF-IDF vectoriser is fitted on the training set only (the baseline fits it on the full data before the split), and a Logistic Regression model is added alongside Naive Bayes, because it is the stronger classic model on this data. The LSTM/deep-learning part is not run — there is no GPU here — and the notebook says so. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. TF-IDF is kept sparse (the baseline's `.toarray()` call would need several GB of memory for 44,898 documents × 15,000 features).
**No-markdown rebuild (2 December 2026, user rule):** the notebook is 42 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the best verified test accuracy is 0.9883 (Logistic Regression, n=8,980).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Fake news classification — 44,898 articles: 23,481 fake, 21,417 real |
| Models | TF-IDF (English stop words, max 15,000 features) + MultinomialNB (as in the baseline) and Logistic Regression (added) |
| Split | 80/20, seed 0 → train 35,918, test 8,980 |
| Preprocessing | Title + text joined into one `news` field; `date` column dropped; labels encoded fake=0, real=1; TF-IDF fitted on the training set only |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Local copy in this repo | `data/Fake.csv` (23,481 rows, 60 MB) and `data/True.csv` (21,417 rows, 52 MB) |
| Rows | **44,898** |
| Columns | **4** — `title`, `text`, `subject`, `date` |
| Target | `label`: **fake (23,481, 52.27%)**, **real (21,417, 47.73%)** — mapped from the original `subject` values |
| Duplicated rows | 209 exact duplicate rows; 6,169 duplicated titles and 6,252 duplicated texts (many articles repeat; kept as-is) |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, seed 0 → train **35,918**, test **8,980** (test: 4,694 fake, 4,286 real) |
### Subjects
Real articles come from two subjects: politicsNews (11,272) and worldnews (10,145). Fake articles come from six: News (9,050), politics (6,841), left-news (4,459), Government News (1,570), US_News (783), Middle-east (778). Note the subject itself is a strong hint — no real article has subject News/politics/left-news and no fake article has subject politicsNews/worldnews — which is why the subject column is not used as a model feature.
### Text lengths
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`): fake articles average 423 words (median 363) and 2,547 characters; real articles average 386 words (median 359) and 2,383 characters. Fake titles average 14.7 words, real titles 10.0 words — fake titles are markedly longer. 2,221 articles are under 50 words and 1,537 are over 1,000 words.
### Dates
Dates come in mixed formats. Real dates all parse (2016: 4,716; 2017: 16,701). Of the fake dates, 11,613 of 23,481 do not parse with the default parser (mostly DD-Mon-YY like "19-Feb-18"); the parsed fake dates are 2015: 338, 2016: 7,077, 2017: 4,453. The by-year chart therefore covers the parsed rows only.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data, so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shapes and columns | Shapes, columns, dtypes | True 21,417 × 4; Fake 23,481 × 4 |
| 2 | First 5 rows of each file | `head(5)` | Real political/world news; fake mixed subjects |
| 3 | Last 5 rows of each file | `tail(5)` | Nothing unusual at the end of either file |
| 4 | Subject counts | Value counts per file | Real: politicsNews 11,272, worldnews 10,145; Fake: News 9,050, politics 6,841, left-news 4,459 |
| 5 | Target balance | Counts, % and pie chart | 23,481 fake (52.3%) vs 21,417 real (47.7%) |
| 6 | Missing values | Literal NaNs per column | 0 missing in every column |
| 7 | Duplicates | Duplicated rows, titles, texts | 209 duplicate rows; 6,169 duplicate titles; 6,252 duplicate texts |
| 8 | Text and title lengths | Distributions by label | Fake text mean 2,547 chars vs real 2,383; fake title mean 94 chars vs real 65 |
| 9 | Word counts | Distributions by label | Fake mean 423 words vs real 386; fake max 8,135 words |
| 10 | Title word counts | Distributions by label | Fake titles mean 14.7 words vs real 10.0 |
| 11 | Top words in text | Top 20 words per label | "the" 544,568 (fake) vs 482,469 (real); "trump" 79,939 (fake) vs 54,702 (real) |
| 12 | Articles by year | Counts per year and label | Real: 2016 4,716, 2017 16,701; fake dates partly unparseable (see Section 2) |
| 13 | Articles by original subject | Bar chart | Subject is almost a label by itself (see Section 2) |
| 14 | Combined text column | Title + text joined | Mean combined length 2,473 characters |
| 15 | Text length quantiles | Quantiles by label | Medians nearly equal (fake 2,166 vs real 2,222 chars); fake 99th percentile 11,827 vs real 7,098 |
| 16 | Length extremes | Articles under 50 / over 1,000 words | 2,221 under 50 words; 1,537 over 1,000 words |
| 17 | Articles containing "http" | Share by label | 14.1% of fake articles contain "http" vs 0.0% of real ones (1 article) |
| 18 | Punctuation counts | "!" and "?" per article | Fake: 0.72 "!" and 1.21 "?" per article; real: 0.06 and 0.10 |
| 19 | Uppercase ratio | Uppercase-letter share | Fake mean 0.057 vs real 0.052 |
| 20 | Digit ratio | Digit share | Fake mean 0.0072 vs real 0.0058 |
| 21 | Top title words | Top 20 title words per label | Fake titles: "trump" 9,339, "video" 8,477; real titles: "trump" 5,561, "says" 2,981 |
| 22 | Title length by label | Boxplot | Fake titles longer and more spread out (max 42 words vs 20) |
| 23 | Average word length | Distributions by label | Fake mean 4.57 letters vs real 4.96 — fake words are shorter |
| 24 | Unique-word ratio | Distributions by label | Fake mean 0.557 vs real 0.582 — fake text repeats words slightly more |
| 25 | Sentence counts | Distributions by label | Fake mean 22.8 sentences vs real 21.1 |
| 26 | Words per sentence | Distributions by label | Nearly identical: fake 19.5 vs real 19.7 |
| 27 | Reporting words | "said" / "according" share | "said" in 93.7% of real articles vs 54.4% of fake ones |
| 28 | Clickbait words in titles | "breaking" / "shocking" share | "breaking" in 3.9% of fake titles vs 0.04% of real titles |
| 29 | EDA feature correlations with label | Ranked table + chart | Title length correlates 0.58 with fake; "?" count 0.31; "!" count 0.23; average word length −0.30 |
| 30 | Final shuffled frame | Shape, label counts | 44,898 rows, shuffled with seed 0, `date` dropped |
**Main EDA conclusions:** fake and real articles look similar in length, but differ in style: fake titles are longer (14.7 vs 10.0 words) and far more likely to contain "breaking" (3.9% vs 0.04%) or "video"; fake text uses far more "!" and "?" (0.72/1.21 vs 0.06/0.10 per article), shorter words (4.57 vs 4.96 letters), and rarely quotes anyone ("said" in 54% vs 94% of real articles). 14.1% of fake articles contain "http" in the body against a single real article. The strongest single EDA signal is title length (correlation 0.58 with the fake label).
---
## 4. Models
| Step | Settings |
|---|---|
| Text field | `news` = title + " " + text; `date` dropped |
| Labels | `LabelEncoder`: fake = 0, real = 1 |
| Train / test split | 80/20, `random_state=0` → train 35,918, test 8,980 |
| Vectoriser | `TfidfVectorizer(stop_words="english", max_features=15000)` — **fitted on the training set only** (the baseline fits it on the full data before the split) |
| MultinomialNB | `MultinomialNB()` — the baseline model |
| Logistic Regression | `LogisticRegression(max_iter=1000)` — added classic model |
| LSTM part | Not run (no GPU here) |
| Preprocessing | None besides TF-IDF — no stemming, no stop-word removal beyond the vectoriser's English list |
---
## 5. Results accuracy
"Verified" column is what this project measured by running the code (test set n=8,980, seed 0). **The best verified test accuracy is 0.9883 (Logistic Regression, 8,875/8,980).** MultinomialNB, the baseline model, verifies at 0.9315. The majority-class dummy baseline is 0.5227.
| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.9883** | 0.9882 | 0.9884 | 0.9883 | 0.9988 |
| MultinomialNB | 0.9315 | 0.9315 | 0.9312 | 0.9313 | 0.9813 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, Logistic Regression (test set, n=8,980):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = fake | 0.9914 | 0.9862 | 0.9888 | 4,694 |
| 1 = real | 0.9849 | 0.9907 | 0.9878 | 4,286 |
Full table: `outputs/tables/classification_report.csv`.
Logistic Regression beats Naive Bayes by 5.7 points on this data (0.9883 vs 0.9315) — the linear model uses the TF-IDF weights jointly, while Naive Bayes treats every word independently. Both models are well balanced across the two classes.
---
## 6. Model validation
### 6.1 5-fold cross-validation (MultinomialNB, on the training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=0)`, `cross_val_score` on the training set (n=35,918). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.9361 | 0.9388 | 0.9360 | 0.9382 | 0.9280 |
**Mean 0.9354, std 0.0039.** The CV mean matches the NB test accuracy (0.9315) closely, so the NB number is stable across splits.
### 6.2 Confusion matrix (Logistic Regression, test set, n=8,980; rows = true, columns = predicted)
| | Predicted fake (0) | Predicted real (1) |
|---|---|---|
| **True fake (0)** | **4,629** | 65 |
| **True real (1)** | 40 | **4,246** |
Chart: `outputs/figures/confusion_matrix.png`.
Only 105 of 8,980 articles are misclassified: 65 fake articles called real and 40 real articles called fake. Errors are nearly symmetric.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Logistic Regression | **0.9988** |
| MultinomialNB | 0.9813 |
Chart: `outputs/figures/roc_curve.png`. Both models rank articles well above chance (0.5); Logistic Regression's curve is near the top-left corner across the whole range.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average precision/recall/F1 for Logistic Regression are 0.9882/0.9884/0.9883; weighted average is 0.9883.
### 6.5 Most indicative words (MultinomialNB log-odds)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Most indicative of FAKE | Log-odds | Most indicative of REAL | Log-odds |
|---|---|---|---|
| myanmar | 4.707 | pic | −5.028 |
| rohingya | 4.428 | https | −4.923 |
| reuters | 4.329 | getty | −4.672 |
| catalan | 4.098 | 21wire | −4.273 |
| mugabe | 3.877 | featured | −4.107 |
The fake-indicative words are mostly 2017 news topics (Myanmar/Rohingya, Catalonia, Mugabe) — the model is partly keying on which stories were covered by unreliable outlets in 2017, not on timeless fake-news style. That is a dataset artefact, not a general fake-news detector (see Limitations).
### 6.6 Learning curve (MultinomialNB, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training accuracy | Validation accuracy |
|---|---|---|
| 4,789 | 0.9511 | 0.9338 |
| 11,174 | 0.9449 | 0.9342 |
| 17,559 | 0.9420 | 0.9345 |
| 23,945 | 0.9412 | 0.9350 |
Validation accuracy is flat (0.9338 → 0.9350) as data grows — Naive Bayes has already learned what it can from this representation, and more data of the same kind would not help it.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (120 dpi); tables are CSV.
### Figures — `outputs/figures/` (27 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Label pie chart (23,481 fake vs 21,417 real) |
| `eda08_length_histograms.png` | Text and title length histograms by label |
| `eda09_word_count.png` | Word count per article by label |
| `eda10_title_words.png` | Words per title by label |
| `eda11_top_words.png` | Top 20 words in text, per label |
| `eda12_by_year.png` | Articles per year by label |
| `eda13_subjects.png` | Articles by original subject |
| `eda15_text_length_box.png` | Text length boxplot by label |
| `eda16_length_bands.png` | Articles by length band |
| `eda17_http.png` | Share of articles containing "http" |
| `eda18_punctuation.png` | "!" and "?" counts by label |
| `eda19_uppercase.png` | Uppercase-letter ratio by label |
| `eda20_digits.png` | Digit ratio by label |
| `eda21_top_title_words.png` | Top 20 title words, per label |
| `eda22_title_len_box.png` | Title length boxplot by label |
| `eda23_avg_word_len.png` | Average word length by label |
| `eda24_unique_words.png` | Unique-word ratio by label |
| `eda25_sentences.png` | Sentence count by label |
| `eda26_words_per_sentence.png` | Words per sentence by label |
| `eda27_reporting_words.png` | Share of articles with "said" / "according" |
| `eda28_clickbait.png` | Share of titles with "breaking" / "shocking" |
| `eda29_feature_corr.png` | Correlation of EDA text features with fake label |
| `eda30_final_counts.png` | Final label counts (shuffled) |
| `confusion_matrix.png` | Confusion matrix, Logistic Regression (test set, n=8,980) |
| `feature_importance.png` | Most indicative words (Naive Bayes log-odds) |
| `roc_curve.png` | ROC curves, both models |
| `learning_curve.png` | Learning curve, MultinomialNB (accuracy) |
### Tables — `outputs/tables/` (35 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Text/title length statistics by label |
| `target_distribution.csv` | Label counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs per column |
| `eda01_dtypes.csv` | Column data types |
| `eda07_duplicates.csv` | Duplicated rows, titles, texts |
| `eda09_word_count_by_label.csv` | Word-count statistics by label |
| `eda10_title_word_count.csv` | Title word-count statistics by label |
| `eda11_top_words_real.csv` / `eda11_top_words_fake.csv` | Top 20 words in text, per label |
| `eda12_articles_by_year.csv` | Articles per year by label |
| `eda13_subject_counts.csv` | Articles by original subject |
| `eda15_text_length_quantiles.csv` | Text-length quantiles by label |
| `eda16_length_extremes.csv` | Articles under 50 / over 1,000 words |
| `eda17_contains_http.csv` | Articles containing "http", by label |
| `eda18_punctuation.csv` | Mean "!" and "?" counts by label |
| `eda19_uppercase_ratio.csv` | Uppercase-ratio statistics by label |
| `eda20_digit_ratio.csv` | Digit-ratio statistics by label |
| `eda21_top_title_words_real.csv` / `eda21_top_title_words_fake.csv` | Top 20 title words, per label |
| `eda23_avg_word_length.csv` | Average-word-length statistics by label |
| `eda24_unique_word_ratio.csv` | Unique-word-ratio statistics by label |
| `eda25_sentence_count.csv` | Sentence-count statistics by label |
| `eda26_words_per_sentence.csv` | Words-per-sentence statistics by label |
| `eda27_reporting_words.csv` | Share of articles with reporting words |
| `eda28_clickbait_words.csv` | Share of titles with clickbait words |
| `eda29_eda_feature_corr.csv` | Correlation of EDA text features with fake label |
| `eda30_final_label_counts.csv` | Final label counts |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — both models |
| `cv_table.csv` | 5-fold CV accuracy per fold (MultinomialNB, train set) |
| `classification_report.csv` | Precision, recall, F1 per class (Logistic Regression) |
| `feature_importance.csv` | Most indicative words (Naive Bayes log-odds) |
| `learning_curve.csv` | Training / validation accuracy by training-set size |
| `roc_auc.csv` | ROC-AUC per model |
| `confusion_matrix.csv` | Confusion matrix counts (Logistic Regression) |
| `dummy_baseline.csv` | Majority-class dummy accuracy |
### Other files in this folder
| File | Content |
|---|---|
| `fake-news-98-98.ipynb` | **The new notebook** — 42 code cells, 0 markdown cells, executed, no errors |
| `data/Fake.csv` | Fake articles (23,481 rows) |
| `data/True.csv` | Real articles (21,417 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Topic leakage.** The most indicative fake words (Myanmar, Rohingya, Catalan, Mugabe) are 2017 story topics, not fake-news style. The model partly learns which stories unreliable outlets covered in 2017, so accuracy would drop on news from other years or topics.
2. **Subject is almost the label.** Real articles come only from politicsNews/worldnews and fake articles only from the other six subjects, so the subject column alone nearly determines the label. It is not used as a feature, but the text still carries subject-specific style.
3. **Duplicated articles.** 6,252 texts repeat (6,169 titles repeat). Duplicates can sit on both sides of the train/test split and inflate the test accuracy slightly.
4. **Single 80/20 split.** All headline numbers come from one split (seed 0). The NB 5-fold CV mean (0.9354) agrees with its test accuracy (0.9315), which limits the split-luck concern.
5. **TF-IDF fitted on train only.** This differs from the baseline, which fits the vectoriser on the full data before the split; the train-only fit is the cleaner choice and is stated here.
6. **LSTM not run.** The deep-learning part is not verified here (no GPU); the verified numbers are for the two classic models only.
7. **English only, 2015–2017 only.** All articles are English news from 2015–2017. Results do not generalise to other languages, periods, or platforms without retraining.
8. **Not a fact-checker.** This is a learning / portfolio notebook. It classifies writing style and topic, not truth, and must not be used to label real articles as fake.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 37-fake-news-98-98
# 2. Use the project Python environment (pandas, scikit-learn, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
fake-news-98-98.ipynb \
--output fake-news-98-98.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads `data/Fake.csv` and `data/True.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is about 20 minutes on a shared VM (the text-feature EDA cells and the Logistic Regression fit are the slowest parts).
---
