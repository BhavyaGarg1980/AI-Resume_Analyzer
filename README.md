# AI Resume Analyzer with ATS Scoring & Job Matching

An NLP and Machine Learning pipeline for resume classification, ATS compatibility scoring, skill gap analysis, and job role recommendations, built and evaluated in Google Colab.

## Project Roadmap

1. **Resume Upload & Text Extraction** — Supports custom text inputs and `.txt` / `.pdf` resume uploads (via `pypdf`).
2. **Text Preprocessing** — Lowercasing, URL/HTML/email/symbol removal, regex cleaning, NLTK tokenization, stopword removal, and short-token filtering across `2,482` deduplicated resumes (`24` job categories).
3. **Feature Extraction (TF-IDF)** — Unigram and bigram (`ngram_range=(1, 2)`) `TfidfVectorizer` (`max_features=1500`) producing a `(2482, 1500)` feature matrix.
4. **Similarity Matching (Cosine Similarity)** — Computes semantic similarity between cleaned resume text and target job descriptions.
5. **ATS Compatibility Scoring** — Calculates a transparent **0–100%** score combining Cosine Similarity (`50%`), Skill Overlap (`35%`), and Keyword Overlap (`15%`), plus a role-adaptive scoring variant for **Technical** (`50%` skills / `35%` similarity / `15%` keywords) vs. **Managerial** (`50%` similarity / `25%` skills / `25%` keywords) roles.
6. **Job Role Recommendation & Skill Gap Analysis** — Ranks candidate roles by similarity and ATS score while listing matched and missing skills against a defined skill taxonomy.
7. **Supervised & Unsupervised Evaluation** — Stratified `80/20` train-test split (`1,985` train / `497` test), `5`-fold stratified cross-validation, `GridSearchCV` tuning for Logistic Regression, and K-Means clustering (`K=5`) with 2D PCA visualization and elbow analysis.
8. **Interactive Demo & Upload Workflow** — Live custom test case and file-upload evaluation pipeline.

## Model & Evaluation Highlights

- **Stratified Test Set (`497` samples across `24` categories):**
  - **Random Forest** (`n_estimators=100`): **69.22%** accuracy, **70.16%** weighted precision, **66.97%** weighted F1-score (**69.98% ± 1.23%** mean accuracy in 5-fold stratified CV).
  - **Logistic Regression** (`max_iter=1000`): **66.00%** accuracy, **64.21%** weighted F1-score (**66.72% ± 0.99%** 5-fold CV; **67.51%** best 3-fold CV score with tuned `C=10.0`).
  - **Multinomial Naive Bayes** (`alpha=0.1`): **59.76%** accuracy, **57.49%** weighted F1-score.
  - **K-Nearest Neighbors** (`n_neighbors=5`): **54.73%** accuracy, **54.17%** weighted F1-score (**54.11% ± 1.78%** 5-fold CV).
- **Clustering (`K=5`):** Silhouette score of **0.0335** on high-dimensional TF-IDF features, surfacing broad domain themes (engineering/construction, customer/sales/service, marketing/media/business, accounting/finance/tax, and location/education terms).

## Tech Stack

- **Python** (`pandas`, `numpy`, `re`, `io`)
- **NLP:** `nltk` (`stopwords`, `word_tokenize`)
- **Machine Learning & Metrics:** `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`, `train_test_split`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`, `LogisticRegression`, `RandomForestClassifier`, `KNeighborsClassifier`, `MultinomialNB`, `KMeans`, `PCA`, classification & clustering metrics)
- **Visualization & PDF Parsing:** `matplotlib`, `seaborn`, `pypdf`
- **Dataset Access:** `kagglehub` (`snehaanbhawal/resume-dataset`)

## How to Run

1. Open [AI-Resume_Analyzer.ipynb](https://colab.research.google.com/drive/1boRMUN7f9TVvxkWmATNa4c8NS8CBQcGu#scrollTo=OnrFNRfxs0Z2) in Google Colab (or download and run it in Jupyter).
2. Run the setup cell to download `snehaanbhawal/resume-dataset` (`Resume/Resume.csv`) via `kagglehub` and download the required NLTK resources (`stopwords`, `punkt`, `punkt_tab`).
3. Execute the pipeline cells sequentially to inspect category distributions, train/evaluate classifiers, run K-Means/PCA clustering, test custom text, or upload a `.pdf` / `.txt` resume.

## Repository Structure

- [AI_Resume_Analyzer.ipynb](https://github.com/BhavyaGarg1980/AI-Resume_Analyzer/blob/main/AI_Resume_Analyzer.ipynb) — End-to-end Colab notebook containing data cleaning, TF-IDF vectorization, ATS scoring, job matching, skill gap analysis, classification, and clustering.
- [README.md](https://github.com/BhavyaGarg1980/AI-Resume_Analyzer/blob/main/README.md) — Project overview, roadmap, results summary, and usage instructions.
