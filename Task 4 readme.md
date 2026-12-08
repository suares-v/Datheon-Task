# NLP Sentiment Classification on Customer Reviews (TF-IDF + Naive Bayes)

A text classification pipeline that reads customer product or movie reviews, cleans and normalizes the text, converts it into TF-IDF features, and trains a **Multinomial Naive Bayes** classifier to predict whether a review is **positive** or **negative**.

**Stack:** Python · NLTK · scikit-learn · pandas · Jupyter

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Installation](#installation)
3. [Usage](#usage)
4. [Data Format](#data-format)
5. [Architecture](#architecture)
6. [Design Decisions](#design-decisions)
7. [Results and Limitations](#results-and-limitations)
8. [Extending the Project](#extending-the-project)
9. [Troubleshooting](#troubleshooting)

---

## Project Structure

```
.
├── sentiment_classifier.ipynb   # Main notebook: full pipeline, with saved outputs
├── sentiment_reviews.csv        # Sample dataset (10 reviews)
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

---

## Installation

### Prerequisites

- Python 3.9 or newer
- `pip`
- Internet access on first run (NLTK downloads its language data once)

### Steps

```bash
# 1. (Recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

### NLTK data

The first notebook cell downloads the required NLTK resources automatically:
`stopwords`, `wordnet`, `omw-1.4`, `punkt`, `punkt_tab`.

To download them manually instead:

```bash
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','omw-1.4','punkt','punkt_tab']]"
```

---

## Usage

```bash
jupyter notebook sentiment_classifier.ipynb
```

Then choose **Run All**. Keep `sentiment_reviews.csv` in the same folder as the notebook, since it is loaded by relative path.

To use your own data, change the filename in the "Load data" cell:

```python
df = pd.read_csv("your_reviews.csv")
```

To classify new text, edit the `new_reviews` list in the final cell. Each prediction prints a label and a confidence score.

---

## Data Format

A CSV file with these columns:

| Column        | Type | Description                                  |
|---------------|------|----------------------------------------------|
| `review_id`   | int  | Unique identifier (not used by the model)    |
| `review_text` | str  | Raw review text                              |
| `sentiment`   | str  | Label: `positive`, `negative`, or `neutral`  |

Only `review_text` and `sentiment` are required. Rows labeled `neutral` are excluded from training (see [Design Decisions](#design-decisions)).

---

## Architecture

### Pipeline overview

```mermaid
flowchart LR
    A[Raw CSV] --> B[Filter to positive / negative]
    B --> C[Preprocessing]
    C --> D[TF-IDF Vectorizer]
    D --> E[Multinomial Naive Bayes]
    E --> F[Evaluation: cross-validation]
    E --> G[Predictions on new reviews]

    subgraph C [Preprocessing]
        direction LR
        C1[Lowercase] --> C2[Remove punctuation and digits]
        C2 --> C3[Tokenize]
        C3 --> C4[Remove stopwords]
        C4 --> C5[Lemmatize]
    end
```

### Stage by stage

| Stage | Component | What it does |
|-------|-----------|--------------|
| 1. Ingest | `pandas.read_csv` | Loads the reviews and labels. |
| 2. Filter | boolean mask | Keeps only `positive` and `negative` rows for a binary task. |
| 3. Clean | `str.lower`, `re.sub` | Lowercases and replaces everything except letters and spaces. |
| 4. Tokenize | `nltk.word_tokenize` | Splits text into word tokens. |
| 5. Stopwords | `nltk.corpus.stopwords` | Removes common words ("the", "is", "and"), **except negations**. |
| 6. Lemmatize | `WordNetLemmatizer` | Reduces words to base form (verb pass first, then noun pass). |
| 7. Vectorize | `TfidfVectorizer` | Converts cleaned text to a sparse TF-IDF matrix (unigrams + bigrams, sublinear TF). |
| 8. Classify | `MultinomialNB` | Learns class-conditional term probabilities; `alpha=0.5` smoothing. |
| 9. Evaluate | `cross_val_predict` | Leave-one-out CV for small data; 5-fold stratified CV at 100+ rows. |
| 10. Inspect | `feature_log_prob_` | Ranks terms by how strongly they indicate each class. |

The vectorizer and classifier are wrapped in a single scikit-learn `Pipeline`. Cross-validation therefore fits TF-IDF only on each training fold, which prevents vocabulary and IDF statistics from leaking from the held-out review.

### Example transformation

```
RAW  : Terrible customer service and the item arrived completely damaged.
CLEAN: terrible customer service item arrive completely damage
```

---

## Design Decisions

- **Negations are kept.** NLTK's default stopword list contains "not", "no", "nor", and similar words. Removing them would make "not good" and "good" look identical, so they are excluded from the stopword set.
- **Verb-then-noun lemmatization.** WordNet's lemmatizer defaults to nouns, which leaves "arrived" and "stopped" unchanged. Trying the verb form first fixes this; the noun pass then handles plurals such as "cables".
- **Bigrams (`ngram_range=(1, 2)`).** Phrases like "stop work" or "highly recommend" carry more sentiment than their individual words.
- **Sublinear TF.** Uses `1 + log(tf)` so repeated words don't dominate a review.
- **Neutral reviews are dropped.** The sample data has one neutral example, which is too few to learn or evaluate. A 3-class model needs a meaningful number of neutral reviews.
- **Cross-validation instead of a train/test split.** With about 9 usable rows, a held-out test set would contain 1–2 reviews and give noisy, misleading scores.
- **Multinomial Naive Bayes** is a fast, strong baseline for sparse text features. It works with TF-IDF values even though it is formally defined on counts.

---

## Results and Limitations

The included `sentiment_reviews.csv` has only **10 reviews** (5 positive, 4 negative, 1 neutral). After dropping the neutral row, 9 remain.

- Leave-one-out cross-validation gives very low accuracy (about 11%). This reflects the **dataset size, not a code defect**: each held-out review shares almost no vocabulary with the other eight, so Naive Bayes has no evidence to work with.
- Predictions on new sentences are low-confidence (roughly 0.53–0.65).
- The metrics are useful only for confirming the pipeline runs correctly. They do **not** indicate real-world performance.

For meaningful evaluation, use at least a few hundred labeled reviews. Public options include the IMDB movie review dataset and Amazon product review datasets.

---

## Extending the Project

- **Larger dataset:** swap in a bigger CSV; the code switches to 5-fold stratified CV automatically at 100+ rows.
- **Three-class sentiment:** keep `neutral` rows by removing the filter in the "Load data" section, once enough neutral examples exist.
- **spaCy instead of NLTK:** replace `preprocess()` with a spaCy pipeline (`nlp(text)`, using `token.lemma_` and `token.is_stop`).
- **Hyperparameter tuning:** use `GridSearchCV` over `alpha`, `ngram_range`, `min_df`, and `max_features`.
- **Compare models:** try `LogisticRegression` or `LinearSVC` on the same TF-IDF features.
- **Persist the model:** save the fitted pipeline with `joblib.dump(model, "model.joblib")` for reuse.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `LookupError: Resource punkt_tab not found` | Run the NLTK download command in [Installation](#nltk-data). Newer NLTK versions require `punkt_tab`. |
| `FileNotFoundError: sentiment_reviews.csv` | Launch Jupyter from the folder that contains the CSV, or update the path in the load cell. |
| `ModuleNotFoundError` | Activate your virtual environment and re-run `pip install -r requirements.txt`. |
| NLTK download fails | Check your internet or proxy settings, or download the data manually on another machine. |
