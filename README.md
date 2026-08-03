# Alzheimer's Detection via Handwriting Analysis

Can the way someone writes on paper help flag early signs of Alzheimer's? This project trains and compares three classifiers on handwriting biomechanics data (pressure, speed, acceleration, and similar measurements captured while people wrote and drew on a digital tablet) to distinguish Alzheimer's patients from healthy controls.

## Dataset

Data comes from [DARWIN](https://doi.org/10.24432/C55D0K) (Diagnosis AlzheimeR WIth haNdwriting), collected by Dr. Francesco Fontanella and colleagues. 174 participants (89 Alzheimer's patients, 85 healthy controls) each completed 25 handwriting and drawing tasks, and 18 biomechanical measurements were recorded per task — things like time in the air vs. on paper, pressure, and generalized mean relative tremor (GMRT). A column like `air_time15` is the `air_time` measurement recorded during task 15, not a distinct variable.

The dataset isn't included in this repo (see [How to Run](#how-to-run)); it's available directly from the UCI Machine Learning Repository.

> Fontanella, F. (2022). DARWIN [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55D0K

## Methodology

`DARWIN_modeling.ipynb` covers:

1. **Feature selection** — with 450 highly correlated features (many are the same measurement across similar tasks) and only 174 participants, the raw feature set is far too wide. Features with pairwise correlation above 0.9 are dropped to reduce redundancy, computed only on the training split so no test-set information leaks into feature selection.
2. **Scaling + PCA** — standardized and reduced to 25 principal components (fit on training data only, then applied to the test set), retaining about 60% of the original variance.
3. **Model training** — K-Nearest Neighbors, Random Forest, and Logistic Regression, each evaluated on a held-out test split and with 5-fold stratified cross-validation.
4. **Interpretability** — a separate Random Forest trained on the pre-PCA features (rather than PCA components) to identify which actual handwriting measurements are most predictive.

## Results

With only 174 participants, a single 80/20 test split leaves ~35 test samples — small enough that results shift noticeably depending on which rows land in the test set. Cross-validation gives a steadier read on how each model actually performs:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 85.6% ± 8.1% | 87.8% ± 9.7% | 84.3% ± 9.5% | 85.5% ± 7.8% |
| Logistic Regression | 84.8% ± 9.3% | 88.6% ± 9.1% | 80.2% ± 11.5% | 84.1% ± 10.3% |
| KNN (k=17) | 69.0% ± 7.7% | 100% ± 0.0% | 39.5% ± 14.2% | 55.2% ± 14.0% |

Random Forest and Logistic Regression land in a similar, solid range and are reasonably consistent across folds. KNN looks deceptively good on precision (it's never wrong when it predicts "Alzheimer's" but it only catches about 40% of actual patients). In a screening context, that recall number is the one that matters, and it's the main reason accuracy or precision alone isn't a good enough measurement tool for a medical classifier.

The most predictive handwriting measurements (aggregated across the 25 tasks) were **air time, pressure variation, paper time, mean pressure, and number of pen-lifts** — broadly consistent with clinical literature linking Alzheimer's to more hesitant, less fluid pen movement.

## Tech Stack

- Python
- scikit-learn
- pandas / NumPy
- seaborn / Matplotlib
- Graphviz (decision tree visualization)

## How to Run

1. Clone the repo
   ```bash
   git clone https://github.com/lorraineqmiller/handwriting-alzheimers-detection.git
   cd handwriting-alzheimers-detection
   ```
2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```
   Tree visualization also needs the Graphviz system binary (not just the Python package) — `brew install graphviz` on macOS, or `apt install graphviz` on Ubuntu.
3. Download `DARWIN.csv` from the [UCI dataset page](https://doi.org/10.24432/C55D0K) and place it in this directory.
4. Run `jupyter notebook DARWIN_modeling.ipynb`.

## Project Structure

```
handwriting-alzheimers-detection/
├── DARWIN_modeling.ipynb   # full pipeline: preprocessing, models, evaluation
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT — see [LICENSE](LICENSE). The DARWIN dataset itself is governed by its own UCI Machine Learning Repository terms, separate from this repo's code license.
