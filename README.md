> **Note:** This project is actively being developed and tuned.

# Alzheimer's Detection via Handwriting Analysis

This project applies machine learning to classify Alzheimer's patients vs. healthy controls using handwriting biomechanics data (including pressure, speed, and acceleration measurements) collected during writing tasks from Dr. Francesco Fontanella's DARWIN dataset.

## Dataset

Data is sourced from the DARWIN (Diagnosis AlzheimeR WIth haNdwriting) dataset, collected by Dr. Francesco Fontanella et al. Features include 18 unique handwriting biomechanics measurements such as speed, pressure, acceleration, and spatial extension from 174 participants.

Fontanella, F. (2022). DARWIN [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55D0K.

## Notebooks

`alzheimers_eda.ipynb` - Exploratory data analysis including feature distributions and comparisons between classes
`alzheimers_modeling.ipynb` - Data preprocessing, dimensionality reduction (PCA), model training, hyperparameter tuning, and evaluation

## Results

Three classification models were trained and compared:

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| Random Forest (tuned) | 88.6% | 83.3% | 88.2% | 85.7% |
| Logistic Regression | 85.7% | 87.5% | 82.4% | 84.9% |
| KNN (k=17) | 71.4% | 88.9% | 47.1% | 61.5% |

Random Forest achieved the highest accuracy. KNN's low recall, correctly identifying only 47% of Alzheimer's patients, highlights why accuracy alone is insufficient for medical classification tasks.

## Tech Stack

- Python
- scikit-learn
- pandas
- seaborn
- Matplotlib

## How to Run

1. Clone the repo
```bash
git clone https://github.com/yourusername/handwriting-alzheimers-detection
```
2. Install dependencies
```bash
pip install scikit-learn pandas seaborn matplotlib graphviz jupyter
```
3. Add the DARWIN dataset CSV to the project directory
4. Run notebooks!
