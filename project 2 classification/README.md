# Task 2: Bank Term Deposit (Classification)

**Goal:** predict whether a client will subscribe to a term deposit (`y`: yes / no).

## Dataset

Bank Marketing (`bank-full.csv`): 45,211 records, 17 columns.
The classes are imbalanced: 39,922 “no” against 5,289 “yes” (about 11.7% positive).

## Files

| File | Purpose |
|------|---------|
| `classification.ipynb` | EDA, preprocessing, train/test split |
| `models.ipynb` | Trains six models, tunes Random Forest, saves it |
| `results.ipynb` | Metric comparison and charts |
| `bank+marketing/` | Raw data |
| `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` | Prepared splits |
| `classification_results.csv` | Test predictions of the six base models |
| `model_comparison.csv` | Metrics of all models |
| `best_model.pkl` | Tuned Random Forest, used by the app |

Run the notebooks in this order: `classification` → `models` → `results`.

## Preprocessing

- Dropped `duration`: the call length is only known after the call, so it would leak the answer.
- One-hot encoded the categorical columns (`drop_first=True`), giving 41 features.
- Stratified 80/20 split (`random_state=42`): 36,168 train, 9,043 test.
- Scaled features for Logistic Regression, KNN and SVM.

## Results

| Model | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Naive Bayes | 85.12% | 38.04% | **43.29%** | **0.405** |
| KNN | 89.00% | 56.66% | 25.33% | 0.350 |
| Random Forest | 89.44% | 63.66% | 22.68% | 0.334 |
| Random Forest (tuned) | **89.51%** | 66.47% | 20.79% | 0.317 |
| Decision Tree | 83.03% | 29.74% | 33.08% | 0.313 |
| SVM | 89.42% | 65.07% | 20.61% | 0.313 |
| Logistic Regression | 89.35% | **66.67%** | 17.96% | 0.283 |

Tuning used `GridSearchCV` (3 folds, scored on F1). Best parameters: `n_estimators=100`, `max_depth=20`.

## How to read this

- Accuracy is misleading here: always answering “no” already gives about 88.3%.
- Naive Bayes has the best F1 and Recall.
- The saved model (tuned Random Forest) has high precision but finds only about 21% of real subscribers.

## Possible improvements

- Use `class_weight="balanced"` or oversampling (SMOTE, training data only).
- Lower the decision threshold to catch more subscribers.
