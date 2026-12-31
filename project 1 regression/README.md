# Task 1: Bike Sharing Demand (Regression)

**Goal:** predict the number of bikes rented in one hour from weather and calendar data.

## Dataset

Seoul Bike Sharing Demand: 8,760 hourly records, 14 columns, no missing values or duplicates.
Target: `Rented Bike Count`.

## Files

| File | Purpose |
|------|---------|
| `regression.ipynb` | EDA, preprocessing, train/test split |
| `models.ipynb` | Trains and evaluates six models |
| `results.ipynb` | Comparison charts and conclusion |
| `seoul+bike+sharing+demand/` | Raw data |
| `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` | Prepared splits |
| `model_results.csv` | Test predictions of every model |

Run the notebooks in this order: `regression` → `models` → `results`.

## Preprocessing

- Extracted `Month` and `Day` (day of week) from `Date`, then dropped `Date`.
- One-hot encoded the categorical columns (`drop_first=True`), giving 16 features.
- Split 80/20 **without shuffling** (7,008 train, 1,752 test), so the model is tested on the latest period.
- Scaled features for SVR and KNN only.

## Results

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| **Random Forest** | **218.84** | **317.73** | **0.732** |
| Gradient Boosting | 260.83 | 366.55 | 0.643 |
| Decision Tree | 253.03 | 374.84 | 0.626 |
| Linear Regression | 310.88 | 409.07 | 0.555 |
| KNN (k=5) | 350.57 | 486.70 | 0.370 |
| SVR | 424.71 | 566.93 | 0.146 |

**Conclusion:** Random Forest (100 trees) performed best on all three metrics.

## Notes and possible improvements

- Linear Regression and Gradient Boosting can predict negative counts; clipping at 0 would help.
- Hyperparameter tuning with `TimeSeriesSplit` has not been tried yet.
