# Task 3: Fashion-MNIST (Image Classification)

**Goal:** classify a 28×28 grayscale image into one of 10 clothing categories.

## Dataset

Fashion-MNIST: 60,000 training and 10,000 test images, downloaded automatically by Keras.

Classes: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

## Files

| File | Purpose |
|------|---------|
| `fashion_mnist.ipynb` | Data exploration, creates `test_image.png` |
| `models.ipynb` | Trains ANN, CNN and SVM, base and tuned |
| `results.ipynb` | Comparison charts and conclusion |
| `best_svm_model.pkl` | Tuned SVM, used by the app (about 120 MB) |
| `model_comparison.csv` | Test accuracy of each model |
| `App.py` | Streamlit app for this task only |
| `test_image.png` | Sample image for the app |

## Preprocessing

Pixels are divided by 255. Images are flattened to 784 values for ANN and SVM, and kept as 28×28×1 for CNN.

## Results

| Model | Change when tuned | Test accuracy |
|-------|-------------------|---------------|
| **CNN** | | **90.22%** |
| SVM (tuned) | `C=10`, RBF kernel | 90.02% |
| CNN (tuned) | 64 filters instead of 32 | 89.30% |
| SVM | | 88.28% |
| ANN | | 87.30% |
| ANN (tuned) | 256 units instead of 128 | 86.90% |

The CNN scored highest in this run. The app uses the tuned SVM, which is very close. Neural network accuracy changes slightly between runs.

## Run the app

Run it from inside this folder, because the model path is relative:

```bash
streamlit run App.py
```

The app expects a light item on a black background, like the training data. A normal photo with a white background will likely be misclassified.
