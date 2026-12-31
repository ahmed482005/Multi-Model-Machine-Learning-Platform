# Multi-Model Machine Learning Platform

An integrated Machine Learning platform that brings together three different ML applications: **Regression, Classification, and Image Classification**. The project combines data preprocessing, model training, evaluation, and interactive predictions through a unified Streamlit interface.

## Project Overview

This project explores three real-world Machine Learning tasks using different datasets and algorithms. Each task has its own workflow, experiments, and evaluation results, while the main Streamlit application provides a single interface to access all three.

## Projects & Results

| # | Project | Dataset | Model / Approach | Test Result |
|---|---|---|---|---|
| 1 | Regression | Seoul Bike Sharing Demand | Random Forest | R² = 0.732 |
| 2 | Classification | Bank Marketing | Naive Bayes | F1 = 0.405 |
| 3 | Image Classification | Fashion-MNIST | CNN (Notebook) / Tuned SVM (App) | Accuracy = 90.22% |

### 1. Regression — Seoul Bike Sharing Demand
- Predicting bike-sharing demand using regression techniques.
- Exploring and evaluating different models.
- Best reported model: Random Forest.
- Test R² Score: **0.732**.

### 2. Classification — Bank Marketing
- Building a classification workflow using the Bank Marketing dataset.
- Comparing multiple classification models.
- Naive Bayes achieved an F1-score of **0.405**.

### 3. Image Classification — Fashion-MNIST
- Classifying fashion images into their corresponding categories.
- Experimenting with CNN models in the notebook.
- The Streamlit application uses a tuned SVM model.
- Test Accuracy: **90.22%**.

## Streamlit Application

The project includes a unified Streamlit application that brings the three tasks together in one interface.

To launch the application locally:

```bash
streamlit run App.py
```

Choose the desired ML task from the sidebar and interact with its interface.

## Pre-trained Models

The trained models for the Classification and Image Classification tasks are hosted separately on Hugging Face:

- [Bank Marketing Classification Model](https://huggingface.co/A7med48/bank-marketing-classification-model)
- [Fashion-MNIST SVM Model](https://huggingface.co/A7med48/fashion-mnist-svm-model)

## Technologies & Tools

- Python 3.12
- Pandas & NumPy
- Scikit-learn
- TensorFlow / Keras
- Joblib
- Matplotlib & Seaborn
- Streamlit
- Jupyter Notebook
- Hugging Face

## Repository Structure

```text
Multi-Model-Machine-Learning-Platform/
│
├── App.py
│
├── project 1 regression/
│   ├── models.ipynb
│   ├── regression.ipynb
│   ├── results.ipynb
│   └── README.md
│
├── project 2 classification/
│   ├── classification.ipynb
│   ├── models.ipynb
│   ├── results.ipynb
│   └── README.md
│
├── project 3 image classification/
│   ├── fashion_mnist.ipynb
│   ├── models.ipynb
│   ├── results.ipynb
│   └── README.md
│
└── README.md
```

## Installation & Setup

1. Clone the repository:

```bash
git clone https://github.com/ahmed482005/Multi-Model-Machine-Learning-Platform.git
```

2. Navigate to the project directory:

```bash
cd Multi-Model-Machine-Learning-Platform
```

3. Install the required libraries:

```bash
pip install streamlit pandas numpy scikit-learn joblib pillow matplotlib seaborn jupyter tensorflow
```

**Note:** TensorFlow is mainly required for the Image Classification notebooks.

## Author

**Ahmed Abdelhamed**

Machine Learning & Data Science Projects
