 Multi-Model Machine Learning Platform

An interactive Machine Learning platform that combines three different machine learning tasks in one application: **Regression, Classification, and Image Classification**.

 Project Overview

This project demonstrates the development, training, and evaluation of machine learning models using three different datasets. Each project includes data preprocessing, model experimentation, performance evaluation, and results analysis.

 Projects

 1. Regression – Seoul Bike Sharing Demand

- Goal: Predict the number of bike rentals based on different factors.
- Dataset: Seoul Bike Sharing Demand.
- Best Model: Random Forest Regressor.
- R² Score: 0.732.

 2. Classification – Bank Marketing

- Goal: Predict whether a customer will subscribe to a term deposit.
- Dataset: Bank Marketing.
- Best Model: Naive Bayes.
- F1 Score: 0.405.

 3. Image Classification – Fashion-MNIST

- Goal: Classify fashion images into different clothing categories.
- Dataset: Fashion-MNIST.
- Deep Learning Experiments: Convolutional Neural Networks (CNN).
- Application Model: Tuned Support Vector Machine (SVM).
- Accuracy: 90.22%.

 Interactive Application

The project includes a unified **Streamlit application** that brings the three machine learning tasks together in one interface.

Users can explore the different tasks and interact with the models through the application.

 Technologies Used

- Programming Language: Python
- Data Processing: Pandas, NumPy
- Machine Learning: Scikit-learn
- Deep Learning: TensorFlow / Keras
- Data Visualization: Matplotlib, Seaborn
- Application Framework: Streamlit
- Development Environment: Jupyter Notebook

 Repository Structure

```text
Multi-Model-Machine-Learning-Platform/
│
├── App.py
│
├── project 1 regression/
│   ├── regression.ipynb
│   ├── models.ipynb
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
│   ├── model_comparison.csv
│   └── test_image.png
│
├── README.md
└── .gitignore
```

 Project Highlights

- Developed three machine learning projects using different datasets.
- Compared multiple models and evaluated their performance.
- Applied data preprocessing and feature engineering techniques.
- Explored both traditional machine learning and deep learning approaches.
- Integrated the projects into one interactive application.

---
 Pre-trained Models

- [Bank Marketing Classification Model](https://huggingface.co/A7med48/bank-marketing-classification-model)
- [Fashion-MNIST SVM Model](https://huggingface.co/A7med48/fashion-mnist-svm-model)



Author: Ahmed Abdelhamed

GitHub: [ahmed482005](https://github.com/ahmed482005)
