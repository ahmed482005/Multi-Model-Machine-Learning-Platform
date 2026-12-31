import streamlit as st
import numpy as np
import joblib
from PIL import Image

model = joblib.load('best_svm_model.pkl')

class_names = [
    'T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat',
    'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'
]
st.title("Fashion-MNIST Image Classifier")
st.write("Upload an image to predict its clothing category")

uploaded_file = st.file_uploader("Choose an image", type=['png', 'jpg', 'jpeg'])
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('L')
    image = image.resize((28, 28))

    image = np.array(image) / 255.0
    image = image.reshape(1, 784)

    prediction = model.predict(image)

    st.image(uploaded_file, caption="Uploaded Image")
    st.success("Predicted Class: " + class_names[prediction[0]])
    