import streamlit as st
import os
from PIL import Image
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.layers import GlobalMaxPooling2D
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from sklearn.neighbors import NearestNeighbors
from numpy.linalg import norm

# -------------------- CACHE DATA --------------------

@st.cache_data
def load_data():
    feature_list = np.array(pickle.load(open('embeddings.pkl', 'rb')))
    filenames = pickle.load(open('filenames.pkl', 'rb'))
    return feature_list, filenames

feature_list, filenames = load_data()

# -------------------- CACHE MODEL --------------------

@st.cache_resource
def load_model():
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False

    model = tf.keras.Sequential([
        base_model,
        GlobalMaxPooling2D()
    ])
    return model

model = load_model()

# -------------------- UI --------------------

st.title('Fashion Recommender System')

# -------------------- FUNCTIONS --------------------

def save_uploaded_file(uploaded_file):
    if not os.path.exists('uploads'):
        os.makedirs('uploads')

    file_path = os.path.join('uploads', uploaded_file.name)

    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())

    return file_path


def feature_extraction(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    expanded = np.expand_dims(img_array, axis=0)
    preprocessed = preprocess_input(expanded)

    result = model.predict(preprocessed, verbose=0).flatten()
    normalized = result / norm(result)

    return normalized


def recommend(features, feature_list):
    neighbors = NearestNeighbors(n_neighbors=6, algorithm='brute', metric='euclidean')
    neighbors.fit(feature_list)

    distances, indices = neighbors.kneighbors([features])
    return indices


# -------------------- MAIN LOGIC --------------------

uploaded_file = st.file_uploader("Choose an image")

if uploaded_file is not None:

    # Prevent re-processing
    if "processed" not in st.session_state:
        st.session_state.processed = False

    if not st.session_state.processed:

        file_path = save_uploaded_file(uploaded_file)

        # Show uploaded image
        display_image = Image.open(uploaded_file)
        st.image(display_image, caption="Uploaded Image")

        # Extract features
        features = feature_extraction(file_path, model)

        # Get recommendations
        indices = recommend(features, feature_list)

        # Store result to avoid re-run
        st.session_state.indices = indices
        st.session_state.processed = True

# -------------------- DISPLAY RESULTS --------------------

if "indices" in st.session_state:

    indices = st.session_state.indices

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.image(filenames[indices[0][0]])
    with col2:
        st.image(filenames[indices[0][1]])
    with col3:
        st.image(filenames[indices[0][2]])
    with col4:
        st.image(filenames[indices[0][3]])
    with col5:
        st.image(filenames[indices[0][4]])