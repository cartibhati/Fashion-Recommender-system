# 👕 Fashion Recommender System

A deep learning-based image recommendation system that suggests visually similar fashion items using **ResNet50 embeddings**.

---

## 📌 Overview

This project takes an uploaded fashion image and recommends similar products by:

* Extracting deep features using a pretrained CNN (ResNet50)
* Comparing embeddings using Nearest Neighbors
* Displaying top 5 visually similar items

---

## 🧠 Dataset

* Total Images Used: **~44,000**
* Type: Fashion product images

### ⚠️ Note on Dataset Choice

The original dataset version was **~10–15 GB**, which was not feasible to use in this setup.

So instead:

* A **compressed/resized version** of the dataset was used
* Same number of images (~44k) ✔️
* Lower resolution (approx **224×224 pixels**) ✔️

👉 This significantly reduces:

* storage requirements
* processing time
* memory usage

While still preserving enough visual information for feature extraction.

---

## ⚙️ Plan of Attack (Pipeline)

### 1. Feature Extraction (Offline)

* Load pretrained **ResNet50 (without top layer)**
* Convert each image into a **2048-dimensional feature vector**
* Normalize vectors
* Store results in:

  * `embeddings.pkl`
  * `filenames.pkl`

---

### 2. Recommendation System (Online)

* User uploads an image
* Extract features using same ResNet50 pipeline
* Compare with stored embeddings using:

  * **Nearest Neighbors (Euclidean distance)**
* Return top 5 similar images

---

## 🧰 Tech Stack

* Python
* TensorFlow / Keras
* Streamlit
* Scikit-learn
* NumPy

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
streamlit run main.py
```

---

## 📁 Project Structure

```
fashion-recommender-system/
│
├── main.py                  # Streamlit app
├── app.py                   # Feature extraction (run once)
├── embeddings.pkl           # Stored image embeddings (not uploaded)
├── filenames.pkl            # Image paths (not uploaded)
├── images/                  # Dataset (not uploaded)
├── uploads/                 # User uploads
├── requirements.txt
├── .gitignore
├── README.md
```

---

## ⚡ Key Learnings

* Using pretrained CNNs as feature extractors
* Importance of vector normalization
* Efficient similarity search
* Separating offline and online ML pipelines

---

## 📌 Note

Due to size constraints:

* Dataset and embeddings are **not included in this repository**

---

## 🔮 Future Improvements

* Use **FAISS** for faster similarity search
* Add category filtering (shirts, shoes, etc.)
* Deploy on cloud (Streamlit Cloud / AWS)
* Improve UI (grid layout, hover effects)

---

## 👨‍💻 Author

Your Name
