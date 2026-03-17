# ♻️ Waste Classifier (AI Project)

## 📌 Overview

This project is an AI-based waste classification system that classifies waste into **biodegradable** and **non-biodegradable** categories using a trained deep learning model.

It helps in promoting smart waste management and environmental sustainability 🌱

---

## 🚀 Features

* 📷 Upload image of waste
* 🤖 AI model predicts category
* ⚡ Fast prediction using TensorFlow
* 🌐 Backend API built with Flask
* 🔗 Can be integrated with frontend easily

---

## 🛠️ Tech Stack

* Python 🐍
* TensorFlow 🤖
* Flask 🌐
* NumPy
* PIL (Python Imaging Library)

---

## 📂 Project Structure

```
waste_classifier/
│── app.py              # Flask API
│── train.py            # Model training
│── waste_classifier.h5 # Trained model
│── dataset/            # Training images
```

---

## ⚙️ Installation

1. Clone the repository:

```
git clone https://github.com/srishtisingh789/waste_classifier.git
```

2. Navigate to project folder:

```
cd waste_classifier
```

3. Install dependencies:

```
pip install -r requirements.txt
```

---

## ▶️ Run the Project

```
python app.py
```

Server will start at:

```
http://127.0.0.1:5000/
```

---

## 📸 How it Works

1. User uploads an image
2. Image is processed using PIL
3. TensorFlow model predicts category
4. Result is returned via API

---

## 🎯 Future Improvements

* Add frontend UI
* Deploy on cloud (AWS / Render)
* Improve model accuracy
* Add more waste categories

---

## 🙋‍♀️ Author

**Srishti Singh**

---

## ⭐ Show your support

If you like this project, give it a ⭐ on GitHub!
