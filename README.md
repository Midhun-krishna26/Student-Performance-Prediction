# 🎓 Student Performance Prediction System

An AI-powered web application that predicts student final grades using Machine Learning and Python.

## 🌐 Live Demo

[Click here to use the application](https://ai-student-result-prediction.streamlit.app/)

## 📌 About the Project

The Student Performance Prediction System uses a Random Forest Regression model to estimate students' final academic grades based on their previous academic performance and study-related information.

The application provides an interactive dashboard built using Streamlit.

## 🚀 Features

- Predict student final grades.
- Machine Learning using Random Forest Regression.
- Interactive Streamlit dashboard.
- Academic performance visualization.
- Easy-to-use interface.
- Model evaluation metrics.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

## 🤖 Machine Learning Model

**Algorithm:** Random Forest Regression

**Input Features:**
- First period grade (G1)
- Second period grade (G2)
- Study time
- Absences
- Previous failures

**Target:** Final Grade (G3)

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 1.07 |
| R² Score | 0.87 |

These are results from the model's training and evaluation run. Performance may vary on other datasets.

## 📂 Project Structure

```text
Student-Performance-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
│
└── model/
    ├── README.md
    └── student_model.pkl
```

## ⚙️ Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/Midhun-krishna26/Student-Performance-Prediction.git
```

2. Open the project folder:

```bash
cd Student-Performance-Prediction
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## 📚 Dataset

The project uses the UCI Student Performance Dataset.

Dataset: https://archive.ics.uci.edu/dataset/320/student+performance

## 👨‍💻 Author

**Midhun Krishna**

GitHub: https://github.com/Midhun-krishna26

## 🎯 Project Objective

To demonstrate how Machine Learning can be used to analyze academic data and estimate student performance.

## 📸 Project Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png.png)

### Prediction Interface

![Prediction Interface](screenshots/prediction.png.png)
