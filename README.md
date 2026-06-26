# Resume Screening ML App - Day 5

An end-to-end Machine Learning web application built with Flask that predicts the job category of a resume based on its content.

## 📌 Project Overview

This app uses a trained Scikit-learn Logistic Regression model + TF-IDF Vectorizer to classify resumes into job categories like Data Science, Web Development, AI, etc. 

**Tech Stack:** `Python` `Flask` `Scikit-learn` `TF-IDF` `HTML` `Bootstrap 5`

## ✨ Features

- **File Upload Support**: Accepts `.pdf`, `.docx`, and `.txt` resume formats
- **Real-time Prediction**: Instantly predicts job category with confidence score
- **Clean UI**: Responsive and modern interface using Bootstrap 5
- **Error Handling**: Handles feature mismatch and file parsing errors gracefully

## 📁 Folder Structure

Resume-Screener-Day5/
│
├── app.py                      # Main Flask application
├── best_resume_classifier.pkl  # Trained ML Model
├── tfidf_vectorizer.pkl        # Trained TF-IDF Vectorizer
├── README.md                   # Project documentation
├── templates/
│   └── index.html              # Frontend UI

## 🚀 Setup & Installation

### 1. Prerequisites
- Python 3.9+
- pip package manager

### 2. Install Dependencies
Open terminal in the project folder and run:
```bash
pip install flask scikit-learn PyPDF2 python-docx joblib scipy
### 3. Run the Application
python app.py
App will start at: `http://127.0.0.1:5000`

## 🧪 How to Test

1. Open `http://127.0.0.1:5000` in your browser
2. Upload a resume in `.pdf`, `.docx`, or `.txt` format
3. Click `Predict Job Category`
4. View the predicted category and confidence %

The `.pkl` files were saved using `joblib` to ensure compatibility with Scikit-learn v1.9.0. If you get a feature mismatch error, retrain and save both `model` and `vectorizer` in the same session.

## 👩‍💻 Author

*Warda Ejaz*
26-June-2026
Day 5 - ML Bootcamp Project

## 📄 License

This project is for educational purposes only.
