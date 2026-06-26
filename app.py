from flask import Flask, render_template, request
import joblib
import PyPDF2
import docx
import numpy as np
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__)


model = joblib.load('best_resume_classifier.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Model ko kitne features chahiye
expected_features = model.n_features_in_

def extract_text(file):
    filename = file.filename.lower()

    if filename.endswith('.pdf'):
        pdf = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf.pages:
            text += page.extract_text() + " "
        return text

    elif filename.endswith('.docx'):
        doc = docx.Document(file)
        text = " ".join([p.text for p in doc.paragraphs])
        return text

    else: # txt file
        return file.read().decode('utf-8', errors='ignore')

def fix_features(text_vec, expected):
    """124 features ko 125 mein convert kar de ga"""
    current_features = text_vec.shape[1]

    if current_features < expected:
        # Kam features hain to zeros add kar do
        missing = expected - current_features
        zeros = csr_matrix((text_vec.shape[0], missing))
        text_vec = hstack([text_vec, zeros])
    elif current_features > expected:
        # Ziada features hain to cut kar do
        text_vec = text_vec[:, :expected]

    return text_vec

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    confidence = None

    if request.method == 'POST':
        if 'resume' not in request.files:
            return render_template('index.html', prediction="No file uploaded")

        file = request.files['resume']

        if file.filename == '':
            return render_template('index.html', prediction="No file selected")

        if file:
            try:
                text = extract_text(file)
                text_vec = vectorizer.transform([text])

                # Feature fix yahan ho raha hai
                text_vec = fix_features(text_vec, expected_features)

                pred = model.predict(text_vec)[0]
                prob = model.predict_proba(text_vec).max()

                prediction = pred
                confidence = round(prob * 100, 2)
            except Exception as e:
                prediction = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction, confidence=confidence)

if __name__ == '__main__':
    app.run(debug=True)
