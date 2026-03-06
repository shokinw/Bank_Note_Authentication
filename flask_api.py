from flask import Flask, request
import pandas as pd
import pickle
from flasgger import Swagger

app = Flask(__name__)
Swagger(app)

# Load model safely
with open("classifier.pkl", "rb") as f:
    classifier = pickle.load(f)

@app.route('/')
def welcome():
    return "Bank Note Authentication API Running"

@app.route('/predict', methods=["GET"])
def predict_note_authentication():
    """
    Predict Bank Note
    ---
    parameters:
      - name: variance
        in: query
        type: number
        required: true
      - name: skewness
        in: query
        type: number
        required: true
      - name: curtosis
        in: query
        type: number
        required: true
      - name: entropy
        in: query
        type: number
        required: true
    responses:
      200:
        description: Prediction result
    """

    variance = float(request.args.get('variance'))
    skewness = float(request.args.get('skewness'))
    curtosis = float(request.args.get('curtosis'))
    entropy = float(request.args.get('entropy'))

    input_data = pd.DataFrame(
        [[variance, skewness, curtosis, entropy]],
        columns=['variance', 'skewness', 'curtosis', 'entropy']
    )

    prediction = classifier.predict(input_data)

    return {"prediction": int(prediction[0])}

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)