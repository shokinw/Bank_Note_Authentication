from flask import Flask, request
import pandas as pd
import pickle
from flasgger import Swagger

app = Flask(__name__)
Swagger(app)

# Load trained model
with open("classifier.pkl", "rb") as f:
    classifier = pickle.load(f)


@app.route("/")
def home():
    return "Bank Note Authentication API Running"


# -------------------- GET METHOD --------------------
@app.route("/predict_get", methods=["GET"])
def predict_get():
    """
    Predict using GET method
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

    variance = float(request.args.get("variance"))
    skewness = float(request.args.get("skewness"))
    curtosis = float(request.args.get("curtosis"))
    entropy = float(request.args.get("entropy"))

    input_data = pd.DataFrame(
        [[variance, skewness, curtosis, entropy]],
        columns=["variance", "skewness", "curtosis", "entropy"]
    )

    prediction = classifier.predict(input_data)

    return {"prediction": int(prediction[0])}


# -------------------- POST METHOD --------------------
@app.route("/predict_post", methods=["POST"])
def predict_post():
    """
    Predict using POST method
    ---
    consumes:
      - application/json
    parameters:
      - in: body
        name: input
        schema:
          type: object
          properties:
            variance:
              type: number
            skewness:
              type: number
            curtosis:
              type: number
            entropy:
              type: number
    responses:
      200:
        description: Prediction result
    """

    data = request.get_json()

    variance = float(data["variance"])
    skewness = float(data["skewness"])
    curtosis = float(data["curtosis"])
    entropy = float(data["entropy"])

    input_data = pd.DataFrame(
        [[variance, skewness, curtosis, entropy]],
        columns=["variance", "skewness", "curtosis", "entropy"]
    )

    prediction = classifier.predict(input_data)

    return {"prediction": int(prediction[0])}


if __name__ == "__main__":
    app.run(debug=True)