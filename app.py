from flask import Flask, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return """
    <h1>Breast Cancer Prediction System</h1>

    <form action="/predict" method="post">
        Mean Radius:
        <input type="text" name="radius"><br><br>

        Mean Texture:
        <input type="text" name="texture"><br><br>

        Mean Perimeter:
        <input type="text" name="perimeter"><br><br>

        Mean Area:
        <input type="text" name="area"><br><br>

        <input type="submit" value="Predict">
    </form>
    """

@app.route("/predict", methods=["POST"])
def predict():

    radius = float(request.form["radius"])
    texture = float(request.form["texture"])
    perimeter = float(request.form["perimeter"])
    area = float(request.form["area"])

    features = np.zeros(30)

    features[0] = radius
    features[1] = texture
    features[2] = perimeter
    features[3] = area

    prediction = model.predict([features])[0]

    if prediction == 1:
        result = "Benign (Non-Cancerous)"
    else:
        result = "Malignant (Cancerous)"

    return f"<h2>Prediction: {result}</h2>"

if __name__ == "__main__":
    app.run(debug=True)