import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template
import joblib

# Load trained model and preprocessing objects
model = tf.keras.models.load_model("model/iris.NN.h5")
scaler = joblib.load("model/scaler.pkl")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        # Get form inputs
        sepal_length = float(request.form["sepal_length"])
        sepal_width = float(request.form["sepal_width"])
        petal_length = float(request.form["petal_length"])
        petal_width = float(request.form["petal_width"])

        # Prepare input
        sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        sample_scaled = scaler.transform(sample)

        # Predict
        pred_probs = model.predict(sample_scaled)
        pred_class_index = np.argmax(pred_probs, axis=1)[0]
        iris_classes = ["setosa", "versicolor", "virginica"]
        prediction = iris_classes[pred_class_index]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
