from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    temp = float(request.form["temperature"])
    rainfall = float(request.form["rainfall"])
    humidity = float(request.form["humidity"])
    wind = float(request.form["wind_speed"])

    prediction = model.predict([[temp, rainfall, humidity, wind]])

    result = encoder.inverse_transform(prediction)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted Climate Risk: {result}"
    )

if __name__ == "__main__":
    app.run(debug=True)