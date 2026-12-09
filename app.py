
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get data from HTML form
    company = request.form.get("company")
    name = request.form.get("name")
    year = int(request.form.get("year"))
    fuel_type = request.form.get("fuel_type")
    kms_driven = int(request.form.get("kms_driven"))

    # Convert input into DataFrame
    input_data = pd.DataFrame(
        [[name, company, year, kms_driven, fuel_type]],
        columns=["name", "company", "year", "kms_driven", "fuel_type"]
    )

    # Predict car price
    prediction = model.predict(input_data)

    predicted_price = round(prediction[0], 2)

    # Display result
    return render_template(
        "index.html",
        prediction_text=f"Predicted Car Price: ₹ {predicted_price:,.2f}"
    )


if __name__ == "__main__":
    app.run(debug=True)


prediction = model.predict(input_data)

print("Raw Model Output:", prediction)
print("Predicted Price:", prediction[0])

predicted_price = round(float(prediction[0]), 2)
