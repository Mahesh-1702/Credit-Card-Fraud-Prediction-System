from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = "Model.pkl"
SCALER_PATH = "standar_scaler.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

FEATURE_ORDER = [
    "RevolvingUtilizationOfUnsecuredLines_trim",
    "age_trim",
    "DebtRatio_trim",
    "NumberOfOpenCreditLinesAndLoans_trim",
    "NumberRealEstateLoansOrLines_trim",
    "MonthlyIncome_replaced_trim",
    "NumberOfDependents_replaced_trim",
    "Gender_Male",
    "Region_East",
    "Region_North",
    "Region_South",
    "Region_West",
    "Rented_OwnHouse_od",
    "Occupation_od",
    "Education_od",
]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        features = [float(data[feat]) for feat in FEATURE_ORDER]
        features_array = np.array(features).reshape(1, -1)

        features_scaled = scaler.transform(features_array)

        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0].tolist()

        return jsonify({
            "prediction": int(prediction),
            "label": "High Risk" if prediction == 1 else "Low Risk",
            "probability_low_risk": round(probability[0] * 100, 2),
            "probability_high_risk": round(probability[1] * 100, 2),
        })

    except KeyError as e:
        return jsonify({"error": f"Missing field: {str(e)}"}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)