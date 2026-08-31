import os
import sys
from pathlib import Path

# Add src directory to Python path
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

from flask import Flask, request, render_template, jsonify

from Heart.pipeline.prediction_pipeline import CustomData, PredictPipeline
from Heart.logger import logger
from Heart.exception import CustomException

app = Flask(__name__)


@app.route("/", methods=["GET"])
def home_page():
    """
    Renders the clinical assessment form interface.
    """
    return render_template("index.html", prediction_result=None, form_data=None)


@app.route("/predict", methods=["GET", "POST"])
def predict_datapoint():
    """
    Handles user form submission, executes inference pipeline, and renders prediction results.
    """
    if request.method == "GET":
        return render_template("index.html", prediction_result=None, form_data=None)

    try:
        # Extract inputs from web form
        form_data = {
            "age": float(request.form.get("age")),
            "sex": int(request.form.get("sex")),
            "cp": int(request.form.get("cp")),
            "trestbps": float(request.form.get("trestbps")),
            "chol": float(request.form.get("chol")),
            "fbs": int(request.form.get("fbs")),
            "restecg": int(request.form.get("restecg")),
            "thalach": float(request.form.get("thalach")),
            "exang": int(request.form.get("exang")),
            "oldpeak": float(request.form.get("oldpeak")),
            "slope": int(request.form.get("slope")),
            "ca": int(request.form.get("ca")),
            "thal": int(request.form.get("thal")),
        }

        logger.info(f"Received clinical form submission: {form_data}")

        # Map to CustomData schema
        data = CustomData(
            age=form_data["age"],
            sex=form_data["sex"],
            cp=form_data["cp"],
            trestbps=form_data["trestbps"],
            chol=form_data["chol"],
            fbs=form_data["fbs"],
            restecg=form_data["restecg"],
            thalach=form_data["thalach"],
            exang=form_data["exang"],
            oldpeak=form_data["oldpeak"],
            slope=form_data["slope"],
            ca=form_data["ca"],
            thal=form_data["thal"],
        )

        pred_df = data.get_data_as_data_frame()
        predict_pipeline = PredictPipeline()
        pred_class, pred_prob = predict_pipeline.predict(pred_df)

        return render_template(
            "index.html",
            prediction_result=pred_class,
            probability=pred_prob,
            form_data=form_data,
        )

    except Exception as e:
        logger.error(f"Error handling prediction request: {str(e)}")
        return render_template(
            "index.html",
            prediction_result=None,
            form_data=request.form.to_dict() if request.form else None,
            error_message=f"Prediction Error: {str(e)}. Ensure training pipeline has been executed.",
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    REST API endpoint for programmatic inference via JSON payloads.
    """
    try:
        json_data = request.get_json(force=True)
        if not json_data:
            return jsonify({"error": "No JSON payload provided"}), 400

        data = CustomData(
            age=float(json_data["age"]),
            sex=int(json_data["sex"]),
            cp=int(json_data["cp"]),
            trestbps=float(json_data["trestbps"]),
            chol=float(json_data["chol"]),
            fbs=int(json_data["fbs"]),
            restecg=int(json_data["restecg"]),
            thalach=float(json_data["thalach"]),
            exang=int(json_data["exang"]),
            oldpeak=float(json_data["oldpeak"]),
            slope=int(json_data["slope"]),
            ca=int(json_data["ca"]),
            thal=int(json_data["thal"]),
        )

        pred_df = data.get_data_as_data_frame()
        predict_pipeline = PredictPipeline()
        pred_class, pred_prob = predict_pipeline.predict(pred_df)

        return jsonify(
            {
                "status": "success",
                "prediction": pred_class,
                "diagnosis": (
                    "Heart Disease Risk Detected"
                    if pred_class == 1
                    else "No Significant Heart Disease"
                ),
                "probability": round(pred_prob, 4),
            }
        ), 200

    except Exception as e:
        logger.error(f"API Prediction Error: {str(e)}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/health", methods=["GET"])
def health_check():
    """
    Health check endpoint for Docker container orchestration and CI.
    """
    return jsonify({"status": "healthy", "service": "heart-disease-prediction"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
