
from flask import Flask, render_template, request, jsonify
from src.risk_analyzer import analyze_risk
from src.preprocessing import clean_text
from src.explainability import generate_explanation

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze_job():

    try:
        # Get JSON data from frontend
        data = request.get_json(silent=True)

        if data is None:
            return jsonify({
                "error": "Invalid JSON format. Please send valid JSON."
            }), 400

        if not isinstance(data, dict):
            return jsonify({
                "error": "Invalid request format. Expected a JSON object."
            }), 400

        job_description = data.get("job_description", "")

        # Validate input
        if not isinstance(job_description, str) or not job_description.strip():
            return jsonify({
                "error": "Please enter a job description."
            }), 400

        # Clean text for future ML integration
        processed_text = clean_text(job_description)

        if not processed_text:
            return jsonify({
                "error": "The job description contains no usable text."
            }), 400

        # Analyze scam indicators
        risk_result = analyze_risk(job_description)

        # Generate explanations
        explanation_result = generate_explanation(risk_result)

        # Temporary rule-based prediction
        if risk_result["risk_score"] >= 26:
            prediction = "Suspicious"
        else:
            prediction = "Potentially Legitimate"

        # API response
        response = {
            "prediction": prediction,
            "risk_score": risk_result["risk_score"],
            "risk_level": risk_result["risk_level"],
            "detected_indicators": risk_result["detected_indicators"],
            "recommendations": risk_result["recommendations"],
            "explanation_summary": explanation_result["summary"],
            "explanations": explanation_result["explanations"],
            "model_status": "Rule-based analysis (ML model pending)"
        }

        return jsonify(response)

    except Exception:

        app.logger.exception("Error during job analysis")

        return jsonify({
            "error": "Something went wrong while analyzing the job description. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
