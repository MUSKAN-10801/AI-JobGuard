
# Scam indicator categories and their weights

SCAM_INDICATORS = {
    "upfront_payment": {
        "weight": 30,
        "keywords": [
            "registration fee",
            "processing fee",
            "pay upfront",
            "security deposit",
            "training fee",
            "application fee",
            "pay to get the job"
        ],
        "message": "The employer may be requesting money before employment."
    },

    "sensitive_information": {
        "weight": 25,
        "keywords": [
            "bank account details",
            "credit card details",
            "send your password",
            "share otp",
            "social security number",
            "identity documents",
            "aadhaar number",
            "pan card details"
        ],
        "message": "The posting may request sensitive personal information."
    },

    "unrealistic_salary": {
        "weight": 20,
        "keywords": [
            "earn thousands daily",
            "earn 10000 daily",
            "guaranteed income",
            "no experience high salary",
            "get rich quickly",
            "unlimited income",
            "work 1 hour earn"
        ],
        "message": "The posting contains potentially unrealistic earning promises."
    },

    "urgency_pressure": {
        "weight": 15,
        "keywords": [
            "apply immediately",
            "limited vacancies",
            "hurry up",
            "urgent hiring",
            "offer expires today",
            "join immediately",
            "act now"
        ],
        "message": "The posting uses urgency or pressure tactics."
    },

    "suspicious_communication": {
        "weight": 15,
        "keywords": [
            "contact only on whatsapp",
            "telegram only",
            "no interview required",
            "send documents on whatsapp",
            "personal gmail",
            "pay to secure your position"
        ],
        "message": "The communication or recruitment process may be suspicious."
    }
}


def analyze_risk(job_description):

    if not isinstance(job_description, str) or not job_description.strip():
        raise ValueError("Job description cannot be empty.")

    text = job_description.lower()

    detected_indicators = []
    total_score = 0

    for category, details in SCAM_INDICATORS.items():

        matched_keywords = []

        for keyword in details["keywords"]:

            if keyword in text:
                matched_keywords.append(keyword)

        if matched_keywords:

            total_score += details["weight"]

            detected_indicators.append({
                "category": category,
                "keywords": matched_keywords,
                "message": details["message"],
                "weight": details["weight"]
            })

    # Keep risk score between 0 and 100
    risk_score = min(total_score, 100)

    # Determine risk level
    if risk_score <= 25:
        risk_level = "Low"

    elif risk_score <= 50:
        risk_level = "Moderate"

    elif risk_score <= 75:
        risk_level = "High"

    else:
        risk_level = "Critical"

    # Safety recommendations
    recommendations = []

    if detected_indicators:

        recommendations.append(
            "Verify the employer through its official website."
        )

        recommendations.append(
            "Never pay registration or recruitment fees."
        )

        recommendations.append(
            "Do not share passwords, OTPs or banking details."
        )

        recommendations.append(
            "Verify the recruiter before sharing identity documents."
        )

    else:

        recommendations.append(
            "No predefined scam indicators were detected."
        )

        recommendations.append(
            "Still verify the company and recruiter independently."
        )

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "detected_indicators": detected_indicators,
        "recommendations": recommendations
    }
