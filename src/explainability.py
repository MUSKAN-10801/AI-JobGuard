
def generate_explanation(risk_result):

    explanations = []

    indicators = risk_result.get(
        "detected_indicators", []
    )

    risk_score = risk_result.get("risk_score", 0)

    for indicator in indicators:

        category = indicator["category"]

        keywords = indicator["keywords"]

        weight = indicator["weight"]

        message = indicator["message"]

        explanation = {
            "category": category.replace("_", " ").title(),
            "reason": message,
            "matched_phrases": keywords,
            "risk_contribution": weight
        }

        explanations.append(explanation)

    # Overall explanation
    if risk_score <= 25:

        summary = (
            "The posting contains few predefined "
            "suspicious indicators. However, verification "
            "is still recommended."
        )

    elif risk_score <= 50:

        summary = (
            "The posting contains multiple warning signs. "
            "Verify the employer before proceeding."
        )

    elif risk_score <= 75:

        summary = (
            "The posting contains significant suspicious "
            "indicators. Exercise caution before sharing "
            "money or personal information."
        )

    else:

        summary = (
            "The posting contains several serious warning "
            "signs. Avoid payments and sensitive information "
            "until the opportunity is independently verified."
        )

    return {
        "summary": summary,
        "explanations": explanations
    }
