
from src.risk_analyzer import analyze_risk
from src.explainability import generate_explanation

job = """
Urgent hiring!
Pay registration fee.
Earn thousands daily.
Apply immediately.
"""

risk_result = analyze_risk(job)

explanation = generate_explanation(risk_result)

print("Overall Explanation:")
print(explanation["summary"])

print("\nDetailed Explanations:")

for item in explanation["explanations"]:

    print("\nCategory:", item["category"])
    print("Reason:", item["reason"])
    print("Matched Phrases:", item["matched_phrases"])
    print("Risk Contribution:", item["risk_contribution"])
