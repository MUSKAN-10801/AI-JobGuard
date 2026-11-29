
from src.risk_analyzer import analyze_risk

job = """
Urgent hiring!

Earn thousands daily.
Registration fee required.
Apply immediately.
No experience required.
"""

result = analyze_risk(job)

print("Risk Score:", result["risk_score"])
print("Risk Level:", result["risk_level"])

print("\nDetected Indicators:")

for indicator in result["detected_indicators"]:
    print(indicator["category"])
    print(indicator["keywords"])

print("\nRecommendations:")

for recommendation in result["recommendations"]:
    print("-", recommendation)
