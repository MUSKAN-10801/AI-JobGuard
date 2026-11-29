
import pytest
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


# Test 1: Empty description
def test_empty_description(client):
    response = client.post(
        "/api/analyze",
        json={"job_description": ""}
    )

    assert response.status_code == 400
    assert response.json["error"] == "Please enter a job description."


# Test 2: Whitespace-only description
def test_whitespace_description(client):
    response = client.post(
        "/api/analyze",
        json={"job_description": "     "}
    )

    assert response.status_code == 400


# Test 3: Missing job description
def test_missing_description(client):
    response = client.post(
        "/api/analyze",
        json={}
    )

    assert response.status_code == 400


# Test 4: Non-string description
def test_non_string_description(client):
    response = client.post(
        "/api/analyze",
        json={"job_description": 12345}
    )

    assert response.status_code == 400


# Test 5: Malformed JSON
def test_invalid_json(client):
    response = client.post(
        "/api/analyze",
        data="{invalid json}",
        content_type="application/json"
    )

    assert response.status_code == 400
    assert response.json["error"] == (
        "Invalid JSON format. Please send valid JSON."
    )


# Test 6: Incorrect JSON structure
def test_json_array(client):
    response = client.post(
        "/api/analyze",
        json=[1, 2, 3]
    )

    assert response.status_code == 400


# Test 7: Valid job description
def test_valid_description(client):
    response = client.post(
        "/api/analyze",
        json={
            "job_description": (
                "We are hiring a Python developer. "
                "Candidates should know Python, SQL and Flask. "
                "Apply through our official company website."
            )
        }
    )

    assert response.status_code == 200
    assert response.json["risk_score"] == 0
    assert response.json["risk_level"] == "Low"
    assert response.json["prediction"] == "Potentially Legitimate"
