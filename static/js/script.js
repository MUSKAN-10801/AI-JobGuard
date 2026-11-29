
const jobDescription = document.getElementById("jobDescription");
const analyzeBtn = document.getElementById("analyzeBtn");
const resultsSection = document.getElementById("results");
const errorMessage = document.getElementById("errorMessage");
const charCount = document.getElementById("charCount");

// Character counter
jobDescription.addEventListener("input", function () {
    charCount.textContent = jobDescription.value.length + " characters";
});


// Analyze job posting
async function analyzeJob() {

    const description = jobDescription.value.trim();

    errorMessage.textContent = "";

    if (!description) {
        errorMessage.textContent = "Please enter a job description first.";
        return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Analyzing...";

    resultsSection.classList.add("hidden");

    try {

        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                job_description: description
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Something went wrong.");
        }

        displayResults(data);

    } catch (error) {

        errorMessage.textContent =
            error.message || "Unable to connect to the server.";

    } finally {

        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "🔍 Analyze Job";

    }
}


// Display complete analysis results
function displayResults(data) {

    document.getElementById("prediction").textContent =
        data.prediction || "Unknown";

    document.getElementById("modelStatus").textContent =
        data.model_status || "";

    const score = Number(data.risk_score);

    if (!Number.isFinite(score)) {
        throw new Error("Invalid risk score received.");
    }

    const safeScore = Math.max(0, Math.min(100, score));

    document.getElementById("riskScore").textContent =
        safeScore + "/100";

    const riskLevel = document.getElementById("riskLevel");

    riskLevel.textContent =
        (data.risk_level || "Unknown") + " Risk";

    const riskBar = document.getElementById("riskBar");

    riskBar.style.width = safeScore + "%";

    if (safeScore <= 25) {

        riskBar.style.background = "#16a085";
        riskLevel.style.color = "#16a085";

    } else if (safeScore <= 50) {

        riskBar.style.background = "#eab308";
        riskLevel.style.color = "#ca8a04";

    } else if (safeScore <= 75) {

        riskBar.style.background = "#f59e0b";
        riskLevel.style.color = "#d97706";

    } else {

        riskBar.style.background = "#dc3545";
        riskLevel.style.color = "#dc3545";

    }

    displayIndicators(data.detected_indicators || []);

    // NEW: Display explainability results
    displayExplanations(
        data.explanation_summary || "",
        data.explanations || []
    );

    displayRecommendations(data.recommendations || []);

    resultsSection.classList.remove("hidden");

    resultsSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}


// Display detected warning indicators
function displayIndicators(indicators) {

    const container = document.getElementById("indicators");

    container.replaceChildren();

    if (indicators.length === 0) {

        const message = document.createElement("p");

        message.textContent =
            "No predefined scam indicators were detected. This does not guarantee the job is genuine.";

        container.appendChild(message);

        return;
    }

    indicators.forEach(function (indicator) {

        const card = document.createElement("div");

        card.className = "indicator-item";

        const heading = document.createElement("h4");

        heading.textContent =
            indicator.category.replaceAll("_", " ");

        const message = document.createElement("p");

        message.textContent = indicator.message;

        const keywords = document.createElement("small");

        keywords.textContent =
            "Detected keywords: " +
            (indicator.keywords || []).join(", ");

        card.appendChild(heading);
        card.appendChild(message);
        card.appendChild(keywords);

        container.appendChild(card);

    });
}


// NEW: Display explainability information
function displayExplanations(summary, explanations) {

    const summaryContainer =
        document.getElementById("explanationSummary");

    const container =
        document.getElementById("explanations");

    summaryContainer.textContent =
        summary || "No explanation available.";

    container.replaceChildren();

    if (explanations.length === 0) {

        const message = document.createElement("p");

        message.textContent =
            "No specific warning indicators were identified.";

        container.appendChild(message);

        return;
    }

    explanations.forEach(function (item) {

        const card = document.createElement("div");

        card.className = "indicator-item";

        const heading = document.createElement("h4");

        heading.textContent = item.category;

        const reason = document.createElement("p");

        reason.textContent = item.reason;

        const phrases = document.createElement("p");

        phrases.textContent =
            "Matched phrases: " +
            (item.matched_phrases || []).join(", ");

        const contribution = document.createElement("small");

        contribution.textContent =
            "Risk contribution: " +
            item.risk_contribution +
            " points";

        card.appendChild(heading);
        card.appendChild(reason);
        card.appendChild(phrases);
        card.appendChild(contribution);

        container.appendChild(card);

    });
}


// Display safety recommendations
function displayRecommendations(recommendations) {

    const container =
        document.getElementById("recommendations");

    container.replaceChildren();

    recommendations.forEach(function (recommendation) {

        const item = document.createElement("li");

        item.textContent = recommendation;

        container.appendChild(item);

    });
}
