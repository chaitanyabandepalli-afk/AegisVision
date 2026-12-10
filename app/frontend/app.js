const form = document.querySelector("#upload-form");
const result = document.querySelector("#result");
const dropZone = document.querySelector("#drop-zone");
const fileInput = document.querySelector("#image");
const preview = document.querySelector("#preview");
const previewWrap = document.querySelector("#preview-wrap");
const analyzeButton = document.querySelector("#analyze-button");
const resetButton = document.querySelector("#reset-button");

let selectedFile = null;

function setSelectedFile(file) {
  if (!file) return;
  if (!["image/png", "image/jpeg", "image/bmp", "image/tiff", "image/webp"].includes(file.type)) {
    showError("Unsupported file type. Use PNG, JPEG, BMP, TIFF, or WebP.");
    return;
  }
  if (file.size > 15 * 1024 * 1024) {
    showError("The image exceeds the 15 MB upload limit.");
    return;
  }

  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  previewWrap.hidden = false;
  analyzeButton.disabled = false;
  resetButton.disabled = false;
  result.innerHTML = "";
}

function showError(message) {
  result.innerHTML = `<div class="error">${message}</div>`;
}

async function loadModelInfo() {
  try {
    const response = await fetch("/model");
    if (!response.ok) throw new Error("Model information unavailable.");
    const model = await response.json();
    document.querySelector(".subtitle").textContent =
      `Experimental model: ${model.model_version || "Unknown"} · Threshold: ${model.threshold ?? "Unavailable"}`;
  } catch (_) {
    document.querySelector(".subtitle").textContent =
      "Experimental AI-generated image detector";
  }
}

fileInput.addEventListener("change", () => setSelectedFile(fileInput.files[0]));

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragging");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragging");
  });
});

dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (file) setSelectedFile(file);
});

resetButton.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  previewWrap.hidden = true;
  analyzeButton.disabled = true;
  resetButton.disabled = true;
  result.innerHTML = "";
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = selectedFile || fileInput.files[0];
  if (!file) {
    showError("Please select an image.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analyzing...";
  result.innerHTML = `<div class="loading">Analyzing image…</div>`;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.detail || "Prediction failed.");
    }

    const confidence = (payload.confidence * 100).toFixed(2);
    const fakeProbability = (payload.fake_probability * 100).toFixed(2);
    result.innerHTML = `
      <div class="prediction ${payload.class === "Real" ? "real" : "ai"}">
        <span class="result-label">Experimental prediction</span>
        <h2>${payload.class}</h2>
        <div class="probability-row">
          <div>
            <strong>${confidence}%</strong>
            <span>Predicted-class confidence</span>
          </div>
          <div>
            <strong>${fakeProbability}%</strong>
            <span>AI-generated probability</span>
          </div>
        </div>
        <p><strong>Model:</strong> ${payload.model_version}</p>
        <ul>${payload.limitations.map((item) => `<li>${item}</li>`).join("")}</ul>
      </div>
    `;
  } catch (error) {
    showError(error.message);
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze image";
  }
});

loadModelInfo();
