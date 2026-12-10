const form = document.querySelector("#upload-form");
const result = document.querySelector("#result");
const dropZone = document.querySelector("#drop-zone");
const fileInput = document.querySelector("#image");
const preview = document.querySelector("#preview");
const previewWrap = document.querySelector("#preview-wrap");
const analyzeButton = document.querySelector("#analyze-button");
const resetButton = document.querySelector("#reset-button");

const ALLOWED_MIME_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/bmp",
  "image/x-ms-bmp",
  "image/x-bmp",
  "image/tiff",
  "image/webp",
]);
const ALLOWED_EXTENSION_PATTERN = /\.(png|jpe?g|bmp|tiff?|webp)$/i;
const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

let selectedFile = null;
let currentObjectUrl = null;

function revokePreviewUrl() {
  if (currentObjectUrl) {
    URL.revokeObjectURL(currentObjectUrl);
    currentObjectUrl = null;
  }
}

function isSupportedImageFile(file) {
  if (file.type) {
    return ALLOWED_MIME_TYPES.has(file.type.toLowerCase());
  }
  return ALLOWED_EXTENSION_PATTERN.test(file.name || "");
}

function setSelectedFile(file) {
  if (!file) return;
  if (!isSupportedImageFile(file)) {
    showError("Unsupported file type. Use PNG, JPEG, BMP, TIFF, or WebP.");
    return;
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    showError("The image exceeds the 15 MB upload limit.");
    return;
  }

  revokePreviewUrl();
  selectedFile = file;
  currentObjectUrl = URL.createObjectURL(file);
  preview.src = currentObjectUrl;
  previewWrap.hidden = false;
  analyzeButton.disabled = false;
  resetButton.disabled = false;
  result.replaceChildren();
}

function showError(message) {
  const box = document.createElement("div");
  box.className = "error";
  box.textContent = message;
  result.replaceChildren(box);
}

function showLoading(message) {
  const box = document.createElement("div");
  box.className = "loading";
  box.textContent = message;
  result.replaceChildren(box);
}

function createProbabilityCard(valueText, labelText) {
  const wrapper = document.createElement("div");
  const strong = document.createElement("strong");
  strong.textContent = valueText;
  const span = document.createElement("span");
  span.textContent = labelText;
  wrapper.append(strong, span);
  return wrapper;
}

function isValidPredictionPayload(payload) {
  return (
    payload !== null &&
    typeof payload === "object" &&
    !Array.isArray(payload) &&
    (payload.class === "Real" || payload.class === "AI-generated") &&
    typeof payload.confidence === "number" &&
    Number.isFinite(payload.confidence) &&
    payload.confidence >= 0 &&
    payload.confidence <= 1 &&
    typeof payload.fake_probability === "number" &&
    Number.isFinite(payload.fake_probability) &&
    payload.fake_probability >= 0 &&
    payload.fake_probability <= 1
  );
}

function renderPrediction(payload) {
  const predictedClass = typeof payload.class === "string" ? payload.class : "Unknown";
  const confidenceValue = Number(payload.confidence);
  const fakeProbValue = Number(payload.fake_probability);
  const confidence = Number.isFinite(confidenceValue) ? (confidenceValue * 100).toFixed(2) : "0.00";
  const fakeProbability = Number.isFinite(fakeProbValue) ? (fakeProbValue * 100).toFixed(2) : "0.00";

  const container = document.createElement("div");
  container.className = `prediction ${predictedClass === "Real" ? "real" : "ai"}`;

  const badge = document.createElement("span");
  badge.className = "result-label";
  badge.textContent = "Experimental prediction";

  const heading = document.createElement("h2");
  heading.textContent = predictedClass;

  const probRow = document.createElement("div");
  probRow.className = "probability-row";
  probRow.append(
    createProbabilityCard(`${confidence}%`, "Predicted-class confidence"),
    createProbabilityCard(`${fakeProbability}%`, "AI-generated probability")
  );

  const modelParagraph = document.createElement("p");
  const modelLabel = document.createElement("strong");
  modelLabel.textContent = "Model:";
  modelParagraph.append(modelLabel, ` ${payload.model_version ?? "Unknown"}`);

  const limitationsList = document.createElement("ul");
  const limitations = Array.isArray(payload.limitations) ? payload.limitations : [];
  for (const item of limitations) {
    const listItem = document.createElement("li");
    listItem.textContent = String(item);
    limitationsList.append(listItem);
  }

  container.append(badge, heading, probRow, modelParagraph, limitationsList);
  result.replaceChildren(container);
}

async function loadModelInfo() {
  try {
    const response = await fetch("/model");
    if (!response.ok) throw new Error("Model information unavailable.");
    const model = await response.json();
    document.querySelector(".subtitle").textContent =
      `Experimental model: ${model.model_version || "Unknown"} \u00b7 Threshold: ${model.threshold ?? "Unavailable"}`;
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
  revokePreviewUrl();
  selectedFile = null;
  fileInput.value = "";
  preview.removeAttribute("src");
  previewWrap.hidden = true;
  analyzeButton.disabled = true;
  resetButton.disabled = true;
  result.replaceChildren();
});

window.addEventListener("beforeunload", revokePreviewUrl);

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
  showLoading("Analyzing image\u2026");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    let payload = null;
    try {
      payload = await response.json();
    } catch (_) {
      payload = null;
    }

    if (!response.ok) {
      const detail = payload && typeof payload.detail === "string" ? payload.detail : "Prediction failed.";
      throw new Error(detail);
    }

    if (!isValidPredictionPayload(payload)) {
      throw new Error("Received an invalid response from the prediction server.");
    }

    renderPrediction(payload);
  } catch (error) {
    showError(error instanceof Error ? error.message : "Prediction failed.");
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze image";
  }
});

loadModelInfo();
