(function () {
  "use strict";

  var configEl = document.getElementById("rv-config");
  if (!configEl) return;

  var config = {};
  try {
    config = JSON.parse(configEl.textContent || "{}");
  } catch (err) {
    config = {};
  }
  var LOW_CONFIDENCE = Number(config.lowConfidenceThreshold) || 0.6;
  var MODEL_LABELS = {
    mobilenetv2: "MobileNetV2",
    resnet50: "ResNet50",
    ensemble: "Ensemble"
  };
  (config.models || []).forEach(function (m) {
    MODEL_LABELS[m.id] = m.label;
  });

  var dropzone = document.getElementById("dropzone");
  if (!dropzone) return;

  var fileInput = document.getElementById("file-input");
  var cameraInput = document.getElementById("camera-input");
  var chooseBtn = document.getElementById("choose-btn");
  var cameraBtn = document.getElementById("camera-btn");
  var analyzeBtn = document.getElementById("analyze-btn");
  var analyzeLabel = document.getElementById("analyze-label");
  var analyzeSpinner = document.getElementById("analyze-spinner");
  var previewImage = document.getElementById("preview-image");
  var dropzonePlaceholder = document.getElementById("dropzone-placeholder");
  var samplesGrid = document.getElementById("samples-grid");
  var modelRadios = Array.prototype.slice.call(
    document.querySelectorAll('input[name="model"]')
  );
  var emptyState = document.getElementById("empty-state");
  var loadingState = document.getElementById("loading-state");
  var errorBanner = document.getElementById("error-banner");
  var errorText = document.getElementById("error-text");
  var resultContent = document.getElementById("result-content");
  var predictedName = document.getElementById("predicted-name");
  var predictedConfidence = document.getElementById("predicted-confidence");
  var resultModelLabel = document.getElementById("result-model-label");
  var lowConfidenceWarning = document.getElementById("low-confidence-warning");
  var varietyNameCard = document.getElementById("variety-name-card");
  var top5Chart = document.getElementById("top5-chart");
  var top5ModelNote = document.getElementById("top5-model-note");
  var viewToggle = document.getElementById("view-toggle");
  var gradcamModelToggle = document.getElementById("gradcam-model-toggle");
  var resultImage = document.getElementById("result-image");
  var gradcamCaption = document.getElementById("gradcam-caption");
  var modelCards = document.getElementById("model-cards");

  var state = {
    file: null,
    sampleId: "",
    previewUrl: "",
    objectUrl: "",
    busy: false,
    response: null,
    activeModel: "",
    gradcamModel: "",
    view: "overlay"
  };

  function selectedRadioModel() {
    for (var i = 0; i < modelRadios.length; i++) {
      if (modelRadios[i].checked) return modelRadios[i].value;
    }
    return "mobilenetv2";
  }

  function setRadioModel(value) {
    modelRadios.forEach(function (radio) {
      radio.checked = radio.value === value;
    });
  }

  function labelFor(key) {
    return MODEL_LABELS[key] || key;
  }

  function percent(value) {
    return (Number(value) * 100).toFixed(1) + "%";
  }

  function clearError() {
    errorBanner.hidden = true;
    errorText.textContent = "";
  }

  function showError(message) {
    errorText.textContent = message;
    errorBanner.hidden = false;
  }

  function setBusy(busy) {
    state.busy = busy;
    analyzeBtn.disabled = busy || !state.previewUrl;
    if (busy) {
      analyzeSpinner.hidden = false;
      analyzeLabel.textContent = "Analyzing…";
      loadingState.hidden = false;
      emptyState.hidden = true;
    } else {
      analyzeSpinner.hidden = true;
      analyzeLabel.textContent = "Identify variety";
      loadingState.hidden = true;
    }
  }

  function resetResult() {
    state.response = null;
    state.activeModel = "";
    state.view = "overlay";
    resultContent.hidden = true;
    emptyState.hidden = false;
    clearError();
  }

  function resetSampleSelection() {
    if (!samplesGrid) return;
    samplesGrid.querySelectorAll(".sample-card.active").forEach(function (card) {
      card.classList.remove("active");
    });
  }

  function setPreview(url) {
    state.previewUrl = url;
    previewImage.src = url;
    previewImage.hidden = false;
    dropzonePlaceholder.hidden = true;
    dropzone.classList.add("has-preview");
    analyzeBtn.disabled = state.busy || !url;
  }

  function revokeObjectUrl() {
    if (state.objectUrl) {
      URL.revokeObjectURL(state.objectUrl);
      state.objectUrl = "";
    }
  }

  function useFile(file) {
    if (!file) return;
    clearError();
    var name = (file.name || "").toLowerCase();
    var typeOk =
      file.type === "image/jpeg" ||
      file.type === "image/png" ||
      name.endsWith(".jpg") ||
      name.endsWith(".jpeg") ||
      name.endsWith(".png");
    if (!typeOk) {
      showError("Unsupported file type. Please upload a JPG or PNG image.");
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      showError("That image is too large. Please upload an image under 8 MB.");
      return;
    }
    if (file.size === 0) {
      showError("That file is empty. Please choose another image.");
      return;
    }
    revokeObjectUrl();
    state.file = file;
    state.sampleId = "";
    state.objectUrl = URL.createObjectURL(file);
    setPreview(state.objectUrl);
    resetSampleSelection();
    resetResult();
  }

  function useSample(sampleId, url) {
    if (!sampleId || !url) return;
    clearError();
    revokeObjectUrl();
    state.file = null;
    state.sampleId = sampleId;
    setPreview(url);
    resetResult();
  }

  dropzone.addEventListener("click", function () {
    fileInput.click();
  });
  dropzone.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  ["dragenter", "dragover"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (event) {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach(function (evt) {
    dropzone.addEventListener(evt, function (event) {
      event.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", function (event) {
    var files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) useFile(files[0]);
  });

  chooseBtn.addEventListener("click", function () {
    fileInput.click();
  });
  cameraBtn.addEventListener("click", function () {
    cameraInput.click();
  });
  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files[0]) useFile(fileInput.files[0]);
    fileInput.value = "";
  });
  cameraInput.addEventListener("change", function () {
    if (cameraInput.files && cameraInput.files[0]) useFile(cameraInput.files[0]);
    cameraInput.value = "";
  });

  if (samplesGrid) {
    samplesGrid.addEventListener("click", function (event) {
      var card = event.target.closest(".sample-card");
      if (!card) return;
      resetSampleSelection();
      card.classList.add("active");
      useSample(card.dataset.sampleId, card.dataset.sampleUrl);
    });
  }

  modelRadios.forEach(function (radio) {
    radio.addEventListener("change", function () {
      if (!state.response) return;
      var key = selectedRadioModel();
      if (state.response.results && state.response.results[key]) {
        state.activeModel = key;
        if (key !== "ensemble") state.gradcamModel = key;
        renderResult(state.response, key);
      }
    });
  });

  analyzeBtn.addEventListener("click", function () {
    if (state.busy || !state.previewUrl) return;
    clearError();
    var model = selectedRadioModel();
    var formData = new FormData();
    formData.append("model", model);
    if (state.sampleId) {
      formData.append("sample", state.sampleId);
    } else if (state.file) {
      formData.append("image", state.file);
    } else {
      showError("No image selected. Choose a file or a sample image.");
      return;
    }

    setBusy(true);
    fetch("/api/predict", { method: "POST", body: formData })
      .then(function (response) {
        return response
          .json()
          .catch(function () {
            return { ok: false, error: "Unexpected response from the server." };
          })
          .then(function (data) {
            return { ok: response.ok, data: data };
          });
      })
      .then(function (result) {
        if (!result.ok || !result.data || result.data.ok === false) {
          throw new Error(
            (result.data && result.data.error) ||
              "Something went wrong while analyzing that image."
          );
        }
        var data = result.data;
        state.response = data;
        state.activeModel = data.selected_model;
        state.view = "overlay";
        state.gradcamModel =
          data.selected_model === "ensemble"
            ? "mobilenetv2"
            : data.selected_model;
        resultContent.hidden = false;
        emptyState.hidden = true;
        renderResult(data, state.activeModel);
      })
      .catch(function (err) {
        showError(err.message || "Network error. Please try again.");
        if (!state.response) emptyState.hidden = false;
      })
      .finally(function () {
        setBusy(false);
        if (state.response) {
          resultContent.hidden = false;
          emptyState.hidden = true;
        }
      });
  });

  function renderTop5(result) {
    top5Chart.textContent = "";
    (result.top5 || []).forEach(function (item, index) {
      var row = document.createElement("div");
      row.className = "top5-row";
      row.setAttribute("role", "listitem");

      var label = document.createElement("span");
      label.className = "top5-label";
      label.textContent = item.label;
      label.title = item.label;

      var track = document.createElement("div");
      track.className = "bar-track";
      var fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(Number(item.probability) * 100, 1) + "%";
      track.appendChild(fill);

      var value = document.createElement("span");
      value.className = "top5-value";
      value.textContent = percent(item.probability);

      row.appendChild(label);
      row.appendChild(track);
      row.appendChild(value);
      top5Chart.appendChild(row);
      if (index === 0) {
        window.requestAnimationFrame(function () {
          fill.style.width = Math.max(Number(item.probability) * 100, 1) + "%";
        });
      }
    });
    top5ModelNote.textContent = "Predicted by " + result.label;
  }

  function renderModelCards(data, activeKey) {
    modelCards.textContent = "";
    Object.keys(data.results || {}).forEach(function (key) {
      var result = data.results[key];
      var card = document.createElement("button");
      card.type = "button";
      card.className = "model-card" + (key === activeKey ? " active" : "");
      card.setAttribute("aria-pressed", key === activeKey ? "true" : "false");

      var name = document.createElement("span");
      name.className = "model-card-name";
      name.textContent = result.label;

      var top = document.createElement("span");
      top.className = "model-card-top";
      top.textContent = result.top1.label;

      var conf = document.createElement("span");
      conf.className = "model-card-conf";
      conf.textContent = percent(result.top1.probability);

      var bar = document.createElement("span");
      bar.className = "model-card-bar";
      var barFill = document.createElement("span");
      barFill.className = "model-card-bar-fill";
      barFill.style.display = "block";
      barFill.style.width = Math.max(result.top1.probability * 100, 2) + "%";
      bar.appendChild(barFill);

      card.appendChild(name);
      card.appendChild(top);
      card.appendChild(conf);
      card.appendChild(bar);

      card.addEventListener("click", function () {
        setRadioModel(key);
        state.activeModel = key;
        if (key !== "ensemble") state.gradcamModel = key;
        renderResult(data, key);
      });
      modelCards.appendChild(card);
    });
  }

  function availableGradcams(data) {
    var gradcams = data.gradcam || {};
    return ["mobilenetv2", "resnet50"].filter(function (key) {
      return Boolean(gradcams[key]);
    });
  }

  function resolveGradcamKey(data) {
    var keys = availableGradcams(data);
    if (!keys.length) return "";
    if (state.activeModel === "mobilenetv2" || state.activeModel === "resnet50") {
      return keys.indexOf(state.activeModel) !== -1 ? state.activeModel : keys[0];
    }
    return keys.indexOf(state.gradcamModel) !== -1 ? state.gradcamModel : keys[0];
  }

  function renderGradcam(data) {
    var gradcams = data.gradcam || {};
    var keys = availableGradcams(data);
    var isEnsemble = state.activeModel === "ensemble";
    gradcamModelToggle.hidden = !(isEnsemble && keys.length > 1);
    if (!gradcamModelToggle.hidden) {
      gradcamModelToggle.querySelectorAll("button").forEach(function (button) {
        var active = button.dataset.model === resolveGradcamKey(data);
        button.classList.toggle("active", active);
        button.setAttribute("aria-pressed", active ? "true" : "false");
      });
    }

    viewToggle.querySelectorAll("button").forEach(function (button) {
      var active = button.dataset.view === state.view;
      button.classList.toggle("active", active);
      button.setAttribute("aria-pressed", active ? "true" : "false");
    });

    var key = resolveGradcamKey(data);
    var overlay = key ? gradcams[key] : "";
    if (state.view === "original" || !overlay) {
      resultImage.src = state.previewUrl;
      resultImage.alt = "Analyzed rice photo (original)";
      gradcamCaption.textContent =
        state.view === "original"
          ? "Original image before explanation."
          : "Grad-CAM is not available for this model.";
    } else {
      resultImage.src = overlay;
      resultImage.alt = "Grad-CAM heatmap overlay for " + labelFor(key);
      gradcamCaption.textContent =
        "Grad-CAM for " + labelFor(key) + ": warmer regions contributed most to the prediction.";
    }
  }

  function renderResult(data, modelKey) {
    var results = data.results || {};
    var result = results[modelKey];
    if (!result) return;
    state.activeModel = modelKey;

    predictedName.textContent = result.top1.label;
    predictedConfidence.textContent = percent(result.top1.probability);
    predictedConfidence.classList.toggle(
      "low",
      result.top1.probability < (data.low_confidence_threshold || LOW_CONFIDENCE)
    );
    resultModelLabel.textContent = result.label;
    lowConfidenceWarning.hidden = !result.low_confidence;
    varietyNameCard.textContent = result.top1.label;

    renderTop5(result);
    renderModelCards(data, modelKey);
    renderGradcam(data);
  }

  viewToggle.addEventListener("click", function (event) {
    var button = event.target.closest("button[data-view]");
    if (!button || !state.response) return;
    state.view = button.dataset.view;
    renderGradcam(state.response);
  });

  gradcamModelToggle.addEventListener("click", function (event) {
    var button = event.target.closest("button[data-model]");
    if (!button || !state.response) return;
    state.gradcamModel = button.dataset.model;
    renderGradcam(state.response);
  });
})();
