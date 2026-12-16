(() => {
  const defaultApiBase =
    window.location.protocol.startsWith("http") && window.location.port === "8000"
      ? window.location.origin
      : "http://127.0.0.1:8000";

  const el = {
    apiStatusDot: document.getElementById("apiStatusDot"),
    apiStatusText: document.getElementById("apiStatusText"),
    apiBaseInput: document.getElementById("apiBaseInput"),
    grokKeyInput: document.getElementById("grokKeyInput"),
    btnCheckHealth: document.getElementById("btnCheckHealth"),

    uploadStatusBadge: document.getElementById("uploadStatusBadge"),
    dropzone: document.getElementById("dropzone"),
    fileInput: document.getElementById("fileInput"),
    fileNameLabel: document.getElementById("fileNameLabel"),
    fileMetaLabel: document.getElementById("fileMetaLabel"),
    btnAnalyse: document.getElementById("btnAnalyse"),
    btnAnalyseText: document.getElementById("btnAnalyseText"),
    errorBanner: document.getElementById("errorBanner"),

    classificationFinding: document.getElementById("classificationFinding"),
    classificationSub: document.getElementById("classificationSub"),
    confidenceValue: document.getElementById("confidenceValue"),
    tbProbSub: document.getElementById("tbProbSub"),
    primaryRegionValue: document.getElementById("primaryRegionValue"),
    summaryProviderPill: document.getElementById("summaryProviderPill"),
    aiSummaryBox: document.getElementById("aiSummaryBox"),

    scanSpecTag: document.getElementById("scanSpecTag"),
    modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
    opacitySlider: document.getElementById("opacitySlider"),
    opacityVal: document.getElementById("opacityVal"),
    tauSlider: document.getElementById("tauSlider"),
    tauVal: document.getElementById("tauVal"),

    legendMaskDot: document.getElementById("legendMaskDot"),
    legendRoiDot: document.getElementById("legendRoiDot"),
    legendRoiText: document.getElementById("legendRoiText"),

    origPlaceholder: document.getElementById("origPlaceholder"),
    origImage: document.getElementById("origImage"),
    heatPlaceholder: document.getElementById("heatPlaceholder"),
    heatImage: document.getElementById("heatImage"),
    renderSpinner: document.getElementById("renderSpinner"),

    roiCardsGrid: document.getElementById("roiCardsGrid"),
    btnInspectJson: document.getElementById("btnInspectJson"),
    btnSaveQueue: document.getElementById("btnSaveQueue"),

    queueCard: document.getElementById("queueCard"),
    queueList: document.getElementById("queueList"),
    btnClearQueue: document.getElementById("btnClearQueue"),

    jsonModal: document.getElementById("jsonModal"),
    jsonPre: document.getElementById("jsonPre"),
    btnCopyJson: document.getElementById("btnCopyJson"),
    btnCloseJson: document.getElementById("btnCloseJson"),
  };

  let selectedFile = null;
  let currentResult = null;
  let currentMode = "heatmap";
  let renderTimer = null;
  const workstationQueue = [];

  el.apiBaseInput.value = defaultApiBase;

  function getApiBase() {
    return (el.apiBaseInput.value || defaultApiBase).trim().replace(/\/+$/, "");
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setError(message) {
    if (!message) {
      el.errorBanner.hidden = true;
      el.errorBanner.textContent = "";
      return;
    }
    el.errorBanner.textContent = message;
    el.errorBanner.hidden = false;
  }

  async function checkBackendHealth() {
    el.apiStatusDot.className = "brand-dot";
    el.apiStatusText.textContent = "Checking backend...";
    try {
      const res = await fetch(`${getApiBase()}/`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      el.apiStatusDot.className = data.models_loaded ? "brand-dot online" : "brand-dot offline";
      const grokLabel = data.grok_configured ? "Grok Ready" : "Grok Key Not in .env (Fallback Active)";
      el.apiStatusText.textContent = data.models_loaded
        ? `Models Loaded · ${grokLabel}`
        : "Backend Online · Models Not Loaded";
    } catch (err) {
      el.apiStatusDot.className = "brand-dot offline";
      el.apiStatusText.textContent = `Backend Unreachable (${err.message})`;
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;
    selectedFile = file;
    setError(null);
    el.fileNameLabel.textContent = file.name;
    const ext = file.name.split(".").pop().toUpperCase();
    el.fileMetaLabel.textContent = `${formatBytes(file.size)} · ${ext} Radiograph`;
    el.uploadStatusBadge.textContent = "Ready";
    el.uploadStatusBadge.className = "status-badge ready";
    el.btnAnalyse.disabled = false;
  }

  function renderRoiCards(data) {
    const tierKey = data.tier_key || "normal";
    const rois = data.rois || [];
    const grid = el.roiCardsGrid;
    grid.innerHTML = "";

    if (tierKey === "normal") {
      const confNorm = data.display_confidence ? (parseFloat(data.display_confidence) / 100).toFixed(2) : (1 - data.tb_probability).toFixed(2);
      grid.innerHTML = `
        <div class="roi-card normal">
          <div class="roi-card-top">
            <span class="roi-title"><span class="roi-dot-sm normal"></span> Bilateral Lung Fields · Clear</span>
            <span class="roi-score-tag normal">NORMAL ${confNorm}</span>
          </div>
          <div class="roi-card-bottom">
            <span>No intrapulmonary TB or infiltrate</span>
            <span class="roi-area">0.0 cm²</span>
          </div>
        </div>
        <div class="roi-card">
          <div class="roi-card-top">
            <span class="roi-title"><span class="roi-dot-sm normal"></span> Extrapulmonary Filter · Active</span>
            <span class="roi-score-tag normal">MASKED</span>
          </div>
          <div class="roi-card-bottom">
            <span>Outside-lung activations hidden</span>
            <span class="roi-area">0 shown</span>
          </div>
        </div>
      `;
      return;
    }

    const prefix = tierKey === "tb_positive" ? "TB" : "EXAM";
    if (rois.length === 0) {
      const maskConf = data.unet_mask_stats ? Number(data.unet_mask_stats.mask_confidence).toFixed(2) : "0.00";
      const tauVal = Number(el.tauSlider.value).toFixed(2);
      grid.innerHTML = `
        <div class="roi-card ${tierKey}">
          <div class="roi-card-top">
            <span class="roi-title"><span class="roi-dot-sm ${tierKey}"></span> ${data.primary_region || "Bilateral Lung Fields"}</span>
            <span class="roi-score-tag ${tierKey}">${prefix} ${Number(data.tb_probability).toFixed(2)}</span>
          </div>
          <div class="roi-card-bottom">
            <span>No focal contour exceeded τ = ${tauVal}; lower τ or inspect lung mask</span>
            <span class="roi-area">Diffuse</span>
          </div>
        </div>
        <div class="roi-card">
          <div class="roi-card-top">
            <span class="roi-title"><span class="roi-dot-sm ${tierKey}"></span> U-Net Lung Mask · Conf ${maskConf}</span>
            <span class="roi-score-tag ${tierKey}">ACTIVE</span>
          </div>
          <div class="roi-card-bottom">
            <span>Extrapulmonary activations suppressed</span>
            <span class="roi-area">0 focal ROIs</span>
          </div>
        </div>
      `;
      return;
    }
    rois.forEach((roi) => {
      const card = document.createElement("div");
      card.className = `roi-card ${tierKey}`;
      card.innerHTML = `
        <div class="roi-card-top">
          <span class="roi-title"><span class="roi-dot-sm ${tierKey}"></span> ${roi.id} · ${roi.region}</span>
          <span class="roi-score-tag ${tierKey}">${prefix} ${Number(roi.score).toFixed(2)}</span>
        </div>
        <div class="roi-card-bottom">
          <span>${roi.description}</span>
          <span class="roi-area">${Number(roi.area_cm2).toFixed(1)} cm²</span>
        </div>
      `;
      grid.appendChild(card);
    });

    if (rois.length === 1) {
      const filterCard = document.createElement("div");
      filterCard.className = "roi-card";
      filterCard.innerHTML = `
        <div class="roi-card-top">
          <span class="roi-title"><span class="roi-dot-sm ${tierKey}"></span> Extrapulmonary Filter · Active</span>
          <span class="roi-score-tag ${tierKey}">MASKED</span>
        </div>
        <div class="roi-card-bottom">
          <span>Outside-lung activations suppressed</span>
          <span class="roi-area">1 ROI shown</span>
        </div>
      `;
      grid.appendChild(filterCard);
    }
  }

  function applyResultToUI(data) {
    currentResult = data;
    const tierKey = data.tier_key || "normal";

    // Diagnostic Insights
    el.classificationFinding.textContent = data.classification_finding || data.prediction;
    el.classificationFinding.className = `classification-finding ${tierKey}`;
    el.classificationSub.textContent = data.recommendation || "";

    el.confidenceValue.textContent = data.display_confidence || data.confidence_score;
    el.tbProbSub.textContent = `TB Prob: ${(data.tb_probability * 100).toFixed(1)}% (${data.prediction})`;
    el.primaryRegionValue.textContent = data.primary_region || "Bilateral Lung Fields";

    el.aiSummaryBox.textContent = data.ai_summary || "";
    if (data.ai_summary_provider) {
      const labelMap = {
        grok: "Grok AI",
        gemini: "Gemini Fallback",
        clinical_fallback: "Clinical Fallback",
      };
      el.summaryProviderPill.textContent = labelMap[data.ai_summary_provider] || data.ai_summary_provider;
      el.summaryProviderPill.hidden = false;
    }

    // Spec & Legend
    el.scanSpecTag.textContent = `${data.image_dimensions || ""} · PA View`;
    el.legendMaskDot.className = `legend-dot mask-dot ${tierKey}`;
    el.legendRoiDot.className = `legend-dot roi-dot ${tierKey}`;
    if (tierKey === "normal") {
      el.legendRoiText.textContent = "Normal (0 Abnormal ROIs)";
    } else if (tierKey === "examination_required") {
      el.legendRoiText.textContent = "Examination Required ROI";
    } else {
      el.legendRoiText.textContent = "TB Positive ROI";
    }

    // Images
    el.origImage.src = data.original_image;
    el.origImage.hidden = false;
    el.origPlaceholder.hidden = true;

    updateDisplayedHeatmap(data);
    renderRoiCards(data);

    el.btnInspectJson.disabled = false;
    el.btnSaveQueue.disabled = false;
  }

  function updateDisplayedHeatmap(data) {
    if (
      currentMode === "contours" &&
      data.contours_only_image &&
      Number(el.opacitySlider.value) === 75 &&
      Number(el.tauSlider.value).toFixed(2) === "0.40"
    ) {
      el.heatImage.src = data.contours_only_image;
    } else if (
      currentMode === "thermal" &&
      data.thermal_only_image &&
      Number(el.opacitySlider.value) === 75 &&
      Number(el.tauSlider.value).toFixed(2) === "0.40"
    ) {
      el.heatImage.src = data.thermal_only_image;
    } else {
      el.heatImage.src = data.heatmap_image;
    }
    el.heatImage.hidden = false;
    el.heatPlaceholder.hidden = true;
  }

  async function analyseSelectedScan() {
    if (!selectedFile) return;
    setError(null);
    el.btnAnalyse.disabled = true;
    el.btnAnalyseText.textContent = "Analysing...";
    el.uploadStatusBadge.textContent = "Running";
    el.uploadStatusBadge.className = "status-badge loading";

    // Reset controls to default for fresh prediction
    currentMode = "heatmap";
    el.modeTabs.forEach((t) => {
      const active = t.dataset.mode === "heatmap";
      t.classList.toggle("active", active);
      t.setAttribute("aria-selected", String(active));
    });
    el.opacitySlider.value = "75";
    el.opacityVal.textContent = "75%";
    el.tauSlider.value = "0.40";
    el.tauVal.textContent = "0.40";

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const headers = {};
      const overrideKey = el.grokKeyInput.value.trim();
      if (overrideKey) {
        headers["X-Grok-Api-Key"] = overrideKey;
      }

      const res = await fetch(`${getApiBase()}/predict`, {
        method: "POST",
        headers,
        body: formData,
      });

      const payload = await res.json();
      if (!res.ok) {
        throw new Error(payload.detail || `Server returned ${res.status}`);
      }

      applyResultToUI(payload);
      el.uploadStatusBadge.textContent = "Complete";
      el.uploadStatusBadge.className = "status-badge done";
    } catch (err) {
      setError(`Analysis failed: ${err.message}`);
      el.uploadStatusBadge.textContent = "Error";
      el.uploadStatusBadge.className = "status-badge loading";
    } finally {
      el.btnAnalyse.disabled = false;
      el.btnAnalyseText.textContent = "Analyse Scan";
    }
  }

  async function requestDynamicRender() {
    if (!currentResult || !currentResult.scan_id) return;
    const opacity = Number(el.opacitySlider.value) / 100;
    const threshold = Number(el.tauSlider.value);

    // Fast path for exact default variants returned by /predict
    if (Math.abs(opacity - 0.75) < 0.001 && Math.abs(threshold - 0.40) < 0.001) {
      if (currentMode === "heatmap" && currentResult.heatmap_image) {
        el.heatImage.src = currentResult.heatmap_image;
        el.primaryRegionValue.textContent = currentResult.primary_region;
        renderRoiCards(currentResult);
        return;
      }
      if (currentMode === "contours" && currentResult.contours_only_image) {
        el.heatImage.src = currentResult.contours_only_image;
        el.primaryRegionValue.textContent = currentResult.primary_region;
        renderRoiCards(currentResult);
        return;
      }
      if (currentMode === "thermal" && currentResult.thermal_only_image) {
        el.heatImage.src = currentResult.thermal_only_image;
        el.primaryRegionValue.textContent = currentResult.primary_region;
        renderRoiCards(currentResult);
        return;
      }
    }

    el.renderSpinner.hidden = false;
    try {
      const res = await fetch(`${getApiBase()}/render`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scan_id: currentResult.scan_id,
          mode: currentMode,
          opacity,
          threshold,
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const rendered = await res.json();
      el.heatImage.src = rendered.heatmap_image;
      el.primaryRegionValue.textContent = rendered.primary_region;
      renderRoiCards({
        ...currentResult,
        rois: rendered.rois,
      });
    } catch (err) {
      setError(`Overlay update failed: ${err.message}`);
    } finally {
      el.renderSpinner.hidden = true;
    }
  }

  function scheduleRender() {
    clearTimeout(renderTimer);
    renderTimer = setTimeout(requestDynamicRender, 120);
  }

  function saveToQueue() {
    if (!currentResult) return;
    workstationQueue.unshift({
      savedAt: new Date().toLocaleTimeString(),
      result: currentResult,
    });
    renderQueue();
  }

  function renderQueue() {
    if (workstationQueue.length === 0) {
      el.queueCard.hidden = true;
      el.queueList.innerHTML = "";
      return;
    }
    el.queueCard.hidden = false;
    el.queueList.innerHTML = "";
    workstationQueue.forEach((entry, idx) => {
      const r = entry.result;
      const item = document.createElement("div");
      item.className = "queue-item";
      item.innerHTML = `
        <div class="queue-item-top">
          <span>${r.filename || "Scan"}</span>
          <span class="roi-score-tag ${r.tier_key}">${r.display_confidence || r.confidence_score}</span>
        </div>
        <div class="queue-item-sub">${r.prediction} · ${r.primary_region} · ${entry.savedAt}</div>
      `;
      item.addEventListener("click", () => applyResultToUI(workstationQueue[idx].result));
      el.queueList.appendChild(item);
    });
  }

  function formatSafeJson(obj) {
    const clone = JSON.parse(JSON.stringify(obj));
    ["original_image", "heatmap_image", "contours_only_image", "thermal_only_image"].forEach((k) => {
      if (typeof clone[k] === "string" && clone[k].length > 96) {
        clone[k] = `${clone[k].slice(0, 64)}... [base64 len=${clone[k].length}]`;
      }
    });
    return JSON.stringify(clone, null, 2);
  }

  // Event Listeners
  el.btnCheckHealth.addEventListener("click", checkBackendHealth);

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.fileInput.click();
    }
  });
  el.fileInput.addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));

  el.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    el.dropzone.classList.add("dragover");
  });
  el.dropzone.addEventListener("dragleave", () => el.dropzone.classList.remove("dragover"));
  el.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    el.dropzone.classList.remove("dragover");
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });

  el.btnAnalyse.addEventListener("click", analyseSelectedScan);

  el.modeTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      currentMode = tab.dataset.mode;
      el.modeTabs.forEach((t) => {
        const active = t === tab;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      requestDynamicRender();
    });
  });

  el.opacitySlider.addEventListener("input", () => {
    el.opacityVal.textContent = `${el.opacitySlider.value}%`;
    scheduleRender();
  });

  el.tauSlider.addEventListener("input", () => {
    el.tauVal.textContent = Number(el.tauSlider.value).toFixed(2);
    scheduleRender();
  });

  el.btnSaveQueue.addEventListener("click", saveToQueue);
  el.btnClearQueue.addEventListener("click", () => {
    workstationQueue.length = 0;
    renderQueue();
  });

  el.btnInspectJson.addEventListener("click", () => {
    if (!currentResult) return;
    el.jsonPre.textContent = formatSafeJson(currentResult);
    el.jsonModal.hidden = false;
  });
  el.btnCloseJson.addEventListener("click", () => {
    el.jsonModal.hidden = true;
  });
  el.jsonModal.addEventListener("click", (e) => {
    if (e.target === el.jsonModal) el.jsonModal.hidden = true;
  });
  el.btnCopyJson.addEventListener("click", async () => {
    if (!currentResult) return;
    await navigator.clipboard.writeText(formatSafeJson(currentResult));
    el.btnCopyJson.textContent = "Copied!";
    setTimeout(() => {
      el.btnCopyJson.textContent = "Copy JSON";
    }, 1500);
  });

  checkBackendHealth();
})();
