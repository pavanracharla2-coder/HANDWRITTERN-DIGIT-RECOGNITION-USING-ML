(() => {
  "use strict";

  const canvas = document.getElementById("digitCanvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  const dropZone = document.getElementById("dropZone");

  const brushSlider = document.getElementById("brushSize");
  const brushValue = document.getElementById("brushSizeValue");
  const autoPredictToggle = document.getElementById("autoPredict");

  const predictBtn = document.getElementById("predictBtn");
  const undoBtn = document.getElementById("undoBtn");
  const clearBtn = document.getElementById("clearBtn");
  const imageUpload = document.getElementById("imageUpload");

  const themeToggle = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");

  const emptyState = document.getElementById("emptyState");
  const loadingState = document.getElementById("loadingState");
  const resultState = document.getElementById("resultState");
  const errorState = document.getElementById("errorState");
  const predictedDigitEl = document.getElementById("predictedDigit");
  const confidenceTextEl = document.getElementById("confidenceText");
  const historyListEl = document.getElementById("historyList");

  const MAX_HISTORY = 5;
  const DEBOUNCE_MS = 400;

  let isDrawing = false;
  let lastPoint = null;
  let undoStack = [];
  let history = [];
  let debounceTimer = null;
  let probChart = null;
  let hasContent = false;

  // --- Theme handling ---
  function getCssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    themeIcon.textContent = theme === "dark" ? "☀️" : "🌙";
    localStorage.setItem("digit-theme", theme);
    if (probChart) {
      updateChartTheme();
    }
  }

  function initTheme() {
    const saved = localStorage.getItem("digit-theme");
    const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    applyTheme(saved || (prefersDark ? "dark" : "light"));
  }

  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    applyTheme(current === "dark" ? "light" : "dark");
  });

  // --- Canvas helpers ---
  function fillCanvasBlack() {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    hasContent = false;
  }

  function saveSnapshot() {
    if (undoStack.length >= 25) {
      undoStack.shift();
    }
    undoStack.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    undoBtn.disabled = undoStack.length === 0;
  }

  function getCanvasPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((event.clientX - rect.left) / rect.width) * canvas.width,
      y: ((event.clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function drawStroke(from, to) {
    ctx.strokeStyle = "#ffffff";
    ctx.fillStyle = "#ffffff";
    ctx.lineWidth = Number(brushSlider.value);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();

    // Draw a dot so single taps register cleanly.
    ctx.beginPath();
    ctx.arc(to.x, to.y, Number(brushSlider.value) / 2, 0, Math.PI * 2);
    ctx.fill();
  }

  function scheduleAutoPredict() {
    clearTimeout(debounceTimer);
    if (!autoPredictToggle.checked) return;
    debounceTimer = setTimeout(() => {
      if (hasContent) predictDigit();
    }, DEBOUNCE_MS);
  }

  // Pointer events support mouse, touch, and stylus uniformly.
  canvas.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    saveSnapshot();
    isDrawing = true;
    hasContent = true;
    lastPoint = getCanvasPoint(event);
    drawStroke(lastPoint, lastPoint);
    clearTimeout(debounceTimer);
  });

  canvas.addEventListener("pointermove", (event) => {
    if (!isDrawing) return;
    event.preventDefault();
    const point = getCanvasPoint(event);
    drawStroke(lastPoint, point);
    lastPoint = point;
  });

  function finishDrawing(event) {
    if (!isDrawing) return;
    isDrawing = false;
    lastPoint = null;
    if (event.pointerId !== undefined && canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
    scheduleAutoPredict();
  }

  canvas.addEventListener("pointerup", finishDrawing);
  canvas.addEventListener("pointercancel", finishDrawing);

  brushSlider.addEventListener("input", () => {
    brushValue.textContent = brushSlider.value;
  });

  // --- Undo & Clear ---
  function undo() {
    clearTimeout(debounceTimer);
    if (undoStack.length === 0) return;
    const prev = undoStack.pop();
    ctx.putImageData(prev, 0, 0);
    undoBtn.disabled = undoStack.length === 0;
    hasContent = !isCanvasEmpty();
    if (!hasContent) {
      resetUIState();
    } else if (autoPredictToggle.checked) {
      scheduleAutoPredict();
    }
  }

  function clearCanvas() {
    clearTimeout(debounceTimer);
    undoStack = [];
    undoBtn.disabled = true;
    fillCanvasBlack();
    resetUIState();
  }

  function isCanvasEmpty() {
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] > 15 || data[i + 1] > 15 || data[i + 2] > 15) {
        return false;
      }
    }
    return true;
  }

  // --- Image Upload & Drag/Drop ---
  function loadImageFile(file) {
    if (!file || !file.type.startsWith("image/")) {
      showError("Please choose a valid image file (PNG, JPG, etc.).");
      return;
    }

    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        saveSnapshot();
        // Fill with white if transparent/light background handling is delegated to backend;
        // draw image scaled to fit centered inside the 280x280 canvas.
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const scale = Math.min(canvas.width / img.width, canvas.height / img.height);
        const w = img.width * scale;
        const h = img.height * scale;
        const x = (canvas.width - w) / 2;
        const y = (canvas.height - h) / 2;
        ctx.drawImage(img, x, y, w, h);

        hasContent = true;
        predictDigit(e.target.result);
      };
      img.onerror = () => showError("Could not decode the selected image.");
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  }

  imageUpload.addEventListener("change", (event) => {
    const [file] = event.target.files;
    if (file) loadImageFile(file);
    imageUpload.value = "";
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((name) => {
    dropZone.addEventListener(name, (event) => {
      event.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (file) loadImageFile(file);
  });

  // --- Probability Chart ---
  function initChart() {
    if (typeof Chart === "undefined") return;
    const chartCanvas = document.getElementById("probChart");
    probChart = new Chart(chartCanvas, {
      type: "bar",
      data: {
        labels: ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        datasets: [
          {
            label: "Probability (%)",
            data: Array(10).fill(0),
            backgroundColor: Array(10).fill(getCssVar("--bar-muted")),
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: { duration: 250 },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (item) => `${item.raw.toFixed(1)}%`,
            },
          },
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            ticks: {
              color: getCssVar("--muted"),
              callback: (val) => `${val}%`,
              stepSize: 25,
            },
            grid: { color: getCssVar("--border") },
          },
          x: {
            ticks: { color: getCssVar("--text"), font: { weight: "600" } },
            grid: { display: false },
          },
        },
      },
    });
  }

  function updateChart(probabilities, topDigit) {
    if (!probChart) return;
    const muted = getCssVar("--bar-muted");
    const accent = getCssVar("--accent");
    probChart.data.datasets[0].data = probabilities.map((p) => p * 100);
    probChart.data.datasets[0].backgroundColor = probabilities.map((_, idx) =>
      idx === topDigit ? accent : muted
    );
    probChart.update();
  }

  function updateChartTheme() {
    if (!probChart) return;
    probChart.options.scales.y.ticks.color = getCssVar("--muted");
    probChart.options.scales.y.grid.color = getCssVar("--border");
    probChart.options.scales.x.ticks.color = getCssVar("--text");
    const data = probChart.data.datasets[0].data;
    const maxVal = Math.max(...data);
    const topIdx = maxVal > 0 ? data.indexOf(maxVal) : -1;
    const muted = getCssVar("--bar-muted");
    const accent = getCssVar("--accent");
    probChart.data.datasets[0].backgroundColor = data.map((_, idx) =>
      idx === topIdx ? accent : muted
    );
    probChart.update();
  }

  // --- UI State ---
  function setPanelState(active) {
    emptyState.classList.toggle("hidden", active !== "empty");
    loadingState.classList.toggle("hidden", active !== "loading");
    resultState.classList.toggle("hidden", active !== "result");
    errorState.classList.toggle("hidden", active !== "error");
  }

  function resetUIState() {
    setPanelState("empty");
    updateChart(Array(10).fill(0), -1);
  }

  function showError(message) {
    errorState.textContent = message;
    setPanelState("error");
  }

  function addToHistory(digit, confidence) {
    history.unshift({ digit, confidence });
    if (history.length > MAX_HISTORY) {
      history.pop();
    }
    historyListEl.innerHTML = "";
    history.forEach((entry) => {
      const li = document.createElement("li");
      li.className = "history-item";
      li.innerHTML = `<strong>${entry.digit}</strong><span>${(entry.confidence * 100).toFixed(1)}%</span>`;
      historyListEl.appendChild(li);
    });
  }

  // --- Prediction API ---
  async function predictDigit(overrideDataUrl = null) {
    if (!overrideDataUrl && isCanvasEmpty()) {
      showError("Canvas is empty. Please draw a digit first.");
      return;
    }

    const imageDataUrl = overrideDataUrl || canvas.toDataURL("image/png");
    setPanelState("loading");
    predictBtn.disabled = true;

    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageDataUrl }),
      });
      const data = await response.json();

      if (!response.ok) {
        showError(data.error || "Prediction failed. Please try again.");
        return;
      }

      predictedDigitEl.textContent = data.prediction;
      confidenceTextEl.textContent = `${(data.confidence * 100).toFixed(1)}% confidence`;
      setPanelState("result");
      updateChart(data.probabilities, data.prediction);
      addToHistory(data.prediction, data.confidence);
    } catch {
      showError("Could not reach the server. Is Flask running?");
    } finally {
      predictBtn.disabled = false;
    }
  }

  // --- Event wiring & shortcuts ---
  predictBtn.addEventListener("click", () => predictDigit());
  undoBtn.addEventListener("click", undo);
  clearBtn.addEventListener("click", clearCanvas);

  document.addEventListener("keydown", (event) => {
    const tag = event.target?.tagName?.toLowerCase();
    if (tag === "input" || tag === "textarea") return;
    if (event.key === "Enter") {
      event.preventDefault();
      predictDigit();
    } else if (event.key.toLowerCase() === "c" && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      clearCanvas();
    }
  });

  // --- Init ---
  initTheme();
  fillCanvasBlack();
  initChart();
  setPanelState("empty");
})();

