(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const POLL_INTERVAL = 1500;
  const POLL_TIMEOUT = 180000;

  const MODE_HINTS = {
    auto: "Auto detects portrait, jewellery, old photo, compressed JPEG, low light, landscape, text or anime and picks the best pipeline.",
    enhance: "Balanced clean-up and detail without face restoration.",
    colour: "Colour, contrast and tone only — no resizing.",
    "4k": "Long side up to 3840 px.",
    "8k": "Long side up to 7680 px (profile limited).",
    face: "Force the portrait pipeline with face restoration.",
    denoise: "Remove noise and compression artifacts, no upscaling.",
  };

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const units = ["B", "KB", "MB", "GB"];
    let value = bytes;
    let index = 0;
    while (value >= 1024 && index < units.length - 1) {
      value /= 1024;
      index += 1;
    }
    return `${value >= 10 || index === 0 ? Math.round(value) : value.toFixed(1)} ${units[index]}`;
  }

  /* ------------------------------------------------------- before / after */
  function initCompare() {
    const root = $("compare");
    if (!root) return;

    const slider = $("slider");
    const beforeWrap = $("before-wrap");
    const divider = $("divider");

    const apply = (next) => {
      const value = Math.max(0, Math.min(100, next));
      beforeWrap.style.width = value + "%";
      divider.style.left = value + "%";
      slider.value = String(value);
    };

    const fromPointer = (clientX) => {
      const rect = root.getBoundingClientRect();
      return rect.width ? ((clientX - rect.left) / rect.width) * 100 : Number(slider.value);
    };

    apply(Number(slider.value) || 50);
    slider.addEventListener("input", () => apply(Number(slider.value)));

    root.addEventListener("pointerdown", (event) => {
      if (event.button !== 0) return;
      root.setPointerCapture(event.pointerId);
      apply(fromPointer(event.clientX));
    });
    root.addEventListener("pointermove", (event) => {
      if (root.hasPointerCapture(event.pointerId)) apply(fromPointer(event.clientX));
    });
  }

  /* --------------------------------------------------------------- uploader */
  function initUploader() {
    const form = $("upload-form");
    if (!form) return;

    const input = $("file");
    const drop = $("drop");
    const dropEmpty = $("drop-empty");
    const selectedBox = $("selected");
    const preview = $("preview");
    const fileMeta = $("file-meta");
    const submitBtn = $("submit");
    const progress = $("progress");
    const progressLabel = $("progress-label");
    const progressPct = $("progress-pct");
    const bar = $("bar");
    const errorBox = $("error");
    const modeHint = $("mode-hint");
    const maxMb = Number(form.dataset.maxMb) || 0;

    let selected = null;
    let previewUrl = null;
    let busy = false;
    let dragDepth = 0;

    let progressTimer = null;
    let progressValue = 0;
    let progressCap = 0;

    const checkedMode = () => form.querySelector('input[name="mode"]:checked');

    const setProgress = (value, label) => {
      progressValue = Math.max(0, Math.min(100, value));
      bar.style.width = progressValue + "%";
      progressPct.textContent = Math.round(progressValue) + "%";
      if (label) progressLabel.textContent = label;
    };

    const startProgress = (cap, label) => {
      progressCap = cap;
      progressLabel.textContent = label;
      if (progressTimer) return;
      progressTimer = window.setInterval(() => {
        if (progressValue >= progressCap) return;
        const step = Math.max(0.25, (progressCap - progressValue) * 0.07);
        setProgress(Math.min(progressCap, progressValue + step));
      }, 140);
    };

    const stopProgress = () => {
      window.clearInterval(progressTimer);
      progressTimer = null;
    };

    const showError = (message) => {
      errorBox.textContent = message;
      errorBox.hidden = false;
    };

    const clearError = () => {
      errorBox.hidden = true;
      errorBox.textContent = "";
    };

    const updateModeHint = () => {
      const checked = checkedMode();
      if (checked && MODE_HINTS[checked.value]) modeHint.textContent = MODE_HINTS[checked.value];
    };

    const showSelection = (hasFile) => {
      dropEmpty.hidden = hasFile;
      selectedBox.hidden = !hasFile;
      drop.classList.toggle("has-file", hasFile);
    };

    const clearSelection = () => {
      selected = null;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = null;
      preview.removeAttribute("src");
      input.value = "";
      showSelection(false);
      submitBtn.disabled = true;
      clearError();
    };

    const selectFile = (file) => {
      clearError();
      if (!file) return;
      if (file.type && !file.type.startsWith("image/")) {
        showError("Please choose an image file.");
        return;
      }
      if (maxMb && file.size > maxMb * 1024 * 1024) {
        showError(`This image is too large. Maximum is ${maxMb} MB.`);
        return;
      }
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      selected = file;
      previewUrl = URL.createObjectURL(file);
      preview.src = previewUrl;
      preview.alt = `Preview of ${file.name}`;
      $("file-name").textContent = file.name;
      fileMeta.textContent = `${formatBytes(file.size)} · ${(file.type || "image").replace("image/", "").toUpperCase()}`;
      showSelection(true);
      submitBtn.disabled = false;
    };

    form.querySelectorAll("[data-mode-desc]").forEach((node) => {
      node.textContent = MODE_HINTS[node.dataset.modeDesc] || "";
    });
    updateModeHint();

    form.addEventListener("change", (event) => {
      if (event.target.name === "mode") updateModeHint();
    });

    $("browse").addEventListener("click", (event) => {
      event.stopPropagation();
      if (!busy) input.click();
    });
    $("replace").addEventListener("click", () => {
      if (!busy) input.click();
    });
    $("clear").addEventListener("click", (event) => {
      event.stopPropagation();
      if (!busy) clearSelection();
    });

    drop.addEventListener("click", () => {
      if (!busy && !selected) input.click();
    });
    drop.addEventListener("keydown", (event) => {
      if (busy || selected || (event.key !== "Enter" && event.key !== " ")) return;
      event.preventDefault();
      input.click();
    });

    input.addEventListener("change", () => {
      selectFile(input.files[0]);
    });

    ["dragenter", "dragover"].forEach((name) => {
      drop.addEventListener(name, (event) => {
        event.preventDefault();
        if (name === "dragenter") dragDepth += 1;
        drop.classList.add("dragover");
      });
    });
    drop.addEventListener("dragleave", (event) => {
      event.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) drop.classList.remove("dragover");
    });
    drop.addEventListener("drop", (event) => {
      event.preventDefault();
      dragDepth = 0;
      drop.classList.remove("dragover");
      if (!busy) selectFile(event.dataTransfer.files[0]);
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (busy || !selected) return;

      clearError();
      busy = true;
      submitBtn.disabled = true;
      submitBtn.textContent = "Uploading…";
      progress.hidden = false;
      setProgress(0, "Uploading image");
      startProgress(12, "Uploading image");

      const body = new FormData();
      body.append("file", selected);
      const modeInput = checkedMode();
      body.append("mode", modeInput ? modeInput.value : "auto");

      try {
        const response = await fetch("/api/enhance", { method: "POST", body });
        const payload = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(payload.detail || "Upload failed. Please try again.");
        }

        submitBtn.textContent = "Enhancing…";
        startProgress(92, "Enhancing image");
        await poll(payload.job_id);
      } catch (error) {
        stopProgress();
        showError(error.message || "Something went wrong.");
        reset();
      }
    });

    function reset() {
      busy = false;
      stopProgress();
      progress.hidden = true;
      setProgress(0, "Uploading image");
      submitBtn.textContent = "Enhance image";
      submitBtn.disabled = !selected;
    }

    async function poll(jobId) {
      const started = Date.now();

      while (Date.now() - started < POLL_TIMEOUT) {
        const response = await fetch(`/api/status/${jobId}`, { cache: "no-store" });
        if (!response.ok) {
          throw new Error("Lost track of the job. Please try again.");
        }
        const data = await response.json();

        if (data.status === "done") {
          stopProgress();
          setProgress(100, "Done — opening result");
          window.setTimeout(() => {
            window.location.href = `/result/${jobId}`;
          }, 250);
          return;
        }
        if (data.status === "failed") {
          throw new Error(data.error || "The enhancement failed. Try another image.");
        }
        await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL));
      }
      throw new Error("The job is taking too long. Please try again.");
    }
  }

  /* ------------------------------------------------------ download feedback */
  function initDownload() {
    const link = $("download");
    const label = $("download-label");
    if (!link || !label) return;
    link.addEventListener("click", () => {
      label.textContent = "Download started";
      window.setTimeout(() => {
        label.textContent = "Download full resolution";
      }, 2000);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initUploader();
    initCompare();
    initDownload();
  });
})();
