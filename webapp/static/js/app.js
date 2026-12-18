(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const POLL_INTERVAL = 1500;
  const POLL_TIMEOUT = 180000;

  function initCompare() {
    const root = $("compare");
    if (!root) return;

    const slider = $("slider");
    const beforeWrap = $("before-wrap");
    const divider = $("divider");
    if (!slider || !beforeWrap || !divider) return;

    const apply = (value) => {
      beforeWrap.style.width = value + "%";
      divider.style.left = value + "%";
    };

    apply(Number(slider.value) || 50);
    slider.addEventListener("input", (event) => apply(Number(event.target.value)));
  }

  function initUploader() {
    const form = $("upload-form");
    if (!form) return;

    const input = $("file");
    const drop = $("drop");
    const browse = $("browse");
    const preview = $("preview");
    const submitBtn = $("submit");
    const progress = $("progress");
    const errorBox = $("error");

    let selected = null;
    let busy = false;

    const showError = (message) => {
      errorBox.textContent = message;
      errorBox.hidden = false;
    };
    const clearError = () => {
      errorBox.hidden = true;
      errorBox.textContent = "";
    };

    const selectFile = (file) => {
      clearError();
      if (!file) return;
      if (!file.type || !file.type.startsWith("image/")) {
        showError("Please choose an image file.");
        return;
      }
      selected = file;
      submitBtn.disabled = false;
      preview.src = URL.createObjectURL(file);
      preview.hidden = false;
    };

    if (browse) browse.addEventListener("click", () => input.click());
    if (drop) drop.addEventListener("click", (event) => {
      if (event.target !== browse && event.target !== input) input.click();
    });

    input.addEventListener("change", () => selectFile(input.files && input.files[0]));

    ["dragenter", "dragover"].forEach((name) => {
      drop.addEventListener(name, (event) => {
        event.preventDefault();
        drop.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((name) => {
      drop.addEventListener(name, (event) => {
        event.preventDefault();
        drop.classList.remove("dragover");
      });
    });
    drop.addEventListener("drop", (event) => {
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (file) selectFile(file);
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (busy || !selected) return;

      clearError();
      busy = true;
      submitBtn.disabled = true;
      submitBtn.textContent = "Uploading…";
      progress.hidden = false;

      const body = new FormData();
      body.append("file", selected);
      const modeInput = form.querySelector('input[name="mode"]:checked');
      body.append("mode", modeInput ? modeInput.value : "enhance");

      try {
        const response = await fetch("/api/enhance", { method: "POST", body });
        const payload = await response.json().catch(() => ({}));

        if (!response.ok) {
          throw new Error(payload.detail || "Upload failed. Please try again.");
        }

        submitBtn.textContent = "Processing…";
        await poll(payload.job_id);
      } catch (error) {
        showError(error.message || "Something went wrong.");
        reset();
      }
    });

    function reset() {
      busy = false;
      progress.hidden = true;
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
          window.location.href = `/result/${jobId}`;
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

  document.addEventListener("DOMContentLoaded", () => {
    initUploader();
    initCompare();
  });
})();
