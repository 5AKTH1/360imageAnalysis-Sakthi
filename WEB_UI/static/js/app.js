/**
 * MUMMAS 360 AI & Traffic Analytics - Frontend Application Logic
 */

document.addEventListener("DOMContentLoaded", () => {
  // Global State
  const state = {
    activeTab: "tab-traffic",
    activeJobId: null,
    jobPollTimer: null,
    currentBrowsePath: "drives",
    modalTargetInputId: null,
    selectedModalPath: null,
    activeRunData: null,
    validationDebounceTimers: {},
  };

  // ============================================================================
  // 1. Navigation & Tab Switching
  // ============================================================================
  const navTabs = document.querySelectorAll(".nav-tab");
  const tabContents = document.querySelectorAll(".tab-content");

  navTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const targetId = tab.getAttribute("data-tab");
      switchTab(targetId);
    });
  });

  function switchTab(tabId) {
    navTabs.forEach((t) => t.classList.toggle("active", t.getAttribute("data-tab") === tabId));
    tabContents.forEach((c) => c.classList.toggle("active", c.id === tabId));
    state.activeTab = tabId;

    if (tabId === "tab-results") {
      loadResultsRuns();
    }
  }

  // ============================================================================
  // 2. Preset Chips (Duration, FPS) & Resolution Selectors
  // ============================================================================
  document.querySelectorAll(".preset-chips").forEach((group) => {
    const targetInputId = group.getAttribute("data-target");
    const targetInput = document.getElementById(targetInputId);
    const chips = group.querySelectorAll(".chip");

    chips.forEach((chip) => {
      chip.addEventListener("click", () => {
        chips.forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        if (targetInput) {
          targetInput.value = chip.getAttribute("data-val");
        }
      });
    });

    if (targetInput) {
      targetInput.addEventListener("input", () => {
        chips.forEach((c) => {
          c.classList.toggle("active", c.getAttribute("data-val") === targetInput.value);
        });
      });
    }
  });

  // Resolution selector cards
  document.querySelectorAll(".res-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.querySelectorAll(".res-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      const radio = card.querySelector('input[type="radio"]');
      if (radio) radio.checked = true;
    });
  });

  // ============================================================================
  // 3. Real-Time Path Validation & Diagnostic Feedback
  // ============================================================================
  const pathInputs = document.querySelectorAll(".path-input");

  pathInputs.forEach((input) => {
    const pipelineType = input.getAttribute("data-pipeline") || "traffic";
    const diagBoxId = input.id.replace("-input-path", "-diagnostic");
    const diagBox = document.getElementById(diagBoxId);

    input.addEventListener("input", () => {
      const val = input.value.trim();
      clearTimeout(state.validationDebounceTimers[input.id]);

      if (!val) {
        if (diagBox) {
          diagBox.className = "diagnostic-box";
          diagBox.innerHTML = '<div class="diag-placeholder">Enter or browse a path above to verify folder structure.</div>';
        }
        return;
      }

      state.validationDebounceTimers[input.id] = setTimeout(() => {
        validatePath(val, pipelineType, diagBox, input);
      }, 350);
    });
  });

  async function validatePath(pathStr, pipelineType, diagBox, inputElem) {
    if (!diagBox) return;

    diagBox.className = "diagnostic-box";
    diagBox.innerHTML = '<div class="diag-placeholder">⏳ Checking filesystem & validating camera structure...</div>';

    try {
      const res = await fetch("/api/validate-path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: pathStr, pipeline_type: pipelineType }),
      });
      const data = await res.json();
      renderValidationResult(data, diagBox, inputElem);
    } catch (err) {
      diagBox.className = "diagnostic-box diag-error";
      diagBox.innerHTML = `<div class="diag-header">⚠️ Error contacting validation service</div><div>${err.message}</div>`;
    }
  }

  function renderValidationResult(diag, container, inputElem) {
    container.innerHTML = "";

    if (diag.valid) {
      container.className = "diagnostic-box diag-success";

      let metaHtml = "";
      if (diag.type === "multi_lens_360") {
        const d = diag.detected || {};
        metaHtml = `
          <div class="diag-meta-grid">
            <div class="diag-meta-item"><span class="meta-label">Lenses</span><span class="meta-val">6 / 6 OK</span></div>
            <div class="diag-meta-item"><span class="meta-label">Resolution</span><span class="meta-val">${d.lens_resolution || "1920x1920"}</span></div>
            <div class="diag-meta-item"><span class="meta-label">Avg Duration</span><span class="meta-val">${d.avg_duration_sec || 0}s</span></div>
            <div class="diag-meta-item"><span class="meta-label">IMU GPS</span><span class="meta-val">${d.imu_gps_synced ? "Synced (" + d.imu_telemetry_points + " pts)" : "Not Found"}</span></div>
          </div>
        `;
      } else if (diag.type === "video_file") {
        const d = diag.detected || {};
        metaHtml = `
          <div class="diag-meta-grid">
            <div class="diag-meta-item"><span class="meta-label">Resolution</span><span class="meta-val">${d.resolution}</span></div>
            <div class="diag-meta-item"><span class="meta-label">Framerate</span><span class="meta-val">${d.fps} FPS</span></div>
            <div class="diag-meta-item"><span class="meta-label">Duration</span><span class="meta-val">${d.duration_sec}s</span></div>
            <div class="diag-meta-item"><span class="meta-label">Format</span><span class="meta-val">${d.is_panoramic ? "Panoramic 360°" : "Standard Video"}</span></div>
          </div>
        `;
      } else if (diag.type === "session_parent_folder") {
        container.className = "diagnostic-box diag-warning";
        const sessions = diag.detected.sessions || [];
        const sessionPills = sessions
          .map(
            (s) =>
              `<button type="button" class="chip sub-run-pick-btn" data-run="${s}">${s}</button>`
          )
          .join(" ");

        container.innerHTML = `
          <div class="diag-header">📁 Parent Run Directory Detected (${diag.detected.sub_sessions_count} sessions)</div>
          <div style="font-size: 0.78rem; color: #fbbf24; margin-bottom: 0.4rem;">Click a specific run below to select it directly:</div>
          <div class="preset-chips" style="max-height: 90px; overflow-y: auto;">${sessionPills}</div>
        `;

        container.querySelectorAll(".sub-run-pick-btn").forEach((btn) => {
          btn.addEventListener("click", () => {
            const chosen = btn.getAttribute("data-run");
            const cleanParent = inputElem.value.trim().replace(/[\\/]+$/, "");
            inputElem.value = `${cleanParent}\\${chosen}`;
            inputElem.dispatchEvent(new Event("input"));
          });
        });
        return;
      }

      container.innerHTML = `
        <div class="diag-header">✅ ${diag.message}</div>
        ${metaHtml}
      `;
    } else {
      container.className = "diagnostic-box diag-error";
      let issuesHtml = "";
      if (diag.issues && diag.issues.length) {
        issuesHtml = `<ul class="diag-issues-list">${diag.issues.map((iss) => `<li>${iss}</li>`).join("")}</ul>`;
      }

      let suggestionsHtml = "";
      if (diag.suggestions && diag.suggestions.length) {
        suggestionsHtml = `<ul class="diag-suggestions-list">${diag.suggestions.map((sug) => `<li>💡 ${sug}</li>`).join("")}</ul>`;
      }

      container.innerHTML = `
        <div class="diag-header">❌ ${diag.message}</div>
        ${issuesHtml}
        ${suggestionsHtml}
      `;
    }
  }

  // ============================================================================
  // 4. File & Folder Explorer Modal
  // ============================================================================
  const modal = document.getElementById("browser-modal");
  const modalTree = document.getElementById("browser-tree");
  const modalBreadcrumbs = document.getElementById("browser-breadcrumbs");
  const modalSelectedPath = document.getElementById("modal-selected-path");
  const btnCloseModal = document.getElementById("btn-close-modal");
  const btnModalCancel = document.getElementById("btn-modal-cancel");
  const btnModalSelect = document.getElementById("btn-modal-select");

  document.querySelectorAll(".browse-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.modalTargetInputId = btn.getAttribute("data-target");
      const currentVal = document.getElementById(state.modalTargetInputId)?.value.trim();
      openBrowserModal(currentVal || "drives");
    });
  });

  function openBrowserModal(initialPath) {
    modal.classList.remove("hidden");
    state.selectedModalPath = initialPath === "drives" ? null : initialPath;
    modalSelectedPath.textContent = state.selectedModalPath || "None";
    loadDirectory(initialPath);
  }

  function closeBrowserModal() {
    modal.classList.add("hidden");
    state.modalTargetInputId = null;
    state.selectedModalPath = null;
  }

  btnCloseModal.addEventListener("click", closeBrowserModal);
  btnModalCancel.addEventListener("click", closeBrowserModal);

  btnModalSelect.addEventListener("click", () => {
    if (state.selectedModalPath && state.modalTargetInputId) {
      const input = document.getElementById(state.modalTargetInputId);
      if (input) {
        input.value = state.selectedModalPath;
        input.dispatchEvent(new Event("input"));
      }
    }
    closeBrowserModal();
  });

  async function loadDirectory(pathStr) {
    modalTree.innerHTML = '<div class="loading-state">⏳ Loading folders...</div>';

    try {
      const url = pathStr === "drives" || !pathStr ? "/api/browse-directory?path=drives" : `/api/browse-directory?path=${encodeURIComponent(pathStr)}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      renderDirectoryTree(data);
    } catch (err) {
      modalTree.innerHTML = `<div class="diag-error" style="padding: 1rem;">⚠️ Could not read directory: ${err.message}</div>`;
    }
  }

  function renderDirectoryTree(data) {
    modalTree.innerHTML = "";

    // Breadcrumbs
    modalBreadcrumbs.innerHTML = "";
    const compBtn = document.createElement("button");
    compBtn.className = "crumb-btn";
    compBtn.textContent = "💻 Drives";
    compBtn.onclick = () => loadDirectory("drives");
    modalBreadcrumbs.appendChild(compBtn);

    if (data.current_path) {
      const parts = data.current_path.split(/[\\/]/).filter(Boolean);
      let cumPath = "";
      parts.forEach((p, idx) => {
        cumPath = idx === 0 && p.includes(":") ? `${p}\\` : `${cumPath}\\${p}`;
        const b = document.createElement("button");
        b.className = "crumb-btn";
        b.textContent = p;
        const targetP = cumPath;
        b.onclick = () => loadDirectory(targetP);
        modalBreadcrumbs.appendChild(b);
      });
    }

    // Drives listing
    if (data.drives && data.drives.length) {
      data.drives.forEach((drv) => {
        const item = document.createElement("div");
        item.className = "tree-item";
        item.innerHTML = `<span class="tree-icon">💾</span> <strong>Drive (${drv})</strong>`;
        item.onclick = () => {
          state.selectedModalPath = drv;
          modalSelectedPath.textContent = drv;
          loadDirectory(drv);
        };
        modalTree.appendChild(item);
      });
      return;
    }

    // Parent folder navigation
    if (data.parent_path) {
      const upItem = document.createElement("div");
      upItem.className = "tree-item";
      upItem.innerHTML = `<span class="tree-icon">⤴️</span> <em>.. (Up to Parent)</em>`;
      upItem.onclick = () => loadDirectory(data.parent_path);
      modalTree.appendChild(upItem);
    }

    // Folders
    if (data.folders) {
      data.folders.forEach((f) => {
        const full = `${data.current_path}\\${f}`;
        const item = document.createElement("div");
        item.className = "tree-item";
        item.innerHTML = `<span class="tree-icon">📁</span> <span>${f}</span>`;
        item.onclick = () => {
          state.selectedModalPath = full;
          modalSelectedPath.textContent = full;
          document.querySelectorAll(".tree-item").forEach((it) => it.classList.remove("selected"));
          item.classList.add("selected");
        };
        item.ondblclick = () => loadDirectory(full);
        modalTree.appendChild(item);
      });
    }

    // Files (videos, csv)
    if (data.files) {
      data.files.forEach((f) => {
        const full = `${data.current_path}\\${f}`;
        const item = document.createElement("div");
        item.className = "tree-item";
        const icon = f.endsWith(".mp4") ? "📹" : f.endsWith(".csv") ? "📊" : "📄";
        item.innerHTML = `<span class="tree-icon">${icon}</span> <span style="color: #cbd5e1;">${f}</span>`;
        item.onclick = () => {
          state.selectedModalPath = full;
          modalSelectedPath.textContent = full;
          document.querySelectorAll(".tree-item").forEach((it) => it.classList.remove("selected"));
          item.classList.add("selected");
        };
        modalTree.appendChild(item);
      });
    }

    if (!data.folders?.length && !data.files?.length) {
      modalTree.innerHTML = '<div style="padding: 1rem; color: #64748b;">(Folder is empty)</div>';
    }
  }

  // ============================================================================
  // 5. Job Execution Engine & Live Streaming Drawer
  // ============================================================================
  const drawer = document.getElementById("execution-drawer");
  const jobStatusBadge = document.getElementById("job-status-badge");
  const jobTitleDisplay = document.getElementById("job-title-display");
  const jobProgressFill = document.getElementById("job-progress-fill");
  const jobProgressText = document.getElementById("job-progress-text");
  const jobElapsedText = document.getElementById("job-elapsed-text");
  const terminalOutput = document.getElementById("terminal-output");
  const btnCancelJob = document.getElementById("btn-cancel-job");
  const btnViewResultsShortcut = document.getElementById("btn-view-results-shortcut");
  const btnClearTerm = document.getElementById("btn-clear-term");
  const btnToggleTerminal = document.getElementById("btn-toggle-terminal");
  const terminalWrapper = document.getElementById("terminal-wrapper");

  btnClearTerm.addEventListener("click", () => {
    terminalOutput.innerHTML = '<div class="term-line info">[SYSTEM] Terminal cleared.</div>';
  });

  btnToggleTerminal.addEventListener("click", () => {
    terminalWrapper.classList.toggle("hidden");
  });

  btnCancelJob.addEventListener("click", async () => {
    if (!state.activeJobId) return;
    try {
      await fetch(`/api/cancel-job/${state.activeJobId}`, { method: "POST" });
      appendTermLine("warn", "[SYSTEM] Cancellation requested...");
    } catch (e) {
      appendTermLine("error", `[ERROR] Failed to cancel: ${e.message}`);
    }
  });

  btnViewResultsShortcut.addEventListener("click", () => {
    switchTab("tab-results");
  });

  function appendTermLine(type, text) {
    const line = document.createElement("div");
    line.className = `term-line ${type}`;
    line.textContent = text;
    terminalOutput.appendChild(line);
    terminalOutput.scrollTop = terminalOutput.scrollHeight;
  }

  // Hook up pipeline form submissions
  setupPipelineForm("traffic-form", "traffic", () => ({
    input_path: document.getElementById("traffic-input-path").value.trim(),
    output_path: document.getElementById("traffic-output-path").value.trim() || null,
    duration: document.getElementById("traffic-duration").value.trim() || "all",
    fps: parseFloat(document.getElementById("traffic-fps").value) || 10,
    save_video: document.getElementById("traffic-save-video").checked,
  }));

  setupPipelineForm("compress-form", "compress", () => {
    const activeRes = document.querySelector('input[name="res-choice"]:checked')?.value || "1080p";
    return {
      input_path: document.getElementById("compress-input-path").value.trim(),
      output_path: document.getElementById("compress-output-path").value.trim() || null,
      resolution: activeRes,
    };
  });

  setupPipelineForm("master-form", "pipeline_master", () => ({
    input_path: document.getElementById("master-input-path").value.trim(),
    output_path: document.getElementById("master-output-path").value.trim() || null,
    model_path: document.getElementById("master-model-path").value.trim() || null,
    confidence: parseFloat(document.getElementById("master-conf").value) || 0.25,
    duration: document.getElementById("master-duration").value.trim() || "all",
    fps: parseFloat(document.getElementById("master-fps").value) || 10,
    save_video: true,
  }));

  setupPipelineForm("uvh26-form", "uvh26", () => ({
    input_path: document.getElementById("uvh26-input-path").value.trim(),
    output_path: document.getElementById("uvh26-output-path").value.trim() || null,
    confidence: parseFloat(document.getElementById("uvh26-conf").value) || 0.25,
    duration: document.getElementById("uvh26-duration").value.trim() || "all",
    save_video: true,
  }));

  function setupPipelineForm(formId, pipelineType, getPayloadFn) {
    const form = document.getElementById(formId);
    if (!form) return;

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = { pipeline_type: pipelineType, ...getPayloadFn() };

      if (!payload.input_path) {
        alert("Please enter a valid input path.");
        return;
      }

      // UI state reset
      terminalOutput.innerHTML = "";
      appendTermLine("info", `[SYSTEM] Submitting task: ${pipelineType}...`);
      jobStatusBadge.className = "status-badge status-running";
      jobStatusBadge.textContent = "Starting";
      jobTitleDisplay.textContent = `Initializing ${pipelineType.toUpperCase()} Pipeline...`;
      jobProgressFill.style.width = "0%";
      jobProgressText.textContent = "0%";
      btnCancelJob.classList.remove("hidden");
      btnViewResultsShortcut.classList.add("hidden");

      try {
        const res = await fetch("/api/run-pipeline", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });

        if (!res.ok) {
          const errData = await res.json();
          throw new Error(errData.validation?.message || errData.error || `HTTP ${res.status}`);
        }

        const data = await res.json();
        state.activeJobId = data.job_id;
        jobTitleDisplay.textContent = `Running ${pipelineType.toUpperCase()} (ID: ${data.job_id})`;
        startPollingJob(data.job_id);
      } catch (err) {
        jobStatusBadge.className = "status-badge status-failed";
        jobStatusBadge.textContent = "Failed";
        jobTitleDisplay.textContent = "Launch failed";
        btnCancelJob.classList.add("hidden");
        appendTermLine("error", `[LAUNCH ERROR] ${err.message}`);
      }
    });
  }

  function startPollingJob(jobId) {
    clearInterval(state.jobPollTimer);
    let lastLogCount = 0;

    state.jobPollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/job-status/${jobId}`);
        if (!res.ok) return;
        const job = await res.json();

        // Update progress
        const prog = job.progress || 0;
        jobProgressFill.style.width = `${prog}%`;
        jobProgressText.textContent = `${prog}%`;
        jobElapsedText.textContent = `${job.elapsed_seconds}s elapsed`;

        // Update logs
        if (job.latest_logs && job.latest_logs.length > lastLogCount) {
          const newLines = job.latest_logs.slice(lastLogCount);
          newLines.forEach((l) => {
            const type = l.includes("[ERROR]") || l.includes("Traceback") ? "error" : l.includes("[SUCCESS]") || l.includes("[DONE]") ? "success" : "info";
            appendTermLine(type, l);
          });
          lastLogCount = job.latest_logs.length;
        }

        // Status update
        if (job.status === "completed") {
          clearInterval(state.jobPollTimer);
          jobStatusBadge.className = "status-badge status-completed";
          jobStatusBadge.textContent = "Completed";
          jobProgressFill.style.width = "100%";
          jobProgressText.textContent = "100%";
          btnCancelJob.classList.add("hidden");
          btnViewResultsShortcut.classList.remove("hidden");
          appendTermLine("success", `[SYSTEM] Job ${jobId} finished successfully!`);
          loadResultsRuns();
        } else if (job.status === "failed" || job.status === "cancelled") {
          clearInterval(state.jobPollTimer);
          jobStatusBadge.className = "status-badge status-failed";
          jobStatusBadge.textContent = job.status.toUpperCase();
          btnCancelJob.classList.add("hidden");
          appendTermLine("error", `[SYSTEM] Job terminated with status: ${job.status}`);
        }
      } catch (err) {
        console.error("Poll error", err);
      }
    }, 1200);
  }

  // ============================================================================
  // 6. Results & Media Dashboard
  // ============================================================================
  const runsListContainer = document.getElementById("runs-list-container");
  const noRunSelected = document.getElementById("no-run-selected");
  const runActiveView = document.getElementById("run-active-view");
  const activeRunTitle = document.getElementById("active-run-title");
  const activeRunPath = document.getElementById("active-run-path");
  const activeRunBadges = document.getElementById("active-run-badges");
  const runMetricsGrid = document.getElementById("run-metrics-grid");
  const btnRefreshRuns = document.getElementById("btn-refresh-runs");
  const runsSearch = document.getElementById("runs-search");

  const resultsVideoPlayer = document.getElementById("results-video-player");
  const videoEmpty = document.getElementById("video-empty");
  const csvFileSelector = document.getElementById("csv-file-selector");
  const csvRowCount = document.getElementById("csv-row-count");
  const csvThead = document.getElementById("csv-thead");
  const csvTbody = document.getElementById("csv-tbody");
  const jsonRawContent = document.getElementById("json-raw-content");

  btnRefreshRuns.addEventListener("click", loadResultsRuns);

  runsSearch.addEventListener("input", () => {
    const q = runsSearch.value.toLowerCase();
    document.querySelectorAll(".run-item").forEach((it) => {
      const name = it.getAttribute("data-name").toLowerCase();
      it.style.display = name.includes(q) ? "block" : "none";
    });
  });

  // Results sub-tabs
  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".subtab-content").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      const targetSub = btn.getAttribute("data-subtab");
      document.getElementById(targetSub)?.classList.add("active");
    });
  });

  async function loadResultsRuns() {
    runsListContainer.innerHTML = '<div class="loading-state">Loading runs...</div>';

    try {
      const res = await fetch("/api/list-outputs");
      const data = await res.json();
      renderRunsList(data.runs || []);
      const countBadge = document.getElementById("results-count-badge");
      if (countBadge) countBadge.textContent = `${data.runs?.length || 0} Runs`;
    } catch (err) {
      runsListContainer.innerHTML = `<div class="diag-error">Failed to load runs: ${err.message}</div>`;
    }
  }

  function renderRunsList(runs) {
    runsListContainer.innerHTML = "";

    if (!runs.length) {
      runsListContainer.innerHTML = '<div style="padding: 1rem; color: #64748b; font-size: 0.85rem;">No completed runs found yet. Execute a pipeline first!</div>';
      return;
    }

    runs.forEach((run) => {
      const item = document.createElement("div");
      item.className = "run-item";
      item.setAttribute("data-name", run.run_name);

      const hasVideo = run.files.some((f) => f.ext === ".mp4");
      const hasCsv = run.files.some((f) => f.ext === ".csv");

      item.innerHTML = `
        <div class="run-item-title">${run.run_name}</div>
        <div class="run-item-meta">
          <span>${run.files.length} deliverables</span>
          <span>${hasVideo ? "🎬 Video" : ""} ${hasCsv ? "📊 Data" : ""}</span>
        </div>
      `;

      item.addEventListener("click", () => {
        document.querySelectorAll(".run-item").forEach((it) => it.classList.remove("active"));
        item.classList.add("active");
        displayRunDetails(run);
      });

      runsListContainer.appendChild(item);
    });

    // Auto-select first run if none selected
    if (!state.activeRunData && runs.length) {
      runsListContainer.children[0].click();
    }
  }

  async function displayRunDetails(run) {
    state.activeRunData = run;
    noRunSelected.classList.add("hidden");
    runActiveView.classList.remove("hidden");

    activeRunTitle.textContent = run.run_name;
    activeRunPath.textContent = run.full_path;

    // Badges
    activeRunBadges.innerHTML = run.files
      .map((f) => `<span class="tag">${f.ext.toUpperCase().replace(".", "")} (${f.size_mb} MB)</span>`)
      .join(" ");

    // Check for JSON summary
    const jsonFile = run.files.find((f) => f.name.endsWith(".json"));
    if (jsonFile) {
      try {
        const jRes = await fetch(`/api/read-file-data?relative_path=${encodeURIComponent(jsonFile.relative_path)}`);
        const jData = await jRes.json();
        renderRunMetrics(jData.data);
        jsonRawContent.textContent = JSON.stringify(jData.data, null, 2);
      } catch (e) {
        jsonRawContent.textContent = "(Could not parse JSON summary)";
      }
    } else {
      runMetricsGrid.innerHTML = "";
      jsonRawContent.textContent = "(No JSON summary file found in this run directory)";
    }

    // Check for MP4 Video
    const videoFile = run.files.find((f) => f.ext === ".mp4");
    if (videoFile) {
      resultsVideoPlayer.src = `/media/${videoFile.relative_path}`;
      resultsVideoPlayer.classList.remove("hidden");
      videoEmpty.classList.add("hidden");
    } else {
      resultsVideoPlayer.src = "";
      resultsVideoPlayer.classList.add("hidden");
      videoEmpty.classList.remove("hidden");
    }

    // Check for CSV files
    const csvFiles = run.files.filter((f) => f.ext === ".csv");
    csvFileSelector.innerHTML = "";
    if (csvFiles.length) {
      csvFiles.forEach((cf) => {
        const opt = document.createElement("option");
        opt.value = cf.relative_path;
        opt.textContent = `${cf.name} (${cf.size_mb} MB)`;
        csvFileSelector.appendChild(opt);
      });
      loadCsvTable(csvFiles[0].relative_path);
    } else {
      csvFileSelector.innerHTML = '<option value="">No CSV files in run</option>';
      csvThead.innerHTML = "";
      csvTbody.innerHTML = '<tr><td colspan="4" style="text-align: center; color: #64748b;">No CSV data files available.</td></tr>';
      csvRowCount.textContent = "";
    }
  }

  function renderRunMetrics(summary) {
    if (!summary) {
      runMetricsGrid.innerHTML = "";
      return;
    }

    const cards = [];
    if (summary.total_unique_vehicles !== undefined) {
      cards.push({ label: "Total Vehicles", val: summary.total_unique_vehicles, color: "#38bdf8" });
    }
    if (summary.class_breakdown) {
      const cb = summary.class_breakdown;
      cards.push({ label: "Cars", val: cb.car || 0, color: "#34d399" });
      cards.push({ label: "Auto-Rickshaws", val: cb.auto || 0, color: "#fbbf24" });
      cards.push({ label: "Trucks / Heavy", val: (cb.truck || 0) + (cb.bus || 0), color: "#f87171" });
      cards.push({ label: "Motorcycles", val: cb.motorcycle || 0, color: "#c084fc" });
    }
    if (summary.average_kinematic_speed_kmh !== undefined) {
      cards.push({ label: "Avg Speed (km/h)", val: summary.average_kinematic_speed_kmh.toFixed(1), color: "#38bdf8" });
    }
    if (summary.dominant_congestion_state) {
      cards.push({ label: "Congestion State", val: summary.dominant_congestion_state.toUpperCase(), color: "#f59e0b" });
    }

    runMetricsGrid.innerHTML = cards
      .map(
        (c) => `
        <div class="stat-card">
          <span class="stat-val" style="color: ${c.color};">${c.val}</span>
          <span class="stat-lbl">${c.label}</span>
        </div>
      `
      )
      .join("");
  }

  csvFileSelector.addEventListener("change", () => {
    const chosen = csvFileSelector.value;
    if (chosen) loadCsvTable(chosen);
  });

  async function loadCsvTable(relPath) {
    csvThead.innerHTML = '<tr><th>Loading table...</th></tr>';
    csvTbody.innerHTML = '';

    try {
      const res = await fetch(`/api/read-file-data?relative_path=${encodeURIComponent(relPath)}`);
      const data = await res.json();

      if (data.format === "csv") {
        csvRowCount.textContent = `Showing first ${data.rows.length} rows`;

        // Render header
        csvThead.innerHTML = `<tr>${data.header.map((h) => `<th>${h}</th>`).join("")}</tr>`;

        // Render rows
        csvTbody.innerHTML = data.rows
          .map((r) => `<tr>${r.map((cell) => `<td>${cell}</td>`).join("")}</tr>`)
          .join("");
      }
    } catch (err) {
      csvThead.innerHTML = '<tr><th>Error loading CSV</th></tr>';
      csvTbody.innerHTML = `<tr><td>${err.message}</td></tr>`;
    }
  }

  // Check initial engine heartbeat
  fetch("/api/browse-directory?path=drives")
    .then(() => {
      const el = document.getElementById("engine-status");
      if (el) el.textContent = "Engine Connected (Localhost:8000)";
    })
    .catch(() => {
      const el = document.getElementById("engine-status");
      if (el) {
        el.textContent = "Engine Offline";
        el.parentElement.className = "status-indicator offline";
      }
    });
});
