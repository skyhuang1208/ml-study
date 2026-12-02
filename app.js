(function () {
  var LS_THEME = "ml_study_theme";
  var LS_STUDIED = "ml_study_completed_sections";
  var LS_QA_MODE = "ml_study_qa_mode";

  var modules = window.ML_MODULES || [];
  var sectionMap = {};
  var studiedSet = new Set();
  try {
    var savedStudied = JSON.parse(localStorage.getItem(LS_STUDIED) || "[]");
    if (Array.isArray(savedStudied)) savedStudied.forEach(function (id) { studiedSet.add(id); });
  } catch (_) {}

  var activeThread = createEmptyThread(null);
  var currentLogFilter = "all";
  var pendingSelectionQuote = "";
  var currentQaMode = "web";

  function createEmptyThread(sec) {
    return {
      id: "qa-" + Date.now() + "-" + Math.random().toString(36).slice(2, 7),
      sectionId: sec ? sec.id : "general",
      sectionTitle: sec ? sec.title : "General ML Study",
      sectionSummary: sec ? sec.summary : "",
      highlightedQuote: "",
      model: window.MLQAClient ? window.MLQAClient.getSavedModel() : "gemini-3.5-flash-lite",
      lastInteractionId: null,
      lastInteractionModel: null,
      flagForUpdate: true,
      mergedIntoSite: false,
      createdAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      messages: []
    };
  }

  function setTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(LS_THEME, theme);
    if (window.MLVisuals) window.MLVisuals.redrawAll();
  }

  function updateProgressUI() {
    var total = Object.keys(sectionMap).length;
    var done = 0;
    Object.keys(sectionMap).forEach(function (id) { if (studiedSet.has(id)) done++; });
    document.getElementById("progress-text").textContent = done + " / " + total + " studied";
    document.getElementById("progress-bar-fill").style.width = total ? Math.round((done / total) * 100) + "%" : "0%";
  }

  var MODULE_NAV_META = {
    "generalization-regularization": { icon: "⚖️", short: "Generalization & L1/L2" },
    "statistics-ab-testing": { icon: "📊", short: "Stats & A/B Testing" },
    "ensembles-trees": { icon: "🌲", short: "RF & GBDT" },
    "deep-learning-core": { icon: "🧠", short: "Deep Learning" },
    "transformers-llms": { icon: "⚡", short: "Transformers, LLMs & Diffusion" },
    "reinforcement-learning": { icon: "🎯", short: "Reinforcement Learning" },
    "ai-for-biology": { icon: "🧬", short: "BioML & Surveillance" }
  };

  function renderCurriculum() {
    var stripEl = document.getElementById("module-strip");
    var tocEl = document.getElementById("toc-list");
    var rootEl = document.getElementById("articles-root");
    var stripHtml = "";
    var tocHtml = "";
    var artHtml = "";
    var totalSections = 0;

    modules.forEach(function (mod) {
      var navMeta = MODULE_NAV_META[mod.id] || { icon: "📘", short: mod.title };
      stripHtml += '<a class="module-pill" href="#mod-' + mod.id + '" data-mod-pill="' + mod.id + '">' +
        '<span class="pill-icon">' + navMeta.icon + "</span>" +
        '<span class="pill-num">' + mod.number + "</span>" +
        '<span class="pill-label">' + navMeta.short + "</span>" +
        '<span class="pill-caret">▾</span></a>';

      tocHtml += '<div class="toc-module" data-mod-id="' + mod.id + '">';
      tocHtml += '<div class="toc-module-header"><span class="toc-module-num">' + mod.number + '</span><span>' + mod.title + "</span></div>";

      artHtml += '<section class="module-block" id="mod-' + mod.id + '">';
      artHtml += '<div class="module-banner"><div class="module-banner-meta"><span>MODULE ' + mod.number + "</span><span>·</span><span>" + mod.readingTime + " read</span></div>";
      artHtml += "<h2>" + mod.title + "</h2><p>" + mod.subtitle + "</p></div>";

      mod.sections.forEach(function (sec) {
        totalSections++;
        sectionMap[sec.id] = { id: sec.id, modId: mod.id, title: sec.title, summary: sec.summary, moduleTitle: mod.title };
        var isStudied = studiedSet.has(sec.id);

        tocHtml += '<a class="toc-section-link" href="#' + sec.id + '" data-toc-id="' + sec.id + '">' +
          "<span>" + sec.title + "</span>" +
          '<span class="toc-check">' + (isStudied ? "✓" : "") + "</span></a>";

        var actionButtonsHtml =
          '<button class="btn-mark-studied' + (isStudied ? " studied" : "") + '" data-study-btn="' + sec.id + '" type="button">' + (isStudied ? "✓ Studied" : "Mark Studied") + "</button>" +
          '<button class="btn-feedback-section" data-feedback-section="' + sec.id + '" data-feedback-pos="top" type="button">✎ Feedback</button>' +
          '<button class="btn-ask-section" data-ask-section="' + sec.id + '" type="button">✦ Ask AI</button>';
        var bottomButtonsHtml = actionButtonsHtml.replace('data-feedback-pos="top"', 'data-feedback-pos="bottom"');

        var isAdvancedPage = document.body.getAttribute("data-page") === "advanced";
        var depthHref = (isAdvancedPage ? "index.html#" : "advanced.html#") + sec.id;
        var depthLabel = isAdvancedPage ? "← Core Engineering Guide" : "Deep-Dive Math & Theory →";

        artHtml += '<article class="study-section" id="' + sec.id + '" data-section-id="' + sec.id + '">';
        artHtml += '<div class="section-header"><h3>' + sec.title + "</h3>";
        artHtml += '<div class="section-actions">' + actionButtonsHtml + "</div></div>";
        artHtml += '<div class="section-feedback-box hidden" data-feedback-box="' + sec.id + '"></div>';
        artHtml += '<div class="section-body">' + sec.html + "</div>";
        artHtml += '<div class="section-footer"><div class="section-footer-left"><a class="section-depth-link" href="' + depthHref + '">' + depthLabel + '</a><span class="section-footer-label">Finished this section?</span></div><div class="section-actions">' + bottomButtonsHtml + "</div></div>";
        artHtml += "</article>";
      });

      tocHtml += "</div>";
      artHtml += "</section>";
    });

    if (stripEl) stripEl.innerHTML = stripHtml;
    tocEl.innerHTML = tocHtml;
    rootEl.innerHTML = artHtml;
    document.getElementById("stat-modules").textContent = String(modules.length);
    document.getElementById("stat-sections").textContent = String(totalSections);
    updateProgressUI();

    // Render KaTeX across all static sections
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(rootEl, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "\\[", right: "\\]", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\(", right: "\\)", display: false }
        ],
        throwOnError: false
      });
    }

    // Mount interactive canvas/DOM labs
    if (window.MLVisuals) window.MLVisuals.mountAll();
    var statLabs = document.getElementById("stat-labs");
    if (statLabs) statLabs.textContent = String(document.querySelectorAll("[data-lab]").length);
  }

  function updatePersistenceStatusUI() {
    var st = window.MLQAClient.state;
    var topPill = document.getElementById("topbar-mode-pill");
    var topLabel = document.getElementById("topbar-mode-label");
    var qaSub = document.getElementById("qa-persistence-status");
    var diag = document.getElementById("settings-diag");
    var keyStatus = document.getElementById("settings-key-status");
    var resumeBtn = document.getElementById("resume-sync-btn");
    var connectBtn = document.getElementById("connect-folder-btn");

    if (st.serverMode) {
      topPill.classList.add("connected");
      topLabel.textContent = "Server Connected · Auto-saving qa-logs/";
      qaSub.textContent = "Auto-saving to qa-logs/";
      diag.textContent = "Mode: Local PowerShell Server | .env key: " + (st.hasEnvKey ? "present" : "not set") + " | Threads: " + st.conversations.length;
      if (resumeBtn) resumeBtn.classList.add("hidden");
    } else if (st.dirHandle) {
      topPill.classList.add("connected");
      topLabel.textContent = "Auto-Sync Active · " + st.dirHandle.name + "/";
      qaSub.textContent = "Auto-saving to " + st.dirHandle.name + "/";
      diag.textContent = "Mode: Static + Auto Folder Sync (" + st.dirHandle.name + ") | Threads: " + st.conversations.length;
      if (resumeBtn) resumeBtn.classList.add("hidden");
      if (connectBtn) connectBtn.textContent = "Folder Synced ✓";
    } else if (st.needsFolderResume) {
      topPill.classList.remove("connected");
      topLabel.textContent = "Folder Sync Paused";
      qaSub.textContent = "Click Resume Auto-Sync to reconnect qa-logs/";
      diag.textContent = "Mode: Static (folder handle saved; click Resume Auto-Sync) | Threads: " + st.conversations.length;
      if (resumeBtn) resumeBtn.classList.remove("hidden");
      if (connectBtn) connectBtn.textContent = "Sync Folder";
    } else {
      topPill.classList.remove("connected");
      topLabel.textContent = "Static Mode · localStorage";
      qaSub.textContent = "Saved in browser (Export or Sync Folder)";
      diag.textContent = "Mode: Static (file:// or offline) | Threads in localStorage: " + st.conversations.length;
      if (resumeBtn) resumeBtn.classList.add("hidden");
      if (connectBtn) connectBtn.textContent = "Sync Folder";
    }

    var savedKey = window.MLQAClient.getApiKey();
    if (savedKey) {
      keyStatus.textContent = "Browser key saved (" + savedKey.slice(0, 6) + "••••).";
    } else if (st.serverMode && st.hasEnvKey) {
      keyStatus.textContent = "Using GEMINI_API_KEY from server .env file.";
    } else {
      keyStatus.textContent = "No API key detected yet.";
    }
  }

  function syncThreadHeaderUI() {
    document.getElementById("qa-context-value").textContent = activeThread.sectionTitle || "General ML Study";
    document.getElementById("qa-flag-update").checked = activeThread.flagForUpdate !== false;
    var quoteWrap = document.getElementById("qa-quote-preview");
    var quoteTxt = document.getElementById("qa-quote-text");
    if (activeThread.highlightedQuote) {
      quoteTxt.textContent = activeThread.highlightedQuote;
      quoteWrap.classList.remove("hidden");
    } else {
      quoteWrap.classList.add("hidden");
    }
  }

  function renderChatMessages() {
    var box = document.getElementById("qa-messages");
    if (!activeThread.messages.length) {
      box.innerHTML =
        '<div class="qa-empty-state">' +
          '<div class="empty-icon">∇✦</div>' +
          "<h4>Ask an Expert Follow-Up</h4>" +
          "<p>Ask deep mathematical, algorithmic, or recent-paper questions. Responses use <strong>Gemini + Google Search grounding</strong> and render full LaTeX and source citations.</p>" +
          '<div class="quick-prompts">' +
            '<button class="quick-prompt-btn" data-prompt="Compare Muon vs. AdamW on weight matrix conditioning and memory overhead in 2025-2026 LLM pretraining.">Muon vs. AdamW in LLMs</button>' +
            '<button class="quick-prompt-btn" data-prompt="Derive why DeepSeek MLA reduces KV-cache memory via low-rank joint compression and decoupled RoPE.">DeepSeek MLA KV compression</button>' +
            '<button class="quick-prompt-btn" data-prompt="What are the newest benchmarks and failure modes of AlphaFold 3 vs Boltz-1/Chai-1 on antibody-antigen docking?">AF3 vs Boltz-1 / Chai-1</button>' +
          "</div>" +
        "</div>";
      box.querySelectorAll("[data-prompt]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          document.getElementById("qa-input").value = btn.getAttribute("data-prompt");
          if (currentQaMode === "web") {
            document.getElementById("qa-open-gemini").click();
          } else {
            document.getElementById("qa-form").dispatchEvent(new Event("submit"));
          }
        });
      });
      return;
    }

    box.innerHTML = "";
    activeThread.messages.forEach(function (msg) {
      var wrap = document.createElement("div");
      wrap.className = "qa-msg " + (msg.role === "user" ? "user" : "assistant");

      var roleEl = document.createElement("div");
      roleEl.className = "qa-msg-role";
      roleEl.innerHTML = "<span>" + (msg.role === "user" ? "You" : "Gemini Research") + "</span>" +
        (msg.webGrounded ? "<span>Web Grounded</span>" : "");
      wrap.appendChild(roleEl);

      var bodyEl = document.createElement("div");
      bodyEl.className = "qa-msg-body";
      if (msg.role === "user") {
        bodyEl.textContent = msg.text;
      } else {
        window.MLQAClient.renderMarkdownWithMath(msg.text, bodyEl);
      }
      wrap.appendChild(bodyEl);

      if (msg.fallbackNotice) {
        var noteEl = document.createElement("div");
        noteEl.className = "qa-search-queries";
        noteEl.style.marginTop = "6px";
        noteEl.textContent = "Note: " + msg.fallbackNotice;
        wrap.appendChild(noteEl);
      }

      if ((msg.citations && msg.citations.length) || (msg.webSearchQueries && msg.webSearchQueries.length)) {
        var citWrap = document.createElement("div");
        citWrap.className = "qa-citations";
        if (msg.webSearchQueries && msg.webSearchQueries.length) {
          var qEl = document.createElement("div");
          qEl.className = "qa-search-queries";
          qEl.textContent = "Searched: " + msg.webSearchQueries.join(" · ");
          citWrap.appendChild(qEl);
        }
        if (msg.citations && msg.citations.length) {
          var chips = document.createElement("div");
          chips.className = "citation-chips";
          msg.citations.slice(0, 8).forEach(function (c) {
            var a = document.createElement("a");
            a.className = "citation-chip";
            a.href = c.uri;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            a.textContent = "↗ " + c.title;
            chips.appendChild(a);
          });
          citWrap.appendChild(chips);
        }
        wrap.appendChild(citWrap);
      }

      box.appendChild(wrap);
    });
    box.scrollTop = box.scrollHeight;
  }

  function renderSavedLogs() {
    var listEl = document.getElementById("logs-list");
    var convs = window.MLQAClient.state.conversations || [];
    document.getElementById("logs-count-badge").textContent = String(convs.length);

    var filtered = convs.filter(function (c) {
      if (currentLogFilter === "feedback") return c.kind === "feedback";
      if (currentLogFilter === "flagged") return c.flagForUpdate;
      if (currentLogFilter === "unmerged") return !c.mergedIntoSite;
      return true;
    });

    if (!filtered.length) {
      listEl.innerHTML = '<div class="qa-empty-state"><p>No matching Q&amp;A or feedback logs saved yet.</p></div>';
      return;
    }

    listEl.innerHTML = "";
    filtered.forEach(function (c) {
      var item = document.createElement("div");
      item.className = "log-item";
      var isFb = c.kind === "feedback";
      var firstQ = isFb
        ? (c.feedbackText || (c.messages && c.messages[0] && c.messages[0].text) || "(Empty feedback)")
        : ((c.messages && c.messages[0] && c.messages[0].text) || "(Empty thread)");
      var statusCls = c.mergedIntoSite ? "log-status-tag merged" : "log-status-tag";
      var statusTxt = c.mergedIntoSite ? "MERGED" : "UNMERGED";
      var kindTag = isFb
        ? '<span class="log-kind-tag">FEEDBACK · ' + String(c.actionType || "revise").toUpperCase() + "</span>"
        : "";
      item.innerHTML =
        '<div class="log-item-head"><span>' + (c.updatedAt || "").slice(0, 16).replace("T", " ") + '</span><span style="display:inline-flex;gap:4px">' + kindTag + '<span class="' + statusCls + '">' + statusTxt + "</span></span></div>" +
        '<div class="log-item-title"></div>' +
        '<div class="log-item-preview"></div>' +
        '<div class="log-item-actions">' +
          '<button class="btn-outline-xs" data-act="open">' + (isFb ? "Go to Section" : "Open") + "</button>" +
          '<button class="btn-outline-xs" data-act="flag">' + (c.flagForUpdate ? "★ Flagged" : "☆ Flag") + "</button>" +
          '<button class="btn-outline-xs" data-act="merged">' + (c.mergedIntoSite ? "Mark Unmerged" : "Mark Merged") + "</button>" +
          '<button class="btn-outline-xs" data-act="del">Delete</button>' +
        "</div>";

      item.querySelector(".log-item-title").textContent = c.sectionTitle || "General ML";
      item.querySelector(".log-item-preview").textContent = firstQ.slice(0, 130) + (firstQ.length > 130 ? "…" : "");

      item.querySelector('[data-act="open"]').addEventListener("click", function () {
        if (isFb && c.sectionId) {
          var secEl = document.getElementById(c.sectionId);
          if (secEl) secEl.scrollIntoView({ behavior: "smooth", block: "start" });
          openFeedbackBox(c.sectionId, "");
          return;
        }
        activeThread = JSON.parse(JSON.stringify(c));
        syncThreadHeaderUI();
        renderChatMessages();
        switchTab("chat");
      });
      item.querySelector('[data-act="flag"]').addEventListener("click", async function () {
        c.flagForUpdate = !c.flagForUpdate;
        await window.MLQAClient.upsertConversation(c);
        renderSavedLogs();
      });
      item.querySelector('[data-act="merged"]').addEventListener("click", async function () {
        c.mergedIntoSite = !c.mergedIntoSite;
        await window.MLQAClient.upsertConversation(c);
        renderSavedLogs();
        refreshSectionFeedbackBadges();
        if (isFb && c.sectionId) {
          var box = document.querySelector('[data-feedback-box="' + c.sectionId + '"]');
          if (box && !box.classList.contains("hidden")) renderSectionFeedbackBox(c.sectionId, "");
        }
      });
      item.querySelector('[data-act="del"]').addEventListener("click", async function () {
        await window.MLQAClient.deleteConversation(c.id);
        renderSavedLogs();
        updatePersistenceStatusUI();
        refreshSectionFeedbackBadges();
        if (isFb && c.sectionId) {
          var box = document.querySelector('[data-feedback-box="' + c.sectionId + '"]');
          if (box && !box.classList.contains("hidden")) renderSectionFeedbackBox(c.sectionId, "");
        }
      });
      listEl.appendChild(item);
    });
  }

  function refreshSectionFeedbackBadges() {
    var convs = (window.MLQAClient && window.MLQAClient.state && window.MLQAClient.state.conversations) || [];
    var counts = {};
    convs.forEach(function (c) {
      if (c.kind === "feedback" && !c.mergedIntoSite && c.sectionId) {
        counts[c.sectionId] = (counts[c.sectionId] || 0) + 1;
      }
    });
    document.querySelectorAll("[data-feedback-section]").forEach(function (btn) {
      var id = btn.getAttribute("data-feedback-section");
      var n = counts[id] || 0;
      btn.textContent = n > 0 ? "✎ Feedback (" + n + ")" : "✎ Feedback";
      btn.classList.toggle("has-feedback", n > 0);
    });
  }

  function renderSectionFeedbackBox(secId, quoteOpt) {
    var box = document.querySelector('[data-feedback-box="' + secId + '"]');
    var sec = sectionMap[secId];
    if (!box || !sec) return;

    var pendingQuote = quoteOpt || "";
    var existing = (window.MLQAClient.state.conversations || []).filter(function (c) {
      return c.kind === "feedback" && c.sectionId === secId;
    });

    box.innerHTML =
      '<div class="feedback-box-head">' +
        '<span class="feedback-box-title">✎ Revision &amp; Feedback Log for This Section</span>' +
        '<button type="button" class="btn-outline-xs" data-fb-close>Close</button>' +
      "</div>" +
      '<div class="feedback-form-row">' +
        '<select class="feedback-action-select" data-fb-type>' +
          '<option value="revise">Revise / Clarify</option>' +
          '<option value="add">Add Content / Depth</option>' +
          '<option value="remove">Remove / Trim</option>' +
          '<option value="mandarin">Add Mandarin Explanation</option>' +
          '<option value="fix">Fix Math / Typo</option>' +
          '<option value="visual">Add Diagram / Interactive Lab</option>' +
        "</select>" +
      "</div>" +
      '<div class="feedback-quote-chip' + (pendingQuote ? "" : " hidden") + '" data-fb-quote-wrap>' +
        '<span data-fb-quote-txt></span>' +
        '<button type="button" class="ctx-clear" data-fb-quote-clear title="Clear passage">×</button>' +
      "</div>" +
      '<textarea class="feedback-textarea" data-fb-text placeholder="Write your suggestion (e.g., add derivation step, remove redundant paragraph, add Mandarin explanation)… Ctrl+Enter to save"></textarea>' +
      '<div class="feedback-actions">' +
        '<span style="font-size:11px;color:var(--ink-subtle)">Saved to <code>qa-logs/</code> as [UNMERGED] for your next curriculum update.</span>' +
        '<button type="button" class="btn-primary-sm" data-fb-save>Save Feedback</button>' +
      "</div>" +
      '<div class="feedback-saved-list" data-fb-list></div>';

    if (pendingQuote) {
      box.querySelector("[data-fb-quote-txt]").textContent = '"' + pendingQuote + '"';
    }
    box.querySelector("[data-fb-quote-clear]").addEventListener("click", function () {
      pendingQuote = "";
      box.querySelector("[data-fb-quote-wrap]").classList.add("hidden");
    });
    box.querySelector("[data-fb-close]").addEventListener("click", function () {
      box.classList.add("hidden");
    });

    var ta = box.querySelector("[data-fb-text]");
    var saveBtn = box.querySelector("[data-fb-save]");
    async function saveFeedback() {
      var txt = ta.value.trim();
      if (!txt) { ta.focus(); return; }
      var act = box.querySelector("[data-fb-type]").value;
      var now = new Date().toISOString();
      var entry = {
        id: "fb-" + Date.now() + "-" + Math.random().toString(36).slice(2, 6),
        kind: "feedback",
        actionType: act,
        sectionId: sec.id,
        sectionTitle: sec.title,
        highlightedQuote: pendingQuote,
        feedbackText: txt,
        flagForUpdate: true,
        mergedIntoSite: false,
        createdAt: now,
        updatedAt: now,
        messages: [{ role: "user", text: "[" + act.toUpperCase() + "] " + txt, timestamp: now }]
      };
      await window.MLQAClient.upsertConversation(entry);
      renderSavedLogs();
      updatePersistenceStatusUI();
      refreshSectionFeedbackBadges();
      renderSectionFeedbackBox(secId, "");
    }
    saveBtn.addEventListener("click", saveFeedback);
    ta.addEventListener("keydown", function (e) {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); saveFeedback(); }
    });

    var listWrap = box.querySelector("[data-fb-list]");
    if (!existing.length) {
      listWrap.classList.add("hidden");
    } else {
      existing.forEach(function (fb) {
        var row = document.createElement("div");
        row.className = "feedback-entry";
        var stCls = fb.mergedIntoSite ? "log-status-tag merged" : "log-status-tag";
        var stTxt = fb.mergedIntoSite ? "MERGED" : "UNMERGED";
        row.innerHTML =
          '<div class="feedback-entry-head">' +
            '<span style="display:inline-flex;gap:5px"><span class="log-kind-tag">' + String(fb.actionType || "revise").toUpperCase() + '</span><span class="' + stCls + '">' + stTxt + "</span></span>" +
            "<span>" + (fb.updatedAt || "").slice(0, 16).replace("T", " ") + "</span>" +
          "</div>" +
          (fb.highlightedQuote ? '<div class="feedback-entry-quote"></div>' : "") +
          '<div class="feedback-entry-text"></div>' +
          '<div class="log-item-actions">' +
            '<button type="button" class="btn-outline-xs" data-fb-toggle>' + (fb.mergedIntoSite ? "Mark Unmerged" : "Mark Merged") + "</button>" +
            '<button type="button" class="btn-outline-xs" data-fb-del>Delete</button>' +
          "</div>";
        if (fb.highlightedQuote) {
          row.querySelector(".feedback-entry-quote").textContent = fb.highlightedQuote;
        }
        row.querySelector(".feedback-entry-text").textContent = fb.feedbackText || (fb.messages && fb.messages[0] && fb.messages[0].text) || "";
        row.querySelector("[data-fb-toggle]").addEventListener("click", async function () {
          fb.mergedIntoSite = !fb.mergedIntoSite;
          await window.MLQAClient.upsertConversation(fb);
          renderSavedLogs();
          refreshSectionFeedbackBadges();
          renderSectionFeedbackBox(secId, pendingQuote);
        });
        row.querySelector("[data-fb-del]").addEventListener("click", async function () {
          await window.MLQAClient.deleteConversation(fb.id);
          renderSavedLogs();
          updatePersistenceStatusUI();
          refreshSectionFeedbackBadges();
          renderSectionFeedbackBox(secId, pendingQuote);
        });
        listWrap.appendChild(row);
      });
    }
  }

  function openFeedbackBox(secId, quoteOpt, pos) {
    var box = document.querySelector('[data-feedback-box="' + secId + '"]');
    var secEl = document.getElementById(secId);
    if (!box || !secEl) return;
    var targetPos = pos || "top";
    if (targetPos === "bottom") {
      var footer = secEl.querySelector(".section-footer");
      if (footer) secEl.insertBefore(box, footer);
    } else {
      var body = secEl.querySelector(".section-body");
      if (body) secEl.insertBefore(box, body);
    }
    box.dataset.pos = targetPos;
    box.classList.remove("hidden");
    renderSectionFeedbackBox(secId, quoteOpt);
    var ta = box.querySelector("[data-fb-text]");
    if (ta) ta.focus();
  }

  function switchTab(tabName) {
    document.querySelectorAll(".qa-tab").forEach(function (t) {
      t.classList.toggle("active", t.getAttribute("data-tab") === tabName);
    });
    document.querySelectorAll(".qa-tab-panel").forEach(function (p) {
      p.classList.toggle("active", p.id === "tab-" + tabName);
    });
  }

  function openQaWithSection(secId, quoteText) {
    document.getElementById("app-shell").classList.remove("qa-collapsed");
    var sec = sectionMap[secId] || null;
    if (!activeThread.messages.length || activeThread.sectionId !== (sec ? sec.id : "general")) {
      activeThread = createEmptyThread(sec);
    }
    if (quoteText) activeThread.highlightedQuote = quoteText;
    syncThreadHeaderUI();
    renderChatMessages();
    switchTab("chat");
    document.getElementById("qa-input").focus();
  }

  function downloadFile(filename, content, mime) {
    var blob = new Blob([content], { type: mime });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url; a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function bindEvents() {
    // Theme toggle
    document.getElementById("theme-toggle-btn").addEventListener("click", function () {
      var cur = document.documentElement.getAttribute("data-theme") || "light";
      setTheme(cur === "light" ? "dark" : "light");
    });

    // Hanging sidebar toggle (all screen sizes)
    document.getElementById("toggle-sidebar-btn").addEventListener("click", function (e) {
      e.stopPropagation();
      document.getElementById("sidebar").classList.toggle("open");
    });
    document.addEventListener("click", function (e) {
      var sb = document.getElementById("sidebar");
      if (sb.classList.contains("open") && !sb.contains(e.target) && !e.target.closest("#toggle-sidebar-btn")) {
        sb.classList.remove("open");
      }
    });

    // Top Module Strip Dropdown Popover
    var dropdownEl = document.getElementById("module-dropdown");
    var stripNav = document.getElementById("module-strip");
    var hideDropdownTimer = null;

    function openModuleDropdown(modId, anchorEl) {
      var mod = modules.find(function (m) { return m.id === modId; });
      if (!mod || !dropdownEl || !anchorEl) return;
      clearTimeout(hideDropdownTimer);
      var activeSecLink = document.querySelector(".toc-section-link.active");
      var activeSecId = activeSecLink ? activeSecLink.getAttribute("data-toc-id") : "";

      var html = '<a class="module-dropdown-head" href="#mod-' + mod.id + '">' + mod.number + " · " + mod.title + "</a>";
      mod.sections.forEach(function (sec) {
        var isDone = studiedSet.has(sec.id);
        var isAct = sec.id === activeSecId;
        html += '<a class="dropdown-item' + (isAct ? " active" : "") + '" href="#' + sec.id + '">' +
          "<span>" + sec.title + "</span>" +
          '<span class="toc-check">' + (isDone ? "✓" : "") + "</span></a>";
      });
      dropdownEl.innerHTML = html;
      dropdownEl.classList.remove("hidden");
      dropdownEl.dataset.modId = modId;

      var rect = anchorEl.getBoundingClientRect();
      var left = Math.max(8, Math.min(window.innerWidth - dropdownEl.offsetWidth - 12, rect.left));
      dropdownEl.style.left = left + "px";
      dropdownEl.style.top = (rect.bottom + 4) + "px";
    }

    function scheduleHideDropdown() {
      clearTimeout(hideDropdownTimer);
      hideDropdownTimer = setTimeout(function () {
        if (dropdownEl) dropdownEl.classList.add("hidden");
      }, 180);
    }

    if (stripNav && dropdownEl) {
      stripNav.addEventListener("mouseover", function (e) {
        var pill = e.target.closest(".module-pill");
        if (pill) openModuleDropdown(pill.getAttribute("data-mod-pill"), pill);
      });
      stripNav.addEventListener("mouseleave", scheduleHideDropdown);
      stripNav.addEventListener("click", function (e) {
        var pill = e.target.closest(".module-pill");
        if (!pill) return;
        var modId = pill.getAttribute("data-mod-pill");
        if (e.target.closest(".pill-caret")) {
          e.preventDefault();
          if (!dropdownEl.classList.contains("hidden") && dropdownEl.dataset.modId === modId) {
            dropdownEl.classList.add("hidden");
          } else {
            openModuleDropdown(modId, pill);
          }
          return;
        }
        dropdownEl.classList.add("hidden");
        var modEl = document.getElementById("mod-" + modId);
        if (modEl) {
          e.preventDefault();
          modEl.scrollIntoView({ behavior: "smooth", block: "start" });
          if (window.history && window.history.replaceState) {
            window.history.replaceState(null, "", "#mod-" + modId);
          }
        }
      });
      dropdownEl.addEventListener("mouseenter", function () { clearTimeout(hideDropdownTimer); });
      dropdownEl.addEventListener("mouseleave", scheduleHideDropdown);
      dropdownEl.addEventListener("click", function (e) {
        if (e.target.closest(".dropdown-item") || e.target.closest(".module-dropdown-head")) {
          dropdownEl.classList.add("hidden");
        }
      });
      document.addEventListener("click", function (e) {
        if (!dropdownEl.classList.contains("hidden") && !dropdownEl.contains(e.target) && !stripNav.contains(e.target)) {
          dropdownEl.classList.add("hidden");
        }
      });
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") {
          dropdownEl.classList.add("hidden");
          document.getElementById("sidebar").classList.remove("open");
        }
      });
    }

    // QA drawer toggle
    document.getElementById("toggle-qa-btn").addEventListener("click", function () {
      document.getElementById("app-shell").classList.toggle("qa-collapsed");
    });
    document.getElementById("qa-close-btn").addEventListener("click", function () {
      document.getElementById("app-shell").classList.add("qa-collapsed");
    });

    // New Thread
    document.getElementById("qa-new-thread-btn").addEventListener("click", function () {
      var activeLink = document.querySelector(".toc-section-link.active");
      var sec = activeLink ? sectionMap[activeLink.getAttribute("data-toc-id")] : null;
      activeThread = createEmptyThread(sec);
      syncThreadHeaderUI();
      renderChatMessages();
      switchTab("chat");
    });

    // Context & quote clears
    document.getElementById("qa-context-clear").addEventListener("click", function () {
      activeThread.sectionId = "general";
      activeThread.sectionTitle = "General ML Study";
      activeThread.sectionSummary = "";
      syncThreadHeaderUI();
    });
    document.getElementById("qa-quote-clear").addEventListener("click", function () {
      activeThread.highlightedQuote = "";
      syncThreadHeaderUI();
    });
    document.getElementById("qa-flag-update").addEventListener("change", async function (e) {
      activeThread.flagForUpdate = e.target.checked;
      if (activeThread.messages.length) {
        await window.MLQAClient.upsertConversation(activeThread);
        renderSavedLogs();
      }
    });

    // Tabs
    document.querySelectorAll(".qa-tab").forEach(function (tab) {
      tab.addEventListener("click", function () { switchTab(tab.getAttribute("data-tab")); });
    });

    // ToC search filter
    document.getElementById("toc-search").addEventListener("input", function (e) {
      var q = e.target.value.trim().toLowerCase();
      document.querySelectorAll(".toc-module").forEach(function (modEl) {
        var anyVisible = false;
        modEl.querySelectorAll(".toc-section-link").forEach(function (link) {
          var id = link.getAttribute("data-toc-id");
          var sec = sectionMap[id];
          var txt = (link.textContent + " " + (sec ? sec.summary : "")).toLowerCase();
          var match = !q || txt.indexOf(q) >= 0;
          link.style.display = match ? "flex" : "none";
          if (match) anyVisible = true;
        });
        modEl.style.display = anyVisible ? "block" : "none";
      });
    });

    // Section action delegation
    document.getElementById("articles-root").addEventListener("click", function (e) {
      var fbBtn = e.target.closest("[data-feedback-section]");
      if (fbBtn) {
        var fbSecId = fbBtn.getAttribute("data-feedback-section");
        var fbPos = fbBtn.getAttribute("data-feedback-pos") || "top";
        var fbBox = document.querySelector('[data-feedback-box="' + fbSecId + '"]');
        if (fbBox && !fbBox.classList.contains("hidden") && (fbBox.dataset.pos || "top") === fbPos) {
          fbBox.classList.add("hidden");
        } else {
          openFeedbackBox(fbSecId, "", fbPos);
        }
        return;
      }
      var askBtn = e.target.closest("[data-ask-section]");
      if (askBtn) {
        openQaWithSection(askBtn.getAttribute("data-ask-section"), "");
        return;
      }
      var studyBtn = e.target.closest("[data-study-btn]");
      if (studyBtn) {
        var id = studyBtn.getAttribute("data-study-btn");
        var nowStudied = !studiedSet.has(id);
        if (nowStudied) studiedSet.add(id);
        else studiedSet.delete(id);
        document.querySelectorAll('[data-study-btn="' + id + '"]').forEach(function (btn) {
          btn.classList.toggle("studied", nowStudied);
          btn.textContent = nowStudied ? "✓ Studied" : "Mark Studied";
        });
        localStorage.setItem(LS_STUDIED, JSON.stringify(Array.from(studiedSet)));
        var tocCheck = document.querySelector('[data-toc-id="' + id + '"] .toc-check');
        if (tocCheck) tocCheck.textContent = nowStudied ? "✓" : "";
        updateProgressUI();
      }
    });

    // Close mobile sidebar on ToC click
    document.getElementById("toc-list").addEventListener("click", function (e) {
      if (e.target.closest(".toc-section-link")) {
        document.getElementById("sidebar").classList.remove("open");
      }
    });

    // Scroll spy on reader pane
    var readerPane = document.getElementById("reader-pane");
    readerPane.addEventListener("scroll", function () {
      var sections = document.querySelectorAll(".study-section");
      var topBound = readerPane.getBoundingClientRect().top + 130;
      var activeId = null;
      sections.forEach(function (secEl) {
        if (secEl.getBoundingClientRect().top <= topBound) {
          activeId = secEl.getAttribute("data-section-id");
        }
      });
      if (activeId) {
        document.querySelectorAll(".toc-section-link").forEach(function (l) {
          l.classList.toggle("active", l.getAttribute("data-toc-id") === activeId);
        });
        var activeModId = sectionMap[activeId] ? sectionMap[activeId].modId : null;
        if (activeModId) {
          document.querySelectorAll(".module-pill").forEach(function (p) {
            p.classList.toggle("active", p.getAttribute("data-mod-pill") === activeModId);
          });
        }
      }
    });

    // Text-selection floating Ask AI & Feedback pill
    var actionBar = document.getElementById("selection-action-bar");
    var pendingSelectionSecId = null;
    document.addEventListener("mouseup", function () {
      var sel = window.getSelection();
      var txt = sel ? sel.toString().trim() : "";
      if (txt.length >= 12 && sel.anchorNode && document.getElementById("articles-root").contains(sel.anchorNode)) {
        pendingSelectionQuote = txt.slice(0, 600);
        var anchorEl = sel.anchorNode.nodeType === 1 ? sel.anchorNode : sel.anchorNode.parentElement;
        var secEl = anchorEl ? anchorEl.closest(".study-section") : null;
        pendingSelectionSecId = secEl ? secEl.getAttribute("data-section-id") : null;
        var rect = sel.getRangeAt(0).getBoundingClientRect();
        actionBar.style.left = Math.max(12, Math.min(window.innerWidth - 210, rect.left)) + "px";
        actionBar.style.top = Math.max(62, rect.top - 38) + "px";
        actionBar.classList.remove("hidden");
      } else {
        actionBar.classList.add("hidden");
      }
    });
    document.getElementById("selection-ask-btn").addEventListener("click", function () {
      actionBar.classList.add("hidden");
      openQaWithSection(pendingSelectionSecId, pendingSelectionQuote);
    });
    document.getElementById("selection-feedback-btn").addEventListener("click", function () {
      actionBar.classList.add("hidden");
      if (pendingSelectionSecId) {
        var secEl = document.getElementById(pendingSelectionSecId);
        if (secEl) secEl.scrollIntoView({ behavior: "smooth", block: "start" });
        openFeedbackBox(pendingSelectionSecId, pendingSelectionQuote);
      }
    });

    // Model selector
    var modelSel = document.getElementById("qa-model");
    var customModelIn = document.getElementById("qa-custom-model");
    var savedModel = window.MLQAClient.getSavedModel();
    if (["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3-flash-preview"].indexOf(savedModel) >= 0) {
      modelSel.value = savedModel;
    } else {
      modelSel.value = "custom";
      customModelIn.value = savedModel;
      customModelIn.classList.remove("hidden");
    }
    modelSel.addEventListener("change", function () {
      if (modelSel.value === "custom") {
        customModelIn.classList.remove("hidden");
        customModelIn.focus();
      } else {
        customModelIn.classList.add("hidden");
        window.MLQAClient.setSavedModel(modelSel.value);
      }
    });
    customModelIn.addEventListener("input", function () {
      if (customModelIn.value.trim()) window.MLQAClient.setSavedModel(customModelIn.value.trim());
    });

    // Q&A Mode Switcher (Web UI vs API Mode)
    function applyQaMode(mode) {
      currentQaMode = mode === "api" ? "api" : "web";
      localStorage.setItem(LS_QA_MODE, currentQaMode);
      document.querySelectorAll(".qa-mode-btn").forEach(function (b) {
        b.classList.toggle("active", b.getAttribute("data-qa-mode") === currentQaMode);
      });
      document.getElementById("qa-api-controls").classList.toggle("hidden", currentQaMode !== "api");
      document.getElementById("qa-web-controls").classList.toggle("hidden", currentQaMode !== "web");
      document.getElementById("qa-send-btn").classList.toggle("hidden", currentQaMode !== "api");
      document.getElementById("qa-input").placeholder = currentQaMode === "web"
        ? "Type your question, then click Copy & Open Gemini (or Ctrl+Enter)…"
        : "Ask a follow-up question… (Ctrl+Enter to send)";
    }

    document.querySelectorAll(".qa-mode-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        applyQaMode(btn.getAttribute("data-qa-mode"));
      });
    });

    async function copyTextToClipboard(text) {
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        try {
          await navigator.clipboard.writeText(text);
          return true;
        } catch (_) {}
      }
      var ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (_) {}
      ta.remove();
      return ok;
    }

    function buildExternalPrompt(questionText) {
      var parts = [
        "I am studying an expert Machine Learning reference. Please give a mathematically rigorous, technically deep answer using Markdown and LaTeX ($...$ / $$...$$), and verify recent benchmarks or papers with web search."
      ];
      if (activeThread.sectionTitle && activeThread.sectionTitle !== "General ML Study") {
        parts.push("Topic: " + activeThread.sectionTitle + (activeThread.sectionSummary ? " (" + activeThread.sectionSummary + ")" : ""));
      }
      if (activeThread.highlightedQuote) {
        parts.push("Highlighted passage:\n> " + activeThread.highlightedQuote);
      }
      if (activeThread.messages.length) {
        var recent = activeThread.messages.slice(-4).map(function (m) {
          return (m.role === "user" ? "User: " : "Assistant: ") + m.text.slice(0, 400);
        }).join("\n");
        parts.push("Recent thread context:\n" + recent);
      }
      parts.push("Question:\n" + questionText);
      return parts.join("\n\n");
    }

    function showWebToast(msg) {
      var t = document.getElementById("qa-web-toast");
      t.textContent = msg;
      t.classList.remove("hidden");
    }

    async function launchExternalAI(provider) {
      var qaInput = document.getElementById("qa-input");
      var q = qaInput.value.trim();
      if (!q) {
        showWebToast("Enter a question above first.");
        qaInput.focus();
        return;
      }
      var fullPrompt = buildExternalPrompt(q);
      await copyTextToClipboard(fullPrompt);

      if (provider !== "copy") {
        activeThread.model = "web-ui-" + provider;
        activeThread.flagForUpdate = document.getElementById("qa-flag-update").checked;
        activeThread.updatedAt = new Date().toISOString();
        activeThread.messages.push({ role: "user", text: q, timestamp: new Date().toISOString() });
        qaInput.value = "";
        renderChatMessages();
        await window.MLQAClient.upsertConversation(activeThread);
        renderSavedLogs();
        updatePersistenceStatusUI();
      }

      var shortQ = encodeURIComponent(fullPrompt.slice(0, 1800));
      if (provider === "gemini") {
        window.open("https://gemini.google.com/app", "_blank", "noopener");
        showWebToast("Full prompt copied! Press Ctrl+V in Gemini, then paste the reply below to save it.");
      } else if (provider === "perplexity") {
        window.open("https://www.perplexity.ai/search?q=" + shortQ, "_blank", "noopener");
        showWebToast("Opened Perplexity (and copied full prompt). Paste the answer below to save it.");
      } else if (provider === "chatgpt") {
        window.open("https://chatgpt.com/?q=" + shortQ, "_blank", "noopener");
        showWebToast("Opened ChatGPT (and copied full prompt). Paste the answer below to save it.");
      } else {
        showWebToast("Full packaged prompt copied to clipboard.");
      }

      if (provider !== "copy") {
        document.getElementById("qa-paste-details").open = true;
        document.getElementById("qa-paste-answer").focus();
      }
    }

    document.getElementById("qa-open-gemini").addEventListener("click", function () { launchExternalAI("gemini"); });
    document.getElementById("qa-open-perplexity").addEventListener("click", function () { launchExternalAI("perplexity"); });
    document.getElementById("qa-open-chatgpt").addEventListener("click", function () { launchExternalAI("chatgpt"); });
    document.getElementById("qa-copy-prompt").addEventListener("click", function () { launchExternalAI("copy"); });

    document.getElementById("qa-save-pasted-btn").addEventListener("click", async function () {
      var ansEl = document.getElementById("qa-paste-answer");
      var srcEl = document.getElementById("qa-paste-sources");
      var ansText = ansEl.value.trim();
      if (!ansText) {
        showWebToast("Paste the AI response first before saving.");
        ansEl.focus();
        return;
      }
      var citations = [];
      srcEl.value.split(/[\s,]+/).forEach(function (tok) {
        var u = tok.trim();
        if (/^https?:\/\//i.test(u)) {
          var host = u;
          try { host = new URL(u).hostname; } catch (_) {}
          citations.push({ title: host, uri: u });
        }
      });

      activeThread.flagForUpdate = document.getElementById("qa-flag-update").checked;
      activeThread.updatedAt = new Date().toISOString();
      activeThread.messages.push({
        role: "assistant",
        text: ansText,
        webGrounded: true,
        source: "web-ui",
        citations: citations,
        timestamp: new Date().toISOString()
      });
      ansEl.value = "";
      srcEl.value = "";
      document.getElementById("qa-paste-details").open = false;
      await window.MLQAClient.upsertConversation(activeThread);
      renderChatMessages();
      renderSavedLogs();
      updatePersistenceStatusUI();
      showWebToast("Saved reply to thread and qa-logs!");
    });

    // Q&A Form Submit + Ctrl+Enter
    var qaForm = document.getElementById("qa-form");
    var qaInput = document.getElementById("qa-input");
    qaInput.addEventListener("keydown", function (e) {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        if (currentQaMode === "web") {
          launchExternalAI("gemini");
        } else {
          qaForm.dispatchEvent(new Event("submit"));
        }
      }
    });

    window._applyQaMode = applyQaMode;

    qaForm.addEventListener("submit", async function (e) {
      e.preventDefault();
      var prompt = qaInput.value.trim();
      if (!prompt) return;

      var model = modelSel.value === "custom" ? (customModelIn.value.trim() || "gemini-3.5-flash-lite") : modelSel.value;
      var useWeb = document.getElementById("qa-web-search").checked;
      activeThread.model = model;
      activeThread.flagForUpdate = document.getElementById("qa-flag-update").checked;
      activeThread.updatedAt = new Date().toISOString();
      activeThread.messages.push({ role: "user", text: prompt, timestamp: new Date().toISOString() });
      qaInput.value = "";
      renderChatMessages();

      var sendBtn = document.getElementById("qa-send-btn");
      sendBtn.disabled = true;
      var box = document.getElementById("qa-messages");
      var pending = document.createElement("div");
      pending.className = "qa-msg assistant";
      pending.innerHTML = '<div class="qa-msg-role"><span>Gemini Research</span></div><div class="qa-msg-body"><p>Searching &amp; synthesizing derivation…</p></div>';
      box.appendChild(pending);
      box.scrollTop = box.scrollHeight;

      try {
        var result = await window.MLQAClient.askGemini({
          model: model,
          useWebSearch: useWeb,
          sectionTitle: activeThread.sectionTitle,
          sectionSummary: activeThread.sectionSummary,
          highlightedQuote: activeThread.highlightedQuote,
          previousInteractionId: activeThread.lastInteractionId,
          previousInteractionModel: activeThread.lastInteractionModel,
          history: activeThread.messages
        });

        if (result.interactionId) {
          activeThread.lastInteractionId = result.interactionId;
          activeThread.lastInteractionModel = model;
        }
        activeThread.messages.push({
          role: "assistant",
          text: result.text,
          webGrounded: result.webGrounded !== undefined ? result.webGrounded : useWeb,
          fallbackNotice: result.fallbackNotice || "",
          webSearchQueries: result.webSearchQueries,
          citations: result.citations,
          timestamp: new Date().toISOString()
        });
        activeThread.updatedAt = new Date().toISOString();
        await window.MLQAClient.upsertConversation(activeThread);
        renderChatMessages();
        renderSavedLogs();
        updatePersistenceStatusUI();
      } catch (err) {
        var errBody = pending.querySelector(".qa-msg-body");
        errBody.innerHTML = '<p style="color:var(--rose)"><strong>Error: </strong><span class="err-msg"></span></p>';
        errBody.querySelector(".err-msg").textContent = err.message;
      } finally {
        sendBtn.disabled = false;
      }
    });

    // Logs Filters & Export
    document.querySelectorAll(".filter-chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        document.querySelectorAll(".filter-chip").forEach(function (c) { c.classList.remove("active"); });
        chip.classList.add("active");
        currentLogFilter = chip.getAttribute("data-filter");
        renderSavedLogs();
      });
    });

    document.getElementById("connect-folder-btn").addEventListener("click", async function () {
      try {
        await window.MLQAClient.connectFolder();
        updatePersistenceStatusUI();
        renderSavedLogs();
        refreshSectionFeedbackBadges();
      } catch (err) {
        if (err && err.name !== "AbortError") alert(err.message);
      }
    });
    var resumeBtn = document.getElementById("resume-sync-btn");
    if (resumeBtn) {
      resumeBtn.addEventListener("click", async function () {
        try {
          await window.MLQAClient.resumeFolderSync();
          updatePersistenceStatusUI();
          renderSavedLogs();
          refreshSectionFeedbackBadges();
        } catch (err) {
          if (err && err.name !== "AbortError") alert(err.message);
        }
      });
    }
    document.getElementById("export-md-btn").addEventListener("click", function () {
      downloadFile("qa-index.md", window.MLQAClient.buildQaIndexMarkdown(), "text/markdown;charset=utf-8");
    });
    document.getElementById("export-json-btn").addEventListener("click", function () {
      downloadFile("conversations.json", JSON.stringify(window.MLQAClient.state.conversations, null, 2), "application/json;charset=utf-8");
    });

    // Settings API Key
    var keyInput = document.getElementById("settings-api-key");
    keyInput.value = window.MLQAClient.getApiKey();
    document.getElementById("save-api-key-btn").addEventListener("click", function () {
      window.MLQAClient.setApiKey(keyInput.value);
      updatePersistenceStatusUI();
    });
    document.getElementById("test-api-key-btn").addEventListener("click", async function () {
      window.MLQAClient.setApiKey(keyInput.value);
      updatePersistenceStatusUI();
      var keyStatus = document.getElementById("settings-key-status");
      var chosen = modelSel.value === "custom" ? (customModelIn.value.trim() || "gemini-3.5-flash-lite") : modelSel.value;
      keyStatus.textContent = "Testing key against " + chosen + " (plain text)…";
      try {
        var okMsg = await window.MLQAClient.testApiKey(chosen);
        keyStatus.textContent = "✓ " + okMsg;
      } catch (err) {
        keyStatus.textContent = "✗ " + err.message;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", async function () {
    var savedTheme = localStorage.getItem(LS_THEME) || "light";
    document.documentElement.setAttribute("data-theme", savedTheme);

    renderCurriculum();
    bindEvents();
    await window.MLQAClient.init();
    var savedQaMode = localStorage.getItem(LS_QA_MODE);
    var defaultQaMode = savedQaMode || ((window.MLQAClient.getApiKey() || window.MLQAClient.state.hasEnvKey) ? "api" : "web");
    if (window._applyQaMode) window._applyQaMode(defaultQaMode);
    updatePersistenceStatusUI();
    syncThreadHeaderUI();
    renderChatMessages();
    renderSavedLogs();
    refreshSectionFeedbackBadges();

    // Activate first ToC link and first module pill by default
    var firstToc = document.querySelector(".toc-section-link");
    if (firstToc) firstToc.classList.add("active");
    var firstPill = document.querySelector(".module-pill");
    if (firstPill) firstPill.classList.add("active");
  });
})();
