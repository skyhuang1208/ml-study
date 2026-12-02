(function () {
  var LS_KEY_CONVS = "ml_study_conversations_v1";
  var LS_KEY_API = "ml_study_gemini_api_key";
  var LS_KEY_MODEL = "ml_study_gemini_model";
  var DEFAULT_MODEL = "gemini-3.5-flash-lite";

  var state = {
    serverMode: false,
    hasEnvKey: false,
    dirHandle: null, // Remembered File System Access API folder handle in static mode
    pendingDirHandle: null,
    needsFolderResume: false,
    conversations: []
  };

  var IDB_NAME = "ml_study_fs_db";
  var IDB_STORE = "handles";
  var IDB_KEY = "qaLogsDir";

  function openHandleDb() {
    return new Promise(function (resolve, reject) {
      if (!window.indexedDB) { reject(new Error("IndexedDB unavailable")); return; }
      try {
        var req = indexedDB.open(IDB_NAME, 1);
        req.onupgradeneeded = function () {
          if (!req.result.objectStoreNames.contains(IDB_STORE)) {
            req.result.createObjectStore(IDB_STORE);
          }
        };
        req.onsuccess = function () { resolve(req.result); };
        req.onerror = function () { reject(req.error); };
      } catch (e) {
        reject(e);
      }
    });
  }

  async function idbGetHandle() {
    try {
      var db = await openHandleDb();
      return await new Promise(function (resolve) {
        var tx = db.transaction(IDB_STORE, "readonly");
        var req = tx.objectStore(IDB_STORE).get(IDB_KEY);
        req.onsuccess = function () { resolve(req.result || null); };
        req.onerror = function () { resolve(null); };
      });
    } catch (_) {
      return null;
    }
  }

  async function idbSaveHandle(handle) {
    try {
      var db = await openHandleDb();
      await new Promise(function (resolve) {
        var tx = db.transaction(IDB_STORE, "readwrite");
        tx.objectStore(IDB_STORE).put(handle, IDB_KEY);
        tx.oncomplete = function () { resolve(); };
        tx.onerror = function () { resolve(); };
      });
    } catch (_) {}
  }

  async function resolveQaLogsDir(picked) {
    if (!picked) return null;
    if (picked.name && picked.name.toLowerCase() === "qa-logs") return picked;
    try {
      return await picked.getDirectoryHandle("qa-logs", { create: false });
    } catch (_) {
      return picked;
    }
  }

  async function readDiskConversations(dirHandle) {
    try {
      var fh = await dirHandle.getFileHandle("conversations.json", { create: false });
      var file = await fh.getFile();
      var txt = await file.text();
      if (!txt.trim()) return [];
      var parsed = JSON.parse(txt);
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return null;
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // Render Markdown safely while protecting LaTeX math expressions for KaTeX
  function renderMarkdownWithMath(rawText, containerEl) {
    var text = String(rawText || "");
    var tokens = [];
    function stash(match) {
      var id = "@@MATH_TOKEN_" + tokens.length + "@@";
      tokens.push(match);
      return id;
    }

    // Protect fenced code blocks first
    text = text.replace(/```([\w-]*)\n([\s\S]*?)```/g, function (_, lang, code) {
      var id = "@@CODE_TOKEN_" + tokens.length + "@@";
      tokens.push('<pre><code class="lang-' + escapeHtml(lang) + '">' + escapeHtml(code) + "</code></pre>");
      return id;
    });

    // Protect display & inline LaTeX
    text = text.replace(/\$\$[\s\S]*?\$\$/g, stash);
    text = text.replace(/\\\[[\s\S]*?\\\]/g, stash);
    text = text.replace(/\\\([\s\S]*?\\\)/g, stash);
    text = text.replace(/\$(?!\s)([^\n$]+?)(?!\s)\$/g, stash);

    // Escape remaining HTML
    text = escapeHtml(text);

    // Inline code
    text = text.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    // Links [label](https://...)
    text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Bold & italic
    text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");

    // Line-by-line block conversion (headings, lists, paragraphs)
    var lines = text.split(/\r?\n/);
    var out = [];
    var inList = null;

    function closeList() {
      if (inList) { out.push("</" + inList + ">"); inList = null; }
    }

    for (var i = 0; i < lines.length; i++) {
      var line = lines[i];
      if (/^@@CODE_TOKEN_\d+@@$/.test(line.trim())) {
        closeList();
        out.push(line.trim());
      } else if (/^###\s+(.+)$/.test(line)) {
        closeList();
        out.push("<h5>" + line.replace(/^###\s+/, "") + "</h5>");
      } else if (/^##\s+(.+)$/.test(line)) {
        closeList();
        out.push("<h4>" + line.replace(/^##\s+/, "") + "</h4>");
      } else if (/^#\s+(.+)$/.test(line)) {
        closeList();
        out.push("<h4>" + line.replace(/^#\s+/, "") + "</h4>");
      } else if (/^\s*[-*]\s+(.+)$/.test(line)) {
        if (inList !== "ul") { closeList(); out.push("<ul>"); inList = "ul"; }
        out.push("<li>" + line.replace(/^\s*[-*]\s+/, "") + "</li>");
      } else if (/^\s*\d+\.\s+(.+)$/.test(line)) {
        if (inList !== "ol") { closeList(); out.push("<ol>"); inList = "ol"; }
        out.push("<li>" + line.replace(/^\s*\d+\.\s+/, "") + "</li>");
      } else if (/^>\s?(.*)$/.test(line)) {
        closeList();
        out.push("<blockquote>" + line.replace(/^>\s?/, "") + "</blockquote>");
      } else if (line.trim() === "") {
        closeList();
      } else {
        closeList();
        out.push("<p>" + line + "</p>");
      }
    }
    closeList();

    var html = out.join("\n");
    for (var t = 0; t < tokens.length; t++) {
      html = html.replace("@@CODE_TOKEN_" + t + "@@", function () { return tokens[t]; });
      html = html.replace("@@MATH_TOKEN_" + t + "@@", function () { return escapeHtml(tokens[t]); });
    }

    containerEl.innerHTML = html;
    if (typeof window.renderMathInElement === "function") {
      try {
        window.renderMathInElement(containerEl, {
          delimiters: [
            { left: "$$", right: "$$", display: true },
            { left: "\\[", right: "\\]", display: true },
            { left: "$", right: "$", display: false },
            { left: "\\(", right: "\\)", display: false }
          ],
          throwOnError: false
        });
      } catch (_) {}
    }
  }

  function buildQaIndexMarkdown(conversations) {
    var lines = [
      "# Saved Follow-Up Q&A Index",
      "",
      "Exported from ML Mastery study companion. `[UNMERGED]` threads are ready for curriculum integration.",
      ""
    ];
    if (!conversations.length) {
      lines.push("_No follow-up conversations logged yet._");
      return lines.join("\n");
    }
    var sorted = conversations.slice().sort(function (a, b) {
      return (b.updatedAt || "").localeCompare(a.updatedAt || "");
    });
    sorted.forEach(function (conv) {
      var status = conv.mergedIntoSite ? "[MERGED]" : "[UNMERGED]";
      var flag = conv.flagForUpdate ? " [FLAGGED FOR UPDATE]" : "";
      if (conv.kind === "feedback") {
        var act = String(conv.actionType || "revise").toUpperCase();
        lines.push("## " + status + " [FEEDBACK · " + act + "] " + (conv.sectionTitle || "General ML"));
        lines.push("- **Feedback ID**: `" + conv.id + "`");
        if (conv.sectionId) lines.push("- **Section ID**: `" + conv.sectionId + "`");
        lines.push("- **Action**: `" + (conv.actionType || "revise") + "`");
        lines.push("- **Updated**: " + (conv.updatedAt || ""));
        if (conv.highlightedQuote) lines.push("- **Highlighted Passage**: > " + conv.highlightedQuote);
        lines.push("");
        lines.push(conv.feedbackText || (conv.messages && conv.messages[0] && conv.messages[0].text) || "");
        lines.push("", "---", "");
        return;
      }
      lines.push("## " + status + flag + " " + (conv.sectionTitle || "General ML"));
      lines.push("- **Thread ID**: `" + conv.id + "`");
      lines.push("- **Updated**: " + (conv.updatedAt || ""));
      if (conv.model) lines.push("- **Model**: `" + conv.model + "`");
      if (conv.highlightedQuote) lines.push("- **Highlighted Passage**: > " + conv.highlightedQuote);
      lines.push("");
      (conv.messages || []).forEach(function (m) {
        lines.push("### " + (m.role === "user" ? "**User**" : "**Assistant**"));
        lines.push(m.text || "");
        lines.push("");
        if (m.citations && m.citations.length) {
          lines.push("**Sources:**");
          m.citations.forEach(function (c) {
            lines.push("- [" + c.title + "](" + c.uri + ")");
          });
          lines.push("");
        }
      });
      lines.push("---", "");
    });
    return lines.join("\n");
  }

  async function syncToConnectedFolder() {
    if (!state.dirHandle) return;
    try {
      var jsonFile = await state.dirHandle.getFileHandle("conversations.json", { create: true });
      var w1 = await jsonFile.createWritable();
      await w1.write(JSON.stringify(state.conversations, null, 2));
      await w1.close();

      var mdFile = await state.dirHandle.getFileHandle("qa-index.md", { create: true });
      var w2 = await mdFile.createWritable();
      await w2.write(buildQaIndexMarkdown(state.conversations));
      await w2.close();
    } catch (err) {
      console.warn("Folder sync failed:", err);
    }
  }

  function saveLocalMirror() {
    try {
      localStorage.setItem(LS_KEY_CONVS, JSON.stringify(state.conversations));
    } catch (_) {}
  }

  function loadLocalMirror() {
    try {
      var raw = localStorage.getItem(LS_KEY_CONVS);
      if (raw) {
        var parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed;
      }
    } catch (_) {}
    return [];
  }

  async function syncFromDiskOrMerge(isInitialConnect) {
    if (!state.dirHandle) return;
    var diskArr = await readDiskConversations(state.dirHandle);
    if (isInitialConnect) {
      // On explicit folder pick, preserve any items created before connecting and union with disk
      if (Array.isArray(diskArr)) {
        var byId = {};
        diskArr.forEach(function (c) { if (c && c.id) byId[c.id] = c; });
        state.conversations.forEach(function (c) { if (c && c.id && !byId[c.id]) byId[c.id] = c; });
        state.conversations = Object.keys(byId).map(function (k) { return byId[k]; });
        saveLocalMirror();
      }
      await syncToConnectedFolder();
    } else if (Array.isArray(diskArr)) {
      // On returning sessions, disk qa-logs/conversations.json is authoritative
      state.conversations = diskArr;
      saveLocalMirror();
    } else {
      await syncToConnectedFolder();
    }
  }

  async function tryRestoreSavedFolder() {
    if (state.serverMode || typeof window.showDirectoryPicker !== "function") return;
    var saved = await idbGetHandle();
    if (!saved) return;
    try {
      var perm = typeof saved.queryPermission === "function"
        ? await saved.queryPermission({ mode: "readwrite" })
        : "prompt";
      if (perm === "granted") {
        state.dirHandle = await resolveQaLogsDir(saved);
        state.pendingDirHandle = null;
        state.needsFolderResume = false;
        await syncFromDiskOrMerge(false);
      } else {
        state.pendingDirHandle = saved;
        state.needsFolderResume = true;
      }
    } catch (_) {
      state.pendingDirHandle = null;
      state.needsFolderResume = false;
    }
  }

  async function detectBackend() {
    var host = window.location.hostname;
    if (window.location.protocol.indexOf("http") === 0 && (host === "localhost" || host === "127.0.0.1")) {
      try {
        var res = await fetch("/api/health", { cache: "no-store" });
        if (res.ok) {
          var data = await res.json();
          if (data && data.ok) {
            state.serverMode = true;
            state.hasEnvKey = Boolean(data.hasEnvKey);
            return;
          }
        }
      } catch (_) {}
    }
    state.serverMode = false;
    state.hasEnvKey = false;
  }

  async function loadConversations() {
    if (state.serverMode) {
      try {
        var res = await fetch("/api/conversations", { cache: "no-store" });
        if (res.ok) {
          var arr = await res.json();
          if (Array.isArray(arr)) {
            state.conversations = arr;
            saveLocalMirror();
            return state.conversations;
          }
        }
      } catch (_) {}
    }
    state.conversations = loadLocalMirror();
    return state.conversations;
  }

  async function upsertConversation(conv) {
    var idx = state.conversations.findIndex(function (c) { return c.id === conv.id; });
    if (idx >= 0) state.conversations[idx] = conv;
    else state.conversations.unshift(conv);
    saveLocalMirror();

    if (state.serverMode) {
      await fetch("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(conv)
      });
    } else if (state.dirHandle) {
      await syncToConnectedFolder();
    }
    return state.conversations;
  }

  async function deleteConversation(id) {
    state.conversations = state.conversations.filter(function (c) { return c.id !== id; });
    saveLocalMirror();
    if (state.serverMode) {
      await fetch("/api/conversations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "delete", id: id })
      });
    } else if (state.dirHandle) {
      await syncToConnectedFolder();
    }
    return state.conversations;
  }

  function extractGenerateContentOutput(json) {
    var cand = json && json.candidates && json.candidates[0];
    if (!cand) {
      var errMsg = (json && json.error && json.error.message) || "Empty response from Gemini API.";
      throw new Error(errMsg);
    }
    var parts = (cand.content && cand.content.parts) || [];
    var text = parts.map(function (p) { return p.text || ""; }).join("\n").trim();
    if (!text && cand.finishReason) {
      text = "_Model finished with status: " + cand.finishReason + "_";
    }

    var gm = cand.groundingMetadata || {};
    var queries = Array.isArray(gm.webSearchQueries) ? gm.webSearchQueries : [];
    var chunks = Array.isArray(gm.groundingChunks) ? gm.groundingChunks : [];
    var seen = {};
    var citations = [];
    chunks.forEach(function (ch) {
      if (ch && ch.web && ch.web.uri && !seen[ch.web.uri]) {
        seen[ch.web.uri] = true;
        citations.push({
          title: ch.web.title || ch.web.uri,
          uri: ch.web.uri
        });
      }
    });
    return { text: text, webSearchQueries: queries, citations: citations, interactionId: null };
  }

  function extractInteractionOutput(json) {
    if (!json || json.error) {
      var errMsg = (json && json.error && json.error.message) || "Empty response from Gemini Interactions API.";
      throw new Error(errMsg);
    }
    var steps = Array.isArray(json.steps) ? json.steps : (Array.isArray(json.outputs) ? json.outputs : []);
    var textChunks = [];
    var queries = [];
    var citations = [];
    var seenUrls = {};

    function addCitation(title, uri) {
      if (!uri || seenUrls[uri]) return;
      seenUrls[uri] = true;
      citations.push({ title: title || uri, uri: uri });
    }

    steps.forEach(function (step) {
      if (!step) return;
      if (step.type === "google_search_call" && step.arguments && Array.isArray(step.arguments.queries)) {
        step.arguments.queries.forEach(function (q) {
          if (q && queries.indexOf(q) < 0) queries.push(q);
        });
      } else if (step.type === "google_search_result" && step.result) {
        if (Array.isArray(step.result.results)) {
          step.result.results.forEach(function (r) {
            if (r && (r.url || r.uri)) addCitation(r.title || r.url || r.uri, r.url || r.uri);
          });
        }
      } else if (step.type === "model_output" || step.type === "text") {
        if (typeof step.text === "string" && step.text.trim()) {
          textChunks.push(step.text.trim());
        }
        if (Array.isArray(step.annotations)) {
          step.annotations.forEach(function (ann) {
            if (ann && (ann.url || ann.uri)) addCitation(ann.title || ann.url || ann.uri, ann.url || ann.uri);
          });
        }
        if (Array.isArray(step.content)) {
          step.content.forEach(function (blk) {
            if (!blk) return;
            if (typeof blk.text === "string" && blk.text.trim()) textChunks.push(blk.text.trim());
            if (Array.isArray(blk.annotations)) {
              blk.annotations.forEach(function (ann) {
                if (ann && (ann.url || ann.uri)) addCitation(ann.title || ann.url || ann.uri, ann.url || ann.uri);
              });
            }
          });
        }
      }
    });

    var text = textChunks.join("\n\n").trim();
    if (!text && json.status && json.status !== "completed") {
      text = "_Interaction finished with status: " + json.status + "_";
    }
    if (!text) {
      throw new Error("No text output returned from Interactions API.");
    }
    return {
      text: text,
      webSearchQueries: queries,
      citations: citations,
      interactionId: json.id || null
    };
  }

  function formatApiError(rawMsg, status, useWebSearch) {
    var msg = rawMsg || ("HTTP " + status);
    var err = new Error(msg);
    err.httpStatus = status;
    err.rawMessage = msg;
    err.usedWebSearch = Boolean(useWebSearch);
    return err;
  }

  async function askGemini(opts) {
    var model = (opts.model || DEFAULT_MODEL).trim();
    var apiKey = localStorage.getItem(LS_KEY_API) || "";
    var sysPrompt =
      "You are an expert Machine Learning research companion assisting an ML specialist studying advanced ML, statistics, deep learning, RL, and computational biology.\n" +
      "Rules:\n" +
      "1. Provide mathematically rigorous, technically deep answers. Use LaTeX ($...$ inline, $$...$$ display) cleanly.\n" +
      "2. Respond in English unless the user explicitly asks for Mandarin explanations.\n" +
      "3. When web search grounding is enabled, verify recent benchmarks, 2024-2026 papers, or architectural details online and stay strictly factual.\n" +
      "Active study section: " + (opts.sectionTitle || "General ML") +
      (opts.sectionSummary ? "\nSection scope: " + opts.sectionSummary : "") +
      (opts.highlightedQuote ? "\nUser highlighted passage: \"" + opts.highlightedQuote + "\"" : "");

    var history = opts.history || [];
    var latestUserMsg = history.length ? history[history.length - 1].text : "";
    var canChain = Boolean(opts.previousInteractionId && opts.previousInteractionModel === model);

    var inputText = latestUserMsg;
    if (!canChain && history.length > 1) {
      var transcript = history.slice(0, -1).map(function (m) {
        return (m.role === "user" ? "User: " : "Assistant: ") + m.text;
      }).join("\n\n");
      inputText = "Prior conversation:\n" + transcript + "\n\nCurrent question:\n" + latestUserMsg;
    }

    async function runRequest(enableSearch) {
      if (state.serverMode) {
        var headers = { "Content-Type": "application/json" };
        if (apiKey) headers["X-Gemini-Api-Key"] = apiKey;
        var resp = await fetch("/api/ask", {
          method: "POST",
          headers: headers,
          body: JSON.stringify({
            model: model,
            input: inputText,
            system_instruction: sysPrompt,
            previous_interaction_id: canChain ? opts.previousInteractionId : null,
            useWebSearch: Boolean(enableSearch)
          })
        });
        var data = await resp.json();
        if (!resp.ok || (data && data.error)) {
          throw formatApiError(data && data.error && data.error.message, resp.status, enableSearch);
        }
        var outSrv = extractInteractionOutput(data);
        outSrv.webGrounded = Boolean(enableSearch);
        return outSrv;
      }

      if (!apiKey) {
        throw new Error("No Gemini API key set. Open the Settings tab in the Q&A drawer to add your key (or launch via start-server.bat with .env).");
      }

      var interPayload = {
        model: model,
        input: inputText,
        system_instruction: sysPrompt
      };
      if (canChain) interPayload.previous_interaction_id = opts.previousInteractionId;
      if (enableSearch) interPayload.tools = [{ type: "google_search" }];

      try {
        var interUrl = "https://generativelanguage.googleapis.com/v1beta/interactions?key=" + encodeURIComponent(apiKey);
        var interRes = await fetch(interUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(interPayload)
        });
        var interJson = await interRes.json();
        if (!interRes.ok || (interJson && interJson.error)) {
          throw formatApiError(interJson && interJson.error && interJson.error.message, interRes.status, enableSearch);
        }
        var outInter = extractInteractionOutput(interJson);
        outInter.webGrounded = Boolean(enableSearch);
        return outInter;
      } catch (err) {
        if (err && err.name !== "TypeError") throw err;
      }

      var contents = history.map(function (m) {
        return {
          role: m.role === "user" ? "user" : "model",
          parts: [{ text: m.text }]
        };
      });
      var payload = {
        contents: contents,
        systemInstruction: { parts: [{ text: sysPrompt }] }
      };
      if (enableSearch) {
        payload.tools = [{ google_search: {} }];
      }
      var url = "https://generativelanguage.googleapis.com/v1beta/models/" + encodeURIComponent(model) + ":generateContent?key=" + encodeURIComponent(apiKey);
      var directRes = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      var directJson = await directRes.json();
      if (!directRes.ok || (directJson && directJson.error)) {
        throw formatApiError(directJson && directJson.error && directJson.error.message, directRes.status, enableSearch);
      }
      var outGc = extractGenerateContentOutput(directJson);
      outGc.webGrounded = Boolean(enableSearch);
      return outGc;
    }

    var wantSearch = Boolean(opts.useWebSearch);
    try {
      return await runRequest(wantSearch);
    } catch (firstErr) {
      var isQuotaOrToolErr = firstErr && (firstErr.httpStatus === 429 || /RESOURCE_EXHAUSTED|quota|google_search|grounding|tool|not supported|permission/i.test(firstErr.message));
      if (wantSearch && isQuotaOrToolErr) {
        try {
          var fallbackRes = await runRequest(false);
          fallbackRes.webGrounded = false;
          fallbackRes.fallbackNotice = "Google Search grounding is not included on this Free-Tier model (limit=0); answered using model knowledge without web search.";
          return fallbackRes;
        } catch (secondErr) {
          if (secondErr && (secondErr.httpStatus === 429 || /RESOURCE_EXHAUSTED|quota/i.test(secondErr.message))) {
            throw new Error(
              secondErr.message +
              " — Even without Google Search, your Free-Tier project returned 429 for '" + model + "'. Check https://ai.dev/rate-limit (some accounts/regions have limit=0 on specific models) or try switching to gemini-3.1-flash-lite or gemini-3-flash-preview."
            );
          }
          throw secondErr;
        }
      }
      if (firstErr && (firstErr.httpStatus === 429 || /RESOURCE_EXHAUSTED|quota/i.test(firstErr.message))) {
        throw new Error(
          firstErr.message +
          " (Free-Tier quota exhausted or limit=0 for '" + model + "' — no charges incurred. Check https://ai.dev/rate-limit or try another Free model.)"
        );
      }
      throw firstErr;
    }
  }

  async function testApiKey(model) {
    var chosen = (model || DEFAULT_MODEL).trim();
    var res = await askGemini({
      model: chosen,
      useWebSearch: false,
      sectionTitle: "API Key Diagnostic",
      history: [{ role: "user", text: "Reply with exactly: OK" }]
    });
    return "Key works on " + chosen + " (plain text). Reply: " + res.text.slice(0, 40);
  }

  window.MLQAClient = {
    state: state,
    init: async function () {
      await detectBackend();
      await loadConversations();
      await tryRestoreSavedFolder();
      return state;
    },
    getApiKey: function () { return localStorage.getItem(LS_KEY_API) || ""; },
    setApiKey: function (key) {
      if (key) localStorage.setItem(LS_KEY_API, key.trim());
      else localStorage.removeItem(LS_KEY_API);
    },
    getSavedModel: function () {
      var m = localStorage.getItem(LS_KEY_MODEL);
      if (!m || /^gemini-2\.5-/.test(m)) {
        localStorage.setItem(LS_KEY_MODEL, DEFAULT_MODEL);
        return DEFAULT_MODEL;
      }
      return m;
    },
    setSavedModel: function (m) { localStorage.setItem(LS_KEY_MODEL, m); },
    upsertConversation: upsertConversation,
    deleteConversation: deleteConversation,
    askGemini: askGemini,
    testApiKey: testApiKey,
    renderMarkdownWithMath: renderMarkdownWithMath,
    buildQaIndexMarkdown: function () { return buildQaIndexMarkdown(state.conversations); },
    connectFolder: async function () {
      if (typeof window.showDirectoryPicker !== "function") {
        throw new Error("File System Access API is not supported in this browser. Use Chrome/Edge or run start-server.bat.");
      }
      var picked = await window.showDirectoryPicker({ mode: "readwrite" });
      var resolved = await resolveQaLogsDir(picked);
      state.dirHandle = resolved;
      state.pendingDirHandle = null;
      state.needsFolderResume = false;
      await idbSaveHandle(resolved);
      await syncFromDiskOrMerge(true);
      return state.dirHandle.name;
    },
    resumeFolderSync: async function () {
      if (!state.pendingDirHandle) return this.connectFolder();
      var perm = await state.pendingDirHandle.requestPermission({ mode: "readwrite" });
      if (perm !== "granted") {
        throw new Error("Folder write permission was not granted.");
      }
      var resolved = await resolveQaLogsDir(state.pendingDirHandle);
      state.dirHandle = resolved;
      state.pendingDirHandle = null;
      state.needsFolderResume = false;
      await idbSaveHandle(resolved);
      await syncFromDiskOrMerge(false);
      return state.dirHandle.name;
    }
  };
})();
