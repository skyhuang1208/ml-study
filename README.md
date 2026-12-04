# ML Mastery — Interactive ML Engineering Reference & Research Companion

[![Live Website](https://img.shields.io/badge/Live%20Site-GitHub%20Pages-2ea44f?style=flat-square)](https://skyhuang1208.github.io/ml-study/)
[![Advanced Companion](https://img.shields.io/badge/Track-Advanced%20Math%20%26%20Theory-6f42c1?style=flat-square)](https://skyhuang1208.github.io/ml-study/advanced.html)
[![Built with Antigravity](https://img.shields.io/badge/Built%20with-Google%20Antigravity-4285F4?style=flat-square)](https://github.com/skyhuang1208/ml-study)

An interactive Machine Learning study and engineering reference built for mid-to-senior ML engineers and researchers. It combines concept-first explanations, Distill/Tufte-inspired margin visuals, 9 interactive HTML5 Canvas labs, a dedicated **Advanced Math & Theory** companion track, and an embedded **Follow-Up Q&A + Feedback** workflow with rolling curriculum updates.

---

## Live Website

- **Core Guide (Concept-First Engineering Reference):** https://skyhuang1208.github.io/ml-study/
- **Advanced Math & Theory Companion:** https://skyhuang1208.github.io/ml-study/advanced.html

---

## Built with Antigravity

This project was generated and iteratively refined in collaboration with **Google Antigravity**, an agentic AI coding assistant.

Rather than writing static notes from scratch, this repository was developed through a **human-in-the-loop rolling curriculum workflow** powered by Antigravity:

1. **Zero-Build Architecture & Interactive Visuals:** Antigravity scaffolded the zero-build static web app (`index.html`, `advanced.html`, `styles.css`, `app.js`), the 9 interactive Canvas labs (`visuals.js`), inline SVG diagrams, and the lightweight PowerShell local backend (`serve.ps1`).
2. **Study → Ask / Critique → Merge Loop:** While studying any section, follow-up questions (via Gemini or Web AI tools) and inline section feedback (`✎ Feedback`) are logged directly into [`qa-logs/`](qa-logs/).
3. **Iterative Synthesis:** In subsequent sessions, Antigravity reads `[UNMERGED]` entries in [`qa-logs/conversations.json`](qa-logs/conversations.json) and [`qa-logs/qa-index.md`](qa-logs/qa-index.md), refines the Core Guide (`content/*.js`) for clarity and engineering intuition, preserves graduate-level derivations in the Advanced Companion (`content-advanced/*.js`), and marks integrated threads as `[MERGED]`.

---

## What's Inside

### Curriculum (7 Modules · 25 Sections across Core & Advanced Tracks)

| Module | Topic | Interactive Lab(s) |
| :--- | :--- | :--- |
| **01** | Generalization, Regularization & Optimization | Bias–Variance / Double Descent, L1 vs. L2 Geometry |
| **02** | Statistics, A/B Testing & Classification Metrics | Hypothesis Power Explorer, ROC vs. Precision–Recall Curves |
| **03** | Tree Ensembles: Random Forests, GBDT, XGBoost & LightGBM | XGBoost 2nd-Order Split Gain Explorer |
| **04** | Deep Learning Core: Activations, Initialization & Optimizers | Activation Functions Explorer, Optimizer Race (SGD / Momentum / AdamW) |
| **05** | Transformers, LLMs, Diffusion, Distillation & Quantization | Attention & KV Cache Memory Explorer, Diffusion vs. Flow Matching |
| **06** | Reinforcement Learning & Preference Alignment | — |
| **07** | AI for Biology & Scientific Discovery | — |

### Key Features

- **Dual-Track Learning:** Switch cleanly between the practical **Core Guide** (`index.html`) and formal derivations in the **Advanced Companion** (`advanced.html`) via synchronized section anchors.
- **Distill / Tufte Layout:** Top module dropdown navigation, hanging section sidebar, light/dark themes, KaTeX math rendering, and wide right-margin callouts & diagrams (`.prose-with-aside` + `.margin-aside`).
- **9 Interactive HTML5 Canvas Labs:** Live parameter sliders for Bias–Variance & Double Descent, L1/L2 sparsity geometry, statistical power, ROC-AUC vs. PR-AUC under class imbalance, XGBoost split gain, activations, optimizer trajectories, transformer KV cache sizing, and diffusion/flow matching.
- **Embedded Follow-Up Q&A & Inline Feedback:** Highlight any passage or open a section's **Ask AI** / **Feedback** action bar using either **Web UI Mode (Free · No Key)** (copy structured prompt + open Gemini/Perplexity/ChatGPT, paste answer back) or **API Mode** (Gemini Interactions API with optional local proxy).

---

## Running Locally

### Option A: Use the Public Website
Open https://skyhuang1208.github.io/ml-study/ directly in any modern browser. Study progress and local Q&A/feedback notes persist in `localStorage` and can be exported as `.md` / `.json` anytime.

### Option B: Local Server Mode (Windows · Auto-Saves `qa-logs/` & Proxies `.env` API Key)
1. Copy `.env.example` to `.env` and add `GEMINI_API_KEY=...` (only needed for API Mode; Web UI Mode needs no key).
2. Double-click `start-server.bat` or run:
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File serve.ps1
   ```
3. Visit `http://127.0.0.1:8765/`.
4. All Q&A threads and section feedback automatically save to `qa-logs/conversations.json` and `qa-logs/qa-index.md`.

### Option C: Direct Static File Mode
Open `index.html` directly from disk in Chrome or Edge (no build step or server required). Use **Sync Folder** (File System Access API) in the drawer to sync `qa-logs/` automatically across reloads.

---

## Project Structure

```text
ml-study/
├── index.html             # Core Guide (mid-to-senior ML engineering reference)
├── advanced.html          # Advanced Math & Theory Companion track
├── styles.css             # Responsive Distill/Tufte styling & light/dark themes
├── app.js                 # Curriculum renderer, top dropdowns, action bars & Q&A UI
├── qa-client.js           # Web UI / Gemini Interactions API client & folder auto-sync
├── visuals.js             # 9 interactive HiDPI HTML5 Canvas labs
├── content/               # 7 Core Guide module files (01-*.js .. 07-*.js)
├── content-advanced/      # 7 Advanced Math & Theory module files
├── qa-logs/               # Logged Q&As (conversations.json) & index (qa-index.md)
├── serve.ps1              # Zero-dependency Windows PowerShell 5.1 local server & proxy
├── start-server.bat       # One-click local server launcher
└── .env.example           # Environment template for optional Gemini API key
```

---

## Rolling Update Workflow with Antigravity

1. While reading, click **✎ Feedback** or **✦ Ask AI** (at the top or bottom of any section, or via text highlight).
2. Saved threads/feedback are tagged `[UNMERGED]` in `qa-logs/qa-index.md` and `qa-logs/conversations.json`.
3. In your next **Antigravity** session, prompt:
   > "Check the feedback and Q&A logs in `qa-logs/` and update or revise the curriculum contents."
