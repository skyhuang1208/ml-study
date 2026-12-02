(function () {
  function cssVar(name, fallback) {
    var val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return val || fallback;
  }

  function setupHiDPICanvas(canvas, cssW, cssH) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }

  // Deterministic PRNG for reproducible lab sampling
  function mulberry32(seed) {
    return function () {
      var t = (seed += 0x6d2b79f5);
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randn(rng) {
    var u = Math.max(1e-7, rng());
    var v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }

  function solveLinearSystem(A, b) {
    var n = b.length;
    var M = A.map(function (row, i) { return row.slice().concat([b[i]]); });
    for (var col = 0; col < n; col++) {
      var pivot = col;
      for (var r = col + 1; r < n; r++) {
        if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
      }
      var tmp = M[col]; M[col] = M[pivot]; M[pivot] = tmp;
      var diag = M[col][col];
      if (Math.abs(diag) < 1e-12) diag = 1e-12;
      for (var c = col; c <= n; c++) M[col][c] /= diag;
      for (var r2 = 0; r2 < n; r2++) {
        if (r2 === col) continue;
        var factor = M[r2][col];
        for (var c2 = col; c2 <= n; c2++) {
          M[r2][c2] -= factor * M[col][c2];
        }
      }
    }
    return M.map(function (row) { return row[n]; });
  }

  function erf(x) {
    var sign = x >= 0 ? 1 : -1;
    x = Math.abs(x);
    var t = 1 / (1 + 0.3275911 * x);
    var y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return sign * y;
  }

  function normCdf(z) {
    return 0.5 * (1 + erf(z / Math.SQRT2));
  }

  function normPdf(z) {
    return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  }

  function normInv(p) {
    // Rational approximation (Acklam)
    var a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0];
    var b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    var c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0, -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0];
    var d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0, 3.754408661907416e0];
    var plow = 0.02425, phigh = 1 - plow;
    var q, r;
    if (p < plow) {
      q = Math.sqrt(-2 * Math.log(p));
      return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    if (p > phigh) {
      q = Math.sqrt(-2 * Math.log(1 - p));
      return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
              ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    }
    q = p - 0.5;
    r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }

  // 1. Bias-Variance & Double Descent Simulator
  function initBiasVarianceLab(root) {
    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · Bias–Variance &amp; Interpolation Spike</div></div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Polynomial Degree d: <strong data-out="deg">4</strong><input type="range" min="1" max="15" step="1" value="4" data-in="deg"/></label>' +
        '<label class="lab-control">Noise σ: <strong data-out="noise">0.25</strong><input type="range" min="0.05" max="0.65" step="0.05" value="0.25" data-in="noise"/></label>' +
        '<label class="lab-control">Ridge λ: <strong data-out="reg">1e-6</strong><input type="range" min="-6" max="0" step="0.5" value="-6" data-in="reg"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="260"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var degIn = root.querySelector('[data-in="deg"]');
    var noiseIn = root.querySelector('[data-in="noise"]');
    var regIn = root.querySelector('[data-in="reg"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    function trueFn(x) { return Math.sin(1.4 * Math.PI * x) + 0.25 * Math.cos(2.6 * Math.PI * x); }

    function fitPoly(xs, ys, deg, lambda) {
      var m = deg + 1;
      var A = Array.from({ length: m }, function () { return new Array(m).fill(0); });
      var b = new Array(m).fill(0);
      for (var i = 0; i < xs.length; i++) {
        var row = new Array(m);
        row[0] = 1;
        for (var j = 1; j < m; j++) row[j] = row[j - 1] * xs[i];
        for (var r = 0; r < m; r++) {
          b[r] += row[r] * ys[i];
          for (var c = 0; c < m; c++) A[r][c] += row[r] * row[c];
        }
      }
      for (var d = 1; d < m; d++) A[d][d] += lambda;
      A[0][0] += 1e-10;
      return solveLinearSystem(A, b);
    }

    function evalPoly(w, x) {
      var s = 0, p = 1;
      for (var i = 0; i < w.length; i++) { s += w[i] * p; p *= x; }
      return s;
    }

    function computeCurveStats(d, sigma, lambda) {
      var K = 16, nTrain = 12;
      var grid = [];
      for (var g = 0; g <= 40; g++) grid.push(-0.95 + (1.9 * g) / 40);
      var preds = Array.from({ length: K }, function () { return []; });
      var sampleSets = [];
      for (var k = 0; k < K; k++) {
        var rng = mulberry32(101 + k * 37);
        var xs = [], ys = [];
        for (var i = 0; i < nTrain; i++) {
          var x = -0.92 + (1.84 * i) / (nTrain - 1) + (rng() - 0.5) * 0.08;
          xs.push(x);
          ys.push(trueFn(x) + sigma * randn(rng));
        }
        var w = fitPoly(xs, ys, d, lambda);
        sampleSets.push({ xs: xs, ys: ys, w: w });
        for (var gi = 0; gi < grid.length; gi++) {
          preds[k].push(Math.max(-4, Math.min(4, evalPoly(w, grid[gi]))));
        }
      }
      var bias2 = 0, variance = 0;
      var meanPred = [];
      for (var gi2 = 0; gi2 < grid.length; gi2++) {
        var m = 0;
        for (var k2 = 0; k2 < K; k2++) m += preds[k2][gi2];
        m /= K;
        meanPred.push(m);
        var diff = m - trueFn(grid[gi2]);
        bias2 += diff * diff;
        var v = 0;
        for (var k3 = 0; k3 < K; k3++) {
          var dv = preds[k3][gi2] - m;
          v += dv * dv;
        }
        variance += v / K;
      }
      bias2 /= grid.length;
      variance /= grid.length;
      return { grid: grid, meanPred: meanPred, preds: preds, sampleSets: sampleSets, bias2: bias2, variance: variance, mse: bias2 + variance + sigma * sigma };
    }

    function draw() {
      var d = parseInt(degIn.value, 10);
      var sigma = parseFloat(noiseIn.value);
      var regPow = parseFloat(regIn.value);
      var lambda = Math.pow(10, regPow);
      root.querySelector('[data-out="deg"]').textContent = d + (d >= 11 ? " (n=12 interp!)" : "");
      root.querySelector('[data-out="noise"]').textContent = sigma.toFixed(2);
      root.querySelector('[data-out="reg"]').textContent = lambda < 0.01 ? lambda.toExponential(0) : lambda.toFixed(2);

      var W = 760, H = 260;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var muted = cssVar("--ink-muted", "#666");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var rose = cssVar("--rose", "#be123c");
      var amber = cssVar("--amber", "#b45309");

      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, W, H);

      var cur = computeCurveStats(d, sigma, lambda);

      // Left Panel: Function Fits (x in [20, 380])
      var lx0 = 36, ly0 = 28, lw = 330, lh = 205;
      ctx.strokeStyle = border; ctx.strokeRect(lx0, ly0, lw, lh);
      function mapX(x) { return lx0 + ((x + 1) / 2) * lw; }
      function mapY(y) { return ly0 + lh / 2 - (y / 2.2) * (lh / 2); }

      // Resampled fits
      ctx.lineWidth = 1;
      ctx.strokeStyle = "rgba(130, 140, 160, 0.35)";
      for (var k = 0; k < cur.preds.length; k++) {
        ctx.beginPath();
        for (var i = 0; i < cur.grid.length; i++) {
          var px = mapX(cur.grid[i]), py = Math.max(ly0, Math.min(ly0 + lh, mapY(cur.preds[k][i])));
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      // Sample points from draw 0
      ctx.fillStyle = muted;
      var s0 = cur.sampleSets[0];
      for (var si = 0; si < s0.xs.length; si++) {
        ctx.beginPath();
        ctx.arc(mapX(s0.xs[si]), Math.max(ly0 + 3, Math.min(ly0 + lh - 3, mapY(s0.ys[si]))), 3, 0, Math.PI * 2);
        ctx.fill();
      }

      // True function
      ctx.strokeStyle = teal; ctx.lineWidth = 2.2; ctx.beginPath();
      for (var gi = 0; gi < cur.grid.length; gi++) {
        var tx = mapX(cur.grid[gi]), ty = mapY(trueFn(cur.grid[gi]));
        if (gi === 0) ctx.moveTo(tx, ty); else ctx.lineTo(tx, ty);
      }
      ctx.stroke();

      // Mean estimator f_bar
      ctx.strokeStyle = accent; ctx.lineWidth = 2.2; ctx.setLineDash([5, 4]); ctx.beginPath();
      for (var mi = 0; mi < cur.grid.length; mi++) {
        var mx = mapX(cur.grid[mi]), my = Math.max(ly0, Math.min(ly0 + lh, mapY(cur.meanPred[mi])));
        if (mi === 0) ctx.moveTo(mx, my); else ctx.lineTo(mx, my);
      }
      ctx.stroke(); ctx.setLineDash([]);

      ctx.fillStyle = ink; ctx.font = "600 11px Inter, sans-serif";
      ctx.fillText("Resampled Fits (n=12) · True f*(x) vs Mean f̄(x)", lx0, 18);

      // Right Panel: Risk vs Degree (x in [415, 740])
      var rx0 = 420, ry0 = 28, rw = 320, rh = 205;
      ctx.strokeStyle = border; ctx.strokeRect(rx0, ry0, rw, rh);
      var allDegs = [];
      var maxVal = 0.8;
      for (var dd = 1; dd <= 15; dd++) {
        var st = dd === d ? cur : computeCurveStats(dd, sigma, lambda);
        allDegs.push(st);
        maxVal = Math.max(maxVal, Math.min(4.5, st.mse));
      }
      var yCap = Math.min(4.5, maxVal * 1.08);
      function rMapX(dd) { return rx0 + ((dd - 1) / 14) * rw; }
      function rMapY(val) { return ry0 + rh - (Math.min(yCap, val) / yCap) * (rh - 12); }

      function plotSeries(key, color, dash) {
        ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dash || []);
        ctx.beginPath();
        for (var idx = 0; idx < allDegs.length; idx++) {
          var x = rMapX(idx + 1), y = rMapY(allDegs[idx][key]);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke(); ctx.setLineDash([]);
      }
      plotSeries("bias2", amber, [4, 3]);
      plotSeries("variance", rose, [4, 3]);
      plotSeries("mse", accent, []);

      // Current d vertical marker
      var cx = rMapX(d);
      ctx.strokeStyle = ink; ctx.lineWidth = 1.2; ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(cx, ry0); ctx.lineTo(cx, ry0 + rh); ctx.stroke(); ctx.setLineDash([]);

      ctx.fillStyle = ink; ctx.font = "600 11px Inter, sans-serif";
      ctx.fillText("Error vs Degree d (1..15) · Peak near d≈11–12", rx0, 18);
      ctx.font = "10.5px monospace";
      ctx.fillStyle = accent; ctx.fillText("— Total MSE", rx0 + 8, ry0 + 16);
      ctx.fillStyle = amber; ctx.fillText("-- Bias²", rx0 + 100, ry0 + 16);
      ctx.fillStyle = rose; ctx.fillText("-- Variance", rx0 + 165, ry0 + 16);

      readout.innerHTML =
        "<span>Degree d = " + d + "</span>" +
        "<span>Bias² = " + cur.bias2.toFixed(3) + "</span>" +
        "<span>Variance = " + cur.variance.toFixed(3) + "</span>" +
        "<span>σ² = " + (sigma * sigma).toFixed(3) + "</span>" +
        "<span>Total MSE = " + cur.mse.toFixed(3) + "</span>";
    }

    [degIn, noiseIn, regIn].forEach(function (el) { el.addEventListener("input", draw); });
    root._redraw = draw;
    draw();
  }

  // 2. L1 Diamond vs L2 Circle Constraint Lab
  function initL1L2Lab(root) {
    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · L₁ Polytope Sparsity vs. L₂ Spherical Shrinkage</div></div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Budget Radius t: <strong data-out="t">1.00</strong><input type="range" min="0.35" max="2.10" step="0.05" value="1.00" data-in="t"/></label>' +
        '<label class="lab-control">Correlation ρ: <strong data-out="rho">0.45</strong><input type="range" min="-0.75" max="0.75" step="0.05" value="0.45" data-in="rho"/></label>' +
        '<label class="lab-control">OLS Angle °: <strong data-out="ang">22°</strong><input type="range" min="8" max="82" step="2" value="22" data-in="ang"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="270"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var tIn = root.querySelector('[data-in="t"]');
    var rhoIn = root.querySelector('[data-in="rho"]');
    var angIn = root.querySelector('[data-in="ang"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    function draw() {
      var t = parseFloat(tIn.value);
      var rho = parseFloat(rhoIn.value);
      var angDeg = parseFloat(angIn.value);
      root.querySelector('[data-out="t"]').textContent = t.toFixed(2);
      root.querySelector('[data-out="rho"]').textContent = rho.toFixed(2);
      root.querySelector('[data-out="ang"]').textContent = angDeg + "°";

      var rad = (angDeg * Math.PI) / 180;
      var ols = [1.85 * Math.cos(rad), 1.85 * Math.sin(rad)];
      // Loss: (w - ols)^T H (w - ols), H = [[1, rho], [rho, 1.3]]
      function loss(w1, w2) {
        var d1 = w1 - ols[0], d2 = w2 - ols[1];
        return d1 * d1 + 2 * rho * d1 * d2 + 1.3 * d2 * d2;
      }

      // Solve L1 & L2 constrained argmin via dense grid/boundary search
      var bestL1 = { val: Infinity, w1: 0, w2: 0 };
      var bestL2 = { val: Infinity, w1: 0, w2: 0 };
      if (Math.abs(ols[0]) + Math.abs(ols[1]) <= t) {
        bestL1 = { val: 0, w1: ols[0], w2: ols[1] };
      } else {
        for (var i = 0; i <= 1200; i++) {
          var u = (i / 1200) * 4 - 2; // 4 edges of diamond
          var w1, w2;
          if (u < -1) { var f = u + 2; w1 = -t + f * t; w2 = f * t; }
          else if (u < 0) { var f2 = u + 1; w1 = f2 * t; w2 = t - f2 * t; }
          else if (u < 1) { var f3 = u; w1 = t - f3 * t; w2 = -f3 * t; }
          else { var f4 = u - 1; w1 = -f4 * t; w2 = -t + f4 * t; }
          var lv = loss(w1, w2);
          if (lv < bestL1.val) bestL1 = { val: lv, w1: w1, w2: w2 };
        }
      }
      if (Math.hypot(ols[0], ols[1]) <= t) {
        bestL2 = { val: 0, w1: ols[0], w2: ols[1] };
      } else {
        for (var j = 0; j < 1200; j++) {
          var th = (j / 1200) * Math.PI * 2;
          var cw1 = t * Math.cos(th), cw2 = t * Math.sin(th);
          var lv2 = loss(cw1, cw2);
          if (lv2 < bestL2.val) bestL2 = { val: lv2, w1: cw1, w2: cw2 };
        }
      }

      var W = 760, H = 270;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var muted = cssVar("--ink-muted", "#666");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var amber = cssVar("--amber", "#b45309");

      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

      function drawPanel(cx, cy, title, kind, best) {
        var scale = 48;
        function px(x) { return cx + x * scale; }
        function py(y) { return cy - y * scale; }

        // Axes
        ctx.strokeStyle = border; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(cx - 150, cy); ctx.lineTo(cx + 150, cy); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(cx, cy - 105); ctx.lineTo(cx, cy + 105); ctx.stroke();

        // Contours around OLS
        var levels = [best.val, best.val * 0.5 + 0.15, best.val * 1.6 + 0.2];
        levels.forEach(function (lv, idx) {
          if (lv <= 1e-4) return;
          ctx.strokeStyle = idx === 0 ? amber : "rgba(140,150,170,0.45)";
          ctx.lineWidth = idx === 0 ? 1.8 : 1;
          ctx.beginPath();
          // Parametrize quadratic form H = [[1, rho], [rho, 1.3]] via Cholesky
          var l11 = 1, l21 = rho, l22 = Math.sqrt(Math.max(0.05, 1.3 - rho * rho));
          for (var s = 0; s <= 120; s++) {
            var phi = (s / 120) * Math.PI * 2;
            var z1 = Math.sqrt(lv) * Math.cos(phi);
            var z2 = Math.sqrt(lv) * Math.sin(phi);
            // L^T d = z -> d2 = z2/l22, d1 = z1 - l21*d2
            var d2 = z2 / l22, d1 = (z1 - l21 * d2) / l11;
            var gx = px(ols[0] + d1), gy = py(ols[1] + d2);
            if (s === 0) ctx.moveTo(gx, gy); else ctx.lineTo(gx, gy);
          }
          ctx.stroke();
        });

        // Feasible ball
        ctx.fillStyle = kind === "l1" ? "rgba(15, 118, 110, 0.16)" : "rgba(29, 78, 216, 0.14)";
        ctx.strokeStyle = kind === "l1" ? teal : accent;
        ctx.lineWidth = 2;
        ctx.beginPath();
        if (kind === "l1") {
          ctx.moveTo(px(t), py(0)); ctx.lineTo(px(0), py(t)); ctx.lineTo(px(-t), py(0)); ctx.lineTo(px(0), py(-t)); ctx.closePath();
        } else {
          ctx.arc(cx, cy, t * scale, 0, Math.PI * 2);
        }
        ctx.fill(); ctx.stroke();

        // OLS point & Optimum
        ctx.fillStyle = muted;
        ctx.beginPath(); ctx.arc(px(ols[0]), py(ols[1]), 4, 0, Math.PI * 2); ctx.fill();
        ctx.font = "10.5px monospace"; ctx.fillText("θ_OLS", px(ols[0]) + 6, py(ols[1]) - 4);

        ctx.fillStyle = kind === "l1" ? teal : accent;
        ctx.beginPath(); ctx.arc(px(best.w1), py(best.w2), 5.5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = ink; ctx.font = "600 12px Inter, sans-serif";
        ctx.fillText(title, cx - 140, 22);
      }

      drawPanel(190, 145, "L₁ (Lasso): Vertex Capture → θ₂ = 0", "l1", bestL1);
      ctx.strokeStyle = border; ctx.beginPath(); ctx.moveTo(380, 15); ctx.lineTo(380, H - 15); ctx.stroke();
      drawPanel(570, 145, "L₂ (Ridge): Smooth Tangency → Dense", "l2", bestL2);

      var isSparse = Math.abs(bestL1.w1) < 0.02 || Math.abs(bestL1.w2) < 0.02;
      readout.innerHTML =
        "<span>L₁ θ̂ = (" + bestL1.w1.toFixed(3) + ", " + bestL1.w2.toFixed(3) + ")" + (isSparse ? " [SPARSE!]" : "") + "</span>" +
        "<span>L₂ θ̂ = (" + bestL2.w1.toFixed(3) + ", " + bestL2.w2.toFixed(3) + ")</span>" +
        "<span>θ_OLS = (" + ols[0].toFixed(2) + ", " + ols[1].toFixed(2) + ")</span>";
    }

    [tIn, rhoIn, angIn].forEach(function (el) { el.addEventListener("input", draw); });
    root._redraw = draw;
    draw();
  }

  // 3. Hypothesis Testing, Alpha, p-value & Power Lab
  function initHypothesisLab(root) {
    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · Null H₀ vs. Alternative H₁, p-Value &amp; Statistical Power</div></div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Observed |z_obs|: <strong data-out="zobs">2.10</strong><input type="range" min="0.2" max="4.0" step="0.05" value="2.10" data-in="zobs"/></label>' +
        '<label class="lab-control">Two-sided α: <strong data-out="alpha">0.050</strong><input type="range" min="0.005" max="0.15" step="0.005" value="0.05" data-in="alpha"/></label>' +
        '<label class="lab-control">Effect Size δ (Std): <strong data-out="delta">0.30</strong><input type="range" min="0.10" max="0.80" step="0.05" value="0.30" data-in="delta"/></label>' +
        '<label class="lab-control">Per-Arm n: <strong data-out="n">140</strong><input type="range" min="20" max="400" step="10" value="140" data-in="n"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="240"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var zIn = root.querySelector('[data-in="zobs"]');
    var aIn = root.querySelector('[data-in="alpha"]');
    var dIn = root.querySelector('[data-in="delta"]');
    var nIn = root.querySelector('[data-in="n"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    function draw() {
      var zObs = parseFloat(zIn.value);
      var alpha = parseFloat(aIn.value);
      var delta = parseFloat(dIn.value);
      var n = parseInt(nIn.value, 10);

      var zCrit = normInv(1 - alpha / 2);
      var pVal = 2 * (1 - normCdf(Math.abs(zObs)));
      var mu1 = delta * Math.sqrt(n / 2);
      var beta = normCdf(zCrit - mu1) - normCdf(-zCrit - mu1);
      var power = 1 - beta;
      var z80 = normInv(0.8);
      var nReq = Math.ceil((2 * Math.pow(zCrit + z80, 2)) / (delta * delta));

      root.querySelector('[data-out="zobs"]').textContent = zObs.toFixed(2);
      root.querySelector('[data-out="alpha"]').textContent = alpha.toFixed(3);
      root.querySelector('[data-out="delta"]').textContent = delta.toFixed(2);
      root.querySelector('[data-out="n"]').textContent = n;

      var W = 760, H = 240;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var rose = cssVar("--rose", "#be123c");
      var amber = cssVar("--amber", "#b45309");

      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
      var padL = 36, padR = 24, baseY = 205, topY = 30;
      var zMin = -3.8, zMax = Math.max(5.8, mu1 + 3.2);
      function mx(z) { return padL + ((z - zMin) / (zMax - zMin)) * (W - padL - padR); }
      function my(pdf) { return baseY - pdf * 380; }

      // Shade alpha/2 tails under H0
      ctx.fillStyle = "rgba(190, 18, 60, 0.24)";
      [[-zMax, -zCrit], [zCrit, zMax]].forEach(function (seg) {
        ctx.beginPath();
        ctx.moveTo(mx(seg[0]), baseY);
        for (var z = seg[0]; z <= seg[1]; z += 0.05) ctx.lineTo(mx(z), my(normPdf(z)));
        ctx.lineTo(mx(seg[1]), baseY);
        ctx.closePath(); ctx.fill();
      });

      // Shade Power (H1 > zCrit)
      ctx.fillStyle = "rgba(15, 118, 110, 0.18)";
      ctx.beginPath();
      ctx.moveTo(mx(zCrit), baseY);
      for (var z2 = zCrit; z2 <= zMax; z2 += 0.05) ctx.lineTo(mx(z2), my(normPdf(z2 - mu1)));
      ctx.lineTo(mx(zMax), baseY); ctx.closePath(); ctx.fill();

      // Axis
      ctx.strokeStyle = border; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, baseY); ctx.lineTo(W - padR, baseY); ctx.stroke();

      // H0 curve
      ctx.strokeStyle = accent; ctx.lineWidth = 2.2; ctx.beginPath();
      for (var z3 = zMin; z3 <= zMax; z3 += 0.05) {
        var px = mx(z3), py = my(normPdf(z3));
        if (z3 === zMin) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // H1 curve
      ctx.strokeStyle = teal; ctx.lineWidth = 2.2; ctx.beginPath();
      for (var z4 = zMin; z4 <= zMax; z4 += 0.05) {
        var px2 = mx(z4), py2 = my(normPdf(z4 - mu1));
        if (z4 === zMin) ctx.moveTo(px2, py2); else ctx.lineTo(px2, py2);
      }
      ctx.stroke();

      // zCrit & zObs lines
      ctx.strokeStyle = rose; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(mx(zCrit), topY); ctx.lineTo(mx(zCrit), baseY); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(mx(-zCrit), topY); ctx.lineTo(mx(-zCrit), baseY); ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = amber; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(mx(zObs), topY); ctx.lineTo(mx(zObs), baseY); ctx.stroke();
      ctx.fillStyle = amber; ctx.font = "600 11px monospace";
      ctx.fillText("z_obs=" + zObs.toFixed(2), mx(zObs) + 4, topY + 12);

      ctx.fillStyle = accent; ctx.fillText("H₀: N(0,1)", mx(0) - 28, topY + 12);
      ctx.fillStyle = teal; ctx.fillText("H₁: N(" + mu1.toFixed(2) + ",1)", mx(mu1) - 34, topY + 12);
      ctx.fillStyle = ink; ctx.font = "10.5px monospace";
      ctx.fillText("z_crit=±" + zCrit.toFixed(2), mx(zCrit) + 4, baseY + 16);

      readout.innerHTML =
        "<span>z_crit = ±" + zCrit.toFixed(3) + "</span>" +
        "<span>p-value = " + (pVal < 0.0001 ? pVal.toExponential(2) : pVal.toFixed(4)) + (pVal <= alpha ? " (Reject H₀)" : " (Fail to reject)") + "</span>" +
        "<span>Power (1−β) = " + (power * 100).toFixed(1) + "%</span>" +
        "<span>n/arm for 80% power = " + nReq + "</span>";
    }

    [zIn, aIn, dIn, nIn].forEach(function (el) { el.addEventListener("input", draw); });
    root._redraw = draw;
    draw();
  }

  // 4. Activation Functions & Derivatives Explorer
  function initActivationsLab(root) {
    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · Activation Functions &amp; First Derivatives f′(x)</div></div>' +
      '<div class="lab-controls">' +
        '<div class="lab-checkbox-group">' +
          '<label><input type="checkbox" value="relu" checked/> ReLU</label>' +
          '<label><input type="checkbox" value="leaky" /> LeakyReLU(0.1)</label>' +
          '<label><input type="checkbox" value="gelu" checked/> GELU</label>' +
          '<label><input type="checkbox" value="silu" checked/> SiLU / Swish</label>' +
          '<label><input type="checkbox" value="swiglu" checked/> SwiGLU slice</label>' +
          '<label><input type="checkbox" data-deriv checked/> Show Derivative f′(x)</label>' +
        '</div>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="250"></canvas></div>' +
      '<div class="lab-readout" data-readout>Hover chart to inspect f(x) and f′(x).</div>';

    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");
    var cbs = Array.from(root.querySelectorAll('input[type="checkbox"][value]'));
    var derivCb = root.querySelector("[data-deriv]");
    var hoverX = null;

    function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }
    var fns = {
      relu: { label: "ReLU", color: "#64748b", f: function (x) { return Math.max(0, x); }, df: function (x) { return x > 0 ? 1 : 0; } },
      leaky: { label: "LeakyReLU", color: "#a855f7", f: function (x) { return x > 0 ? x : 0.1 * x; }, df: function (x) { return x > 0 ? 1 : 0.1; } },
      gelu: { label: "GELU", color: "#0f766e", f: function (x) { return x * normCdf(x); }, df: function (x) { return normCdf(x) + x * normPdf(x); } },
      silu: { label: "SiLU", color: "#1d4ed8", f: function (x) { return x * sigmoid(x); }, df: function (x) { var s = sigmoid(x); return s + x * s * (1 - s); } },
      swiglu: {
        label: "SwiGLU(W=1,V=0.6x+0.5)",
        color: "#be123c",
        f: function (x) { return (x * sigmoid(x)) * (0.6 * x + 0.5); },
        df: function (x) {
          var s = sigmoid(x), dsilu = s + x * s * (1 - s);
          return dsilu * (0.6 * x + 0.5) + (x * s) * 0.6;
        }
      }
    };

    function draw() {
      var W = 760, H = 250;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

      var xMin = -4, xMax = 4, yMin = -1.2, yMax = 3.8;
      var padL = 42, padR = 20, padT = 20, padB = 26;
      function mx(x) { return padL + ((x - xMin) / (xMax - xMin)) * (W - padL - padR); }
      function my(y) { return padT + ((yMax - y) / (yMax - yMin)) * (H - padT - padB); }

      ctx.strokeStyle = border; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, my(0)); ctx.lineTo(W - padR, my(0)); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(mx(0), padT); ctx.lineTo(mx(0), H - padB); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(padL, my(1)); ctx.lineTo(W - padR, my(1)); ctx.setLineDash([2, 3]); ctx.stroke(); ctx.setLineDash([]);

      var showDeriv = derivCb.checked;
      var active = cbs.filter(function (c) { return c.checked; }).map(function (c) { return c.value; });

      active.forEach(function (key) {
        var spec = fns[key];
        ctx.strokeStyle = spec.color; ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (var i = 0; i <= 160; i++) {
          var x = xMin + ((xMax - xMin) * i) / 160;
          var px = mx(x), py = my(spec.f(x));
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();

        if (showDeriv) {
          ctx.strokeStyle = spec.color; ctx.lineWidth = 1.4; ctx.setLineDash([4, 3]);
          ctx.beginPath();
          for (var j = 0; j <= 160; j++) {
            var x2 = xMin + ((xMax - xMin) * j) / 160;
            var px2 = mx(x2), py2 = my(spec.df(x2));
            if (j === 0) ctx.moveTo(px2, py2); else ctx.lineTo(px2, py2);
          }
          ctx.stroke(); ctx.setLineDash([]);
        }
      });

      if (hoverX !== null) {
        ctx.strokeStyle = ink; ctx.lineWidth = 1; ctx.setLineDash([2, 2]);
        ctx.beginPath(); ctx.moveTo(mx(hoverX), padT); ctx.lineTo(mx(hoverX), H - padB); ctx.stroke(); ctx.setLineDash([]);
        var items = ["<span>x = " + hoverX.toFixed(2) + "</span>"];
        active.forEach(function (k) {
          items.push("<span style='border-left:3px solid " + fns[k].color + "'>" + fns[k].label.split("(")[0] + ": f=" + fns[k].f(hoverX).toFixed(2) + " f′=" + fns[k].df(hoverX).toFixed(2) + "</span>");
        });
        readout.innerHTML = items.join("");
      } else {
        readout.innerHTML = "<span>Solid = f(x)</span><span>Dashed = f′(x)</span><span>Hover chart for exact values</span>";
      }
    }

    canvas.addEventListener("mousemove", function (e) {
      var rect = canvas.getBoundingClientRect();
      var relX = ((e.clientX - rect.left) / rect.width) * 760;
      hoverX = Math.max(-4, Math.min(4, -4 + ((relX - 42) / (760 - 62)) * 8));
      draw();
    });
    canvas.addEventListener("mouseleave", function () { hoverX = null; draw(); });
    cbs.concat([derivCb]).forEach(function (el) { el.addEventListener("change", draw); });
    root._redraw = draw;
    draw();
  }

  // 5. Causal Attention & KV-Cache Stepper Lab
  function initAttentionKVLab(root) {
    var tokens = ["The", "model", "attends", "to", "past", "tokens"];
    // Handcrafted 4D Q/K vectors so attention patterns look semantically realistic
    var Q = [
      [1.2, 0.2, 0.1, 0.5],
      [0.9, 1.3, 0.2, -0.2],
      [0.3, 1.4, 1.1, 0.2],
      [0.2, 0.5, 1.2, 0.8],
      [0.6, 0.4, 0.5, 1.4],
      [0.5, 1.3, 0.6, 1.2]
    ];
    var K = [
      [1.1, 0.1, 0.2, 0.4],
      [0.8, 1.5, 0.1, 0.0],
      [0.2, 1.1, 1.3, 0.3],
      [0.1, 0.3, 1.1, 0.6],
      [0.7, 0.5, 0.4, 1.5],
      [0.4, 1.2, 0.5, 1.1]
    ];

    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · Causal Masking &amp; KV-Cache Decode Stepper</div></div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Decode Step t: <strong data-out="step">6</strong><input type="range" min="1" max="6" step="1" value="6" data-in="step"/></label>' +
        '<div class="lab-checkbox-group">' +
          '<label><input type="checkbox" data-causal checked/> Causal Mask (−∞ for j &gt; i)</label>' +
          '<label><input type="checkbox" data-decode checked/> KV-Cache Decode Mode (only query t)</label>' +
        '</div>' +
      '</div>' +
      '<div data-matrix></div>' +
      '<div class="lab-readout" data-readout></div>';

    var stepIn = root.querySelector('[data-in="step"]');
    var causalCb = root.querySelector("[data-causal]");
    var decodeCb = root.querySelector("[data-decode]");
    var matrixWrap = root.querySelector("[data-matrix]");
    var readout = root.querySelector("[data-readout]");

    function render() {
      var t = parseInt(stepIn.value, 10);
      var causal = causalCb.checked;
      var decodeMode = decodeCb.checked;
      root.querySelector('[data-out="step"]').textContent = t + ' ("' + tokens[t - 1] + '")';

      var html = '<div class="lab-matrix-grid" style="grid-template-columns: 74px repeat(6, 1fr);">';
      html += '<div class="attn-cell" style="font-weight:700">Q \\ K</div>';
      for (var c = 0; c < 6; c++) {
        var kvTag = c < t - 1 ? " [KV]" : c === t - 1 ? " [NEW]" : "";
        html += '<div class="attn-cell" style="font-weight:600">' + tokens[c] + (decodeMode ? kvTag : "") + "</div>";
      }

      for (var i = 0; i < 6; i++) {
        var rowActive = !decodeMode || i === t - 1;
        html += '<div class="attn-cell" style="font-weight:600;opacity:' + (rowActive ? 1 : 0.4) + '">' + tokens[i] + "</div>";
        // Compute softmax row
        var logits = [];
        var maxL = -Infinity;
        for (var j = 0; j < 6; j++) {
          if (causal && j > i) { logits.push(-Infinity); continue; }
          var dot = 0;
          for (var d = 0; d < 4; d++) dot += Q[i][d] * K[j][d];
          var sc = dot / 2.0; // sqrt(4)=2
          logits.push(sc);
          if (sc > maxL) maxL = sc;
        }
        var exps = logits.map(function (v) { return v === -Infinity ? 0 : Math.exp(v - maxL); });
        var sumExp = exps.reduce(function (a, b) { return a + b; }, 0) || 1;
        for (var j2 = 0; j2 < 6; j2++) {
          if (causal && j2 > i) {
            html += '<div class="attn-cell" style="opacity:0.35">−∞</div>';
          } else {
            var p = exps[j2] / sumExp;
            var alpha = (0.08 + p * 0.72).toFixed(2);
            var bgCol = rowActive ? "rgba(29, 78, 216, " + alpha + ")" : "rgba(130, 140, 160, 0.12)";
            var txtCol = rowActive && p > 0.42 ? "#fff" : "var(--ink)";
            html += '<div class="attn-cell" style="background:' + bgCol + ";color:" + txtCol + ';opacity:' + (rowActive ? 1 : 0.45) + '">' + p.toFixed(2) + "</div>";
          }
        }
      }
      html += "</div>";
      matrixWrap.innerHTML = html;

      var opsNew = decodeMode ? t : (causal ? (t * (t + 1)) / 2 : 36);
      readout.innerHTML =
        "<span>Mode: " + (decodeMode ? "Cached Decode Step t=" + t : "Parallel Prefill") + "</span>" +
        "<span>Attention dot products this step: " + opsNew + (decodeMode ? " (O(t) vs O(t²) uncached)" : "") + "</span>" +
        "<span>Cached (K,V) slots: " + (t - 1) + " reused + 1 appended</span>";
    }

    [stepIn, causalCb, decodeCb].forEach(function (el) { el.addEventListener("input", render); el.addEventListener("change", render); });
    root._redraw = render;
    render();
  }

  // 6. XGBoost Second-Order Split Gain & Newton Leaf Weight Lab
  function initXgboostGainLab(root) {
    root.innerHTML =
      '<div class="lab-header">' +
        '<div class="lab-title">Interactive Lab · XGBoost Second-Order Split Gain &amp; Leaf Weights</div>' +
        '<div class="lab-checkbox-group">' +
          '<button type="button" class="btn-outline-xs" data-preset="clean">Clean Split</button>' +
          '<button type="button" class="btn-outline-xs" data-preset="prune">Pruned Noise</button>' +
          '<button type="button" class="btn-outline-xs" data-preset="tail">Confident Tail (Small H)</button>' +
        '</div>' +
      '</div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">G_L: <strong data-out="gl">-10.0</strong><input type="range" min="-20" max="20" step="0.5" value="-10" data-in="gl"/></label>' +
        '<label class="lab-control">H_L: <strong data-out="hl">8.0</strong><input type="range" min="0.5" max="20" step="0.5" value="8" data-in="hl"/></label>' +
        '<label class="lab-control">G_R: <strong data-out="gr">9.0</strong><input type="range" min="-20" max="20" step="0.5" value="9" data-in="gr"/></label>' +
        '<label class="lab-control">H_R: <strong data-out="hr">8.0</strong><input type="range" min="0.5" max="20" step="0.5" value="8" data-in="hr"/></label>' +
        '<label class="lab-control">L2 λ: <strong data-out="lam">1.0</strong><input type="range" min="0.1" max="10" step="0.1" value="1" data-in="lam"/></label>' +
        '<label class="lab-control">Complexity γ: <strong data-out="gam">1.5</strong><input type="range" min="0" max="8" step="0.25" value="1.5" data-in="gam"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="215"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var glIn = root.querySelector('[data-in="gl"]');
    var hlIn = root.querySelector('[data-in="hl"]');
    var grIn = root.querySelector('[data-in="gr"]');
    var hrIn = root.querySelector('[data-in="hr"]');
    var lamIn = root.querySelector('[data-in="lam"]');
    var gamIn = root.querySelector('[data-in="gam"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    root.querySelectorAll("[data-preset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var p = btn.getAttribute("data-preset");
        if (p === "clean") { glIn.value = -10; hlIn.value = 8; grIn.value = 9; hrIn.value = 8; lamIn.value = 1; gamIn.value = 1.5; }
        else if (p === "prune") { glIn.value = -3; hlIn.value = 10; grIn.value = -2.5; hrIn.value = 10; lamIn.value = 2; gamIn.value = 2.0; }
        else { glIn.value = -4; hlIn.value = 0.5; grIn.value = 3.5; hrIn.value = 0.5; lamIn.value = 5; gamIn.value = 1.0; }
        draw();
      });
    });

    function draw() {
      var gl = parseFloat(glIn.value), hl = parseFloat(hlIn.value);
      var gr = parseFloat(grIn.value), hr = parseFloat(hrIn.value);
      var lam = parseFloat(lamIn.value), gam = parseFloat(gamIn.value);
      root.querySelector('[data-out="gl"]').textContent = gl.toFixed(1);
      root.querySelector('[data-out="hl"]').textContent = hl.toFixed(1);
      root.querySelector('[data-out="gr"]').textContent = gr.toFixed(1);
      root.querySelector('[data-out="hr"]').textContent = hr.toFixed(1);
      root.querySelector('[data-out="lam"]').textContent = lam.toFixed(1);
      root.querySelector('[data-out="gam"]').textContent = gam.toFixed(2);

      var sL = 0.5 * (gl * gl) / (hl + lam);
      var sR = 0.5 * (gr * gr) / (hr + lam);
      var sP = 0.5 * Math.pow(gl + gr, 2) / (hl + hr + lam);
      var grossGain = sL + sR - sP;
      var netGain = grossGain - gam;
      var wL = -gl / (hl + lam);
      var wR = -gr / (hr + lam);
      var wP = -(gl + gr) / (hl + hr + lam);

      var W = 760, H = 215;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var muted = cssVar("--ink-muted", "#666");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var rose = cssVar("--rose", "#be123c");
      var amber = cssVar("--amber", "#b45309");

      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

      // Left chart: Structure Scores
      var maxScore = Math.max(4, sL + sR, sP + gam);
      var baseY = 178, barH = 126;
      function drawBar(x, w, val, color, label) {
        var h = (Math.max(0, val) / maxScore) * barH;
        ctx.fillStyle = color;
        ctx.fillRect(x, baseY - h, w, h);
        ctx.fillStyle = ink; ctx.font = "11px monospace";
        ctx.fillText(val.toFixed(2), x + 4, baseY - h - 5);
        ctx.fillStyle = muted; ctx.font = "11px Inter, sans-serif";
        ctx.fillText(label, x, baseY + 16);
      }

      ctx.fillStyle = ink; ctx.font = "600 12px Inter, sans-serif";
      ctx.fillText("Structure Score Reduction: (L + R) vs (Parent + γ)", 24, 22);
      ctx.strokeStyle = border; ctx.beginPath(); ctx.moveTo(24, baseY); ctx.lineTo(355, baseY); ctx.stroke();

      drawBar(45, 58, sP, muted, "Parent");
      drawBar(120, 58, gam, amber, "Penalty γ");
      // Stacked Left + Right bar
      var hL = (sL / maxScore) * barH, hR = (sR / maxScore) * barH;
      ctx.fillStyle = accent; ctx.fillRect(210, baseY - hL, 64, hL);
      ctx.fillStyle = teal; ctx.fillRect(210, baseY - hL - hR, 64, hR);
      ctx.fillStyle = ink; ctx.font = "11px monospace";
      ctx.fillText((sL + sR).toFixed(2), 214, baseY - hL - hR - 5);
      ctx.fillStyle = muted; ctx.font = "11px Inter, sans-serif";
      ctx.fillText("Left + Right", 208, baseY + 16);

      // Decision badge
      var accept = netGain > 0;
      ctx.fillStyle = accept ? "rgba(15,118,110,0.16)" : "rgba(190,18,60,0.16)";
      ctx.fillRect(295, 56, 68, 42);
      ctx.fillStyle = accept ? teal : rose; ctx.font = "700 11.5px monospace";
      ctx.fillText(accept ? "SPLIT" : "PRUNE", 310, 74);
      ctx.fillText((netGain >= 0 ? "+" : "") + netGain.toFixed(2), 306, 90);

      // Right chart: Newton Leaf Weights w* = -G/(H+λ)
      ctx.strokeStyle = border; ctx.beginPath(); ctx.moveTo(380, 15); ctx.lineTo(380, H - 15); ctx.stroke();
      ctx.fillStyle = ink; ctx.font = "600 12px Inter, sans-serif";
      ctx.fillText("Optimal Newton Leaf Weights w* = −G / (H + λ)", 405, 22);
      var midY = 116;
      ctx.strokeStyle = border; ctx.beginPath(); ctx.moveTo(405, midY); ctx.lineTo(735, midY); ctx.stroke();

      var maxW = Math.max(1.2, Math.abs(wL), Math.abs(wR), Math.abs(wP));
      function drawWeightBar(x, wVal, color, lbl) {
        var bh = (Math.abs(wVal) / maxW) * 66;
        var yTop = wVal >= 0 ? midY - bh : midY;
        ctx.fillStyle = color;
        ctx.fillRect(x, yTop, 56, bh);
        ctx.fillStyle = ink; ctx.font = "11px monospace";
        ctx.fillText(wVal.toFixed(2), x + 8, wVal >= 0 ? yTop - 6 : yTop + bh + 13);
        ctx.fillStyle = muted; ctx.font = "11px Inter, sans-serif";
        ctx.fillText(lbl, x + 8, H - 14);
      }
      drawWeightBar(430, wP, muted, "w_Parent");
      drawWeightBar(535, wL, accent, "w_Left*");
      drawWeightBar(640, wR, teal, "w_Right*");

      readout.innerHTML =
        "<span>Gross Gain = " + grossGain.toFixed(3) + "</span>" +
        "<span>Net Gain = " + netGain.toFixed(3) + (accept ? " (Split Accepted)" : " (Pruned by γ)") + "</span>" +
        "<span>w_L* = " + wL.toFixed(3) + "</span>" +
        "<span>w_R* = " + wR.toFixed(3) + "</span>";
    }

    [glIn, hlIn, grIn, hrIn, lamIn, gamIn].forEach(function (el) { el.addEventListener("input", draw); });
    root._redraw = draw;
    draw();
  }

  // 7. Optimizer Contour Race: SGD vs Momentum vs AdamW
  function initOptimizerRaceLab(root) {
    root.innerHTML =
      '<div class="lab-header">' +
        '<div class="lab-title">Interactive Lab · Optimizer Dynamics on an Ill-Conditioned Valley</div>' +
        '<div class="lab-checkbox-group">' +
          '<button type="button" class="btn-outline-xs" data-act="step">Step +5</button>' +
          '<button type="button" class="btn-outline-xs" data-act="play">Play</button>' +
          '<button type="button" class="btn-outline-xs" data-act="reset">Reset</button>' +
        '</div>' +
      '</div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Condition Ratio κ: <strong data-out="kappa">18</strong><input type="range" min="2" max="36" step="2" value="18" data-in="kappa"/></label>' +
        '<label class="lab-control">Step Size η: <strong data-out="lr">0.12</strong><input type="range" min="0.02" max="0.28" step="0.01" value="0.12" data-in="lr"/></label>' +
        '<label class="lab-control">Weight Decay λ: <strong data-out="wd">0.05</strong><input type="range" min="0.00" max="0.20" step="0.01" value="0.05" data-in="wd"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="245"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var kIn = root.querySelector('[data-in="kappa"]');
    var lrIn = root.querySelector('[data-in="lr"]');
    var wdIn = root.querySelector('[data-in="wd"]');
    var playBtn = root.querySelector('[data-act="play"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    var timer = null;
    var sim = null;

    function initSim() {
      sim = {
        step: 0,
        sgd: { x: -2.8, y: 1.25, path: [[-2.8, 1.25]] },
        mom: { x: -2.8, y: 1.25, vx: 0, vy: 0, path: [[-2.8, 1.25]] },
        adamw: { x: -2.8, y: 1.25, mx: 0, my: 0, vx: 0, vy: 0, path: [[-2.8, 1.25]] }
      };
    }

    function advance(count) {
      var kappa = parseFloat(kIn.value);
      var eta = parseFloat(lrIn.value);
      var wd = parseFloat(wdIn.value);
      for (var s = 0; s < count; s++) {
        if (sim.step >= 80) break;
        sim.step++;
        // SGD + L2 (note: scaled down slightly for stability if eta is huge, clamped safely)
        var gx1 = sim.sgd.x + wd * sim.sgd.x, gy1 = kappa * sim.sgd.y + wd * sim.sgd.y;
        sim.sgd.x = Math.max(-4.5, Math.min(4.5, sim.sgd.x - (eta * 0.35) * gx1));
        sim.sgd.y = Math.max(-2.5, Math.min(2.5, sim.sgd.y - (eta * 0.35) * gy1));
        sim.sgd.path.push([sim.sgd.x, sim.sgd.y]);

        // SGD + Momentum (beta=0.85)
        var gx2 = sim.mom.x + wd * sim.mom.x, gy2 = kappa * sim.mom.y + wd * sim.mom.y;
        sim.mom.vx = 0.85 * sim.mom.vx + gx2;
        sim.mom.vy = 0.85 * sim.mom.vy + gy2;
        sim.mom.x = Math.max(-4.5, Math.min(4.5, sim.mom.x - (eta * 0.25) * sim.mom.vx));
        sim.mom.y = Math.max(-2.5, Math.min(2.5, sim.mom.y - (eta * 0.25) * sim.mom.vy));
        sim.mom.path.push([sim.mom.x, sim.mom.y]);

        // AdamW (decoupled weight decay)
        var gx3 = sim.adamw.x, gy3 = kappa * sim.adamw.y;
        var b1 = 0.9, b2 = 0.99, eps = 1e-8;
        sim.adamw.mx = b1 * sim.adamw.mx + (1 - b1) * gx3;
        sim.adamw.my = b1 * sim.adamw.my + (1 - b1) * gy3;
        sim.adamw.vx = b2 * sim.adamw.vx + (1 - b2) * gx3 * gx3;
        sim.adamw.vy = b2 * sim.adamw.vy + (1 - b2) * gy3 * gy3;
        var mhx = sim.adamw.mx / (1 - Math.pow(b1, sim.step));
        var mhy = sim.adamw.my / (1 - Math.pow(b1, sim.step));
        var vhx = sim.adamw.vx / (1 - Math.pow(b2, sim.step));
        var vhy = sim.adamw.vy / (1 - Math.pow(b2, sim.step));
        sim.adamw.x = (1 - eta * wd) * sim.adamw.x - eta * (mhx / (Math.sqrt(vhx) + eps));
        sim.adamw.y = (1 - eta * wd) * sim.adamw.y - eta * (mhy / (Math.sqrt(vhy) + eps));
        sim.adamw.path.push([sim.adamw.x, sim.adamw.y]);
      }
      draw();
    }

    function draw() {
      var kappa = parseFloat(kIn.value);
      var eta = parseFloat(lrIn.value);
      var wd = parseFloat(wdIn.value);
      root.querySelector('[data-out="kappa"]').textContent = kappa;
      root.querySelector('[data-out="lr"]').textContent = eta.toFixed(2);
      root.querySelector('[data-out="wd"]').textContent = wd.toFixed(2);

      var W = 760, H = 245;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var rose = cssVar("--rose", "#be123c");
      var amber = cssVar("--amber", "#b45309");

      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
      function mx(x) { return W / 2 + x * 95; }
      function my(y) { return H / 2 - y * 68; }

      // Contours of 0.5*(x^2 + kappa*y^2) = c
      [0.3, 1.0, 2.5, 5.5, 11.0, 20.0].forEach(function (c) {
        ctx.strokeStyle = border; ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.ellipse(mx(0), my(0), Math.sqrt(2 * c) * 95, Math.sqrt((2 * c) / kappa) * 68, 0, 0, Math.PI * 2);
        ctx.stroke();
      });

      // Optimum star
      ctx.fillStyle = ink; ctx.beginPath(); ctx.arc(mx(0), my(0), 4, 0, Math.PI * 2); ctx.fill();

      function drawTrail(path, color) {
        ctx.strokeStyle = color; ctx.lineWidth = 2.1; ctx.beginPath();
        path.forEach(function (pt, idx) {
          var px = mx(pt[0]), py = my(pt[1]);
          if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        });
        ctx.stroke();
        var last = path[path.length - 1];
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(mx(last[0]), my(last[1]), 4.5, 0, Math.PI * 2); ctx.fill();
      }

      drawTrail(sim.sgd.path, rose);
      drawTrail(sim.mom.path, amber);
      drawTrail(sim.adamw.path, teal);

      ctx.font = "600 11.5px Inter, sans-serif";
      ctx.fillStyle = rose; ctx.fillText("● SGD", 20, 22);
      ctx.fillStyle = amber; ctx.fillText("● Momentum (β=0.85)", 85, 22);
      ctx.fillStyle = teal; ctx.fillText("● AdamW (decoupled)", 230, 22);
      ctx.fillStyle = accent; ctx.fillText("f(x,y) = ½(x² + " + kappa + "y²)", W - 180, 22);

      function lossVal(o) { return 0.5 * (o.x * o.x + kappa * o.y * o.y); }
      readout.innerHTML =
        "<span>Step t = " + sim.step + " / 80</span>" +
        "<span>SGD f = " + lossVal(sim.sgd).toFixed(3) + "</span>" +
        "<span>Momentum f = " + lossVal(sim.mom).toFixed(3) + "</span>" +
        "<span>AdamW f = " + lossVal(sim.adamw).toFixed(3) + "</span>";
    }

    initSim();
    advance(15);

    root.querySelector('[data-act="step"]').addEventListener("click", function () { advance(5); });
    root.querySelector('[data-act="reset"]').addEventListener("click", function () {
      if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
      initSim(); draw();
    });
    playBtn.addEventListener("click", function () {
      if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; return; }
      if (sim.step >= 80) initSim();
      playBtn.textContent = "Pause";
      timer = setInterval(function () {
        if (sim.step >= 80) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; return; }
        advance(1);
      }, 90);
    });
    [kIn, lrIn, wdIn].forEach(function (el) {
      el.addEventListener("input", function () { initSim(); advance(15); });
    });
    root._redraw = draw;
  }

  // 8. Curved DDPM ODE vs Straight Rectified Flow ODE Lab
  function initDiffusionFlowLab(root) {
    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · Curved DDPM Score ODE vs. Straight Rectified Flow</div></div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Euler Steps N: <strong data-out="steps">6</strong><input type="range" min="2" max="32" step="1" value="6" data-in="steps"/></label>' +
        '<label class="lab-control">CFG Scale w: <strong data-out="cfg">1.5</strong><input type="range" min="1.0" max="4.0" step="0.25" value="1.5" data-in="cfg"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="245"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var stepsIn = root.querySelector('[data-in="steps"]');
    var cfgIn = root.querySelector('[data-in="cfg"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    // Fixed 10 initial noise particles around origin
    var initSeeds = [
      [-0.9, 0.8], [-0.4, -0.7], [0.8, 0.9], [0.5, -0.6], [-0.1, 0.4],
      [0.2, -0.2], [-1.1, -0.2], [1.0, 0.1], [-0.5, 1.1], [0.6, -1.0]
    ];
    var muPlus = [1.8, 1.1];
    var muMinus = [-1.8, -1.1];

    function posteriorWeights(x, y, a, b, cfg) {
      // Marginal mixture at scale a*mu, variance b^2
      var v = Math.max(0.04, b * b);
      var dP = ((x - a * muPlus[0]) * (x - a * muPlus[0]) + (y - a * muPlus[1]) * (y - a * muPlus[1])) / (2 * v);
      var dM = ((x - a * muMinus[0]) * (x - a * muMinus[0]) + (y - a * muMinus[1]) * (y - a * muMinus[1])) / (2 * v);
      var m = Math.min(dP, dM);
      var wP = Math.exp(-(dP - m));
      var wM = Math.exp(-(dM - m));
      var pP = wP / (wP + wM);
      // Apply CFG bias toward target mode (+1)
      var condBias = Math.min(1, pP + (cfg - 1) * 0.25 * (1 - pP));
      return [condBias, 1 - condBias];
    }

    function simulateDDPM(N, cfg) {
      // VP-like cosine schedule t: 0 -> 1 (from noise to data)
      var dt = 1 / N;
      var paths = [];
      var errSum = 0;
      initSeeds.forEach(function (s0) {
        var x = s0[0], y = s0[1];
        var tr = [[x, y]];
        for (var k = 0; k < N; k++) {
          var t = Math.min(0.97, k * dt + 0.01);
          var a = Math.sin(t * Math.PI * 0.5);
          var b = Math.cos(t * Math.PI * 0.5);
          var da = (Math.PI * 0.5) * Math.cos(t * Math.PI * 0.5);
          var db = -(Math.PI * 0.5) * Math.sin(t * Math.PI * 0.5);
          var wts = posteriorWeights(x, y, a, Math.max(0.18, b), cfg);
          var ex1x = wts[0] * muPlus[0] + wts[1] * muMinus[0];
          var ex1y = wts[0] * muPlus[1] + wts[1] * muMinus[1];
          // Posterior noise estimate eps = (x - a*E[x1|x])/b -> curved ODE velocity
          var epsX = (x - a * ex1x) / Math.max(0.18, b);
          var epsY = (y - a * ex1y) / Math.max(0.18, b);
          var vx = da * ex1x + db * epsX;
          var vy = da * ex1y + db * epsY;
          x += dt * vx;
          y += dt * vy;
          tr.push([x, y]);
        }
        var d1 = Math.hypot(x - muPlus[0], y - muPlus[1]);
        var d2 = Math.hypot(x - muMinus[0], y - muMinus[1]);
        errSum += Math.min(d1, d2);
        paths.push(tr);
      });
      return { paths: paths, meanErr: errSum / initSeeds.length };
    }

    function simulateFlow(N, cfg) {
      // Straight Rectified Flow linear interpolant: x_t = (1-t)x_0 + t x_1
      var dt = 1 / N;
      var paths = [];
      var errSum = 0;
      initSeeds.forEach(function (s0) {
        var x = s0[0], y = s0[1];
        var tr = [[x, y]];
        for (var k = 0; k < N; k++) {
          var t = k * dt;
          var a = t, b = Math.max(0.12, 1 - t);
          var wts = posteriorWeights(x, y, a, b, cfg);
          var ex1x = wts[0] * muPlus[0] + wts[1] * muMinus[0];
          var ex1y = wts[0] * muPlus[1] + wts[1] * muMinus[1];
          // Straight-line conditional velocity: (E[x1|x_t] - x_t) / (1 - t)
          var vx = (ex1x - x) / Math.max(0.12, 1 - t);
          var vy = (ex1y - y) / Math.max(0.12, 1 - t);
          x += dt * vx;
          y += dt * vy;
          tr.push([x, y]);
        }
        var d1 = Math.hypot(x - muPlus[0], y - muPlus[1]);
        var d2 = Math.hypot(x - muMinus[0], y - muMinus[1]);
        errSum += Math.min(d1, d2);
        paths.push(tr);
      });
      return { paths: paths, meanErr: errSum / initSeeds.length };
    }

    function draw() {
      var N = parseInt(stepsIn.value, 10);
      var cfg = parseFloat(cfgIn.value);
      root.querySelector('[data-out="steps"]').textContent = N;
      root.querySelector('[data-out="cfg"]').textContent = cfg.toFixed(2);

      var ddpm = simulateDDPM(N, cfg);
      var flow = simulateFlow(N, cfg);

      var W = 760, H = 245;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var rose = cssVar("--rose", "#be123c");

      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

      function renderPanel(cx, cy, title, res, lineColor) {
        var sx = 54, sy = 54;
        function mx(x) { return cx + x * sx; }
        function my(y) { return cy - y * sy; }

        // Target modes
        [muPlus, muMinus].forEach(function (mu, idx) {
          ctx.fillStyle = idx === 0 ? "rgba(15,118,110,0.18)" : "rgba(29,78,216,0.12)";
          ctx.strokeStyle = idx === 0 ? teal : accent;
          ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(mx(mu[0]), my(mu[1]), 16, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        });

        res.paths.forEach(function (tr) {
          ctx.strokeStyle = lineColor; ctx.lineWidth = 1.6; ctx.beginPath();
          tr.forEach(function (p, i) {
            if (i === 0) ctx.moveTo(mx(p[0]), my(p[1]));
            else ctx.lineTo(mx(p[0]), my(p[1]));
          });
          ctx.stroke();
          var last = tr[tr.length - 1];
          ctx.fillStyle = lineColor; ctx.beginPath(); ctx.arc(mx(last[0]), my(last[1]), 3.5, 0, Math.PI * 2); ctx.fill();
        });

        ctx.fillStyle = ink; ctx.font = "600 12px Inter, sans-serif";
        ctx.fillText(title, cx - 145, 22);
      }

      renderPanel(190, 132, "Curved DDPM / VP-SDE ODE (Euler N=" + N + ")", ddpm, rose);
      ctx.strokeStyle = border; ctx.beginPath(); ctx.moveTo(380, 14); ctx.lineTo(380, H - 14); ctx.stroke();
      renderPanel(570, 132, "Straight Rectified Flow ODE (Euler N=" + N + ")", flow, teal);

      readout.innerHTML =
        "<span>Euler NFE = " + N + "</span>" +
        "<span>CFG w = " + cfg.toFixed(2) + "</span>" +
        "<span>DDPM Mode Error = " + ddpm.meanErr.toFixed(3) + "</span>" +
        "<span>Rectified Flow Mode Error = " + flow.meanErr.toFixed(3) + "</span>";
    }

    [stepsIn, cfgIn].forEach(function (el) { el.addEventListener("input", draw); });
    root._redraw = draw;
    draw();
  }

  // 9. Classification Metrics: ROC vs Precision-Recall Lab
  function initRocPrLab(root) {
    root.innerHTML =
      '<div class="lab-header"><div class="lab-title">Interactive Lab · ROC Curve vs. Precision–Recall Under Class Imbalance</div></div>' +
      '<div class="lab-controls">' +
        '<label class="lab-control">Threshold τ: <strong data-out="thr">0.80</strong><input type="range" min="-2.0" max="3.5" step="0.05" value="0.80" data-in="thr"/></label>' +
        '<label class="lab-control">Separation d′: <strong data-out="sep">1.80</strong><input type="range" min="0.5" max="3.5" step="0.1" value="1.80" data-in="sep"/></label>' +
        '<label class="lab-control">Positive Rate π: <strong data-out="prev">5%</strong><input type="range" min="1" max="50" step="1" value="5" data-in="prev"/></label>' +
      '</div>' +
      '<div class="lab-canvas-wrap"><canvas height="245"></canvas></div>' +
      '<div class="lab-readout" data-readout></div>';

    var thrIn = root.querySelector('[data-in="thr"]');
    var sepIn = root.querySelector('[data-in="sep"]');
    var prevIn = root.querySelector('[data-in="prev"]');
    var canvas = root.querySelector("canvas");
    var readout = root.querySelector("[data-readout]");

    function draw() {
      var thr = parseFloat(thrIn.value);
      var sep = parseFloat(sepIn.value);
      var prev = parseFloat(prevIn.value) / 100;

      root.querySelector('[data-out="thr"]').textContent = thr.toFixed(2);
      root.querySelector('[data-out="sep"]').textContent = sep.toFixed(2);
      root.querySelector('[data-out="prev"]').textContent = Math.round(prev * 100) + "%";

      // Score model: Neg ~ N(0, 1), Pos ~ N(sep, 1)
      function metricsAt(t) {
        var tpr = 1 - normCdf(t - sep);
        var fpr = 1 - normCdf(t);
        var tp = prev * tpr;
        var fp = (1 - prev) * fpr;
        var fn = prev * (1 - tpr);
        var tn = (1 - prev) * (1 - fpr);
        var prec = (tp + fp) > 1e-9 ? tp / (tp + fp) : 1;
        var acc = tp + tn;
        var f1 = (prec + tpr) > 1e-9 ? (2 * prec * tpr) / (prec + tpr) : 0;
        return { tpr: tpr, fpr: fpr, prec: prec, acc: acc, f1: f1, tp: tp, fp: fp, fn: fn, tn: tn };
      }

      var rocPts = [];
      var prPts = [];
      for (var i = 0; i <= 140; i++) {
        var t = 4.5 - (i / 140) * 8.5; // high threshold (0,0) -> low threshold (1,1)
        var m = metricsAt(t);
        rocPts.push([m.fpr, m.tpr]);
        prPts.push([m.tpr, m.prec]);
      }

      // Compute ROC-AUC and PR-AUC by trapezoidal integration
      var rocAuc = 0;
      for (var r = 1; r < rocPts.length; r++) {
        rocAuc += 0.5 * (rocPts[r][1] + rocPts[r - 1][1]) * Math.abs(rocPts[r][0] - rocPts[r - 1][0]);
      }
      var prAuc = 0;
      for (var p = 1; p < prPts.length; p++) {
        prAuc += 0.5 * (prPts[p][1] + prPts[p - 1][1]) * Math.abs(prPts[p][0] - prPts[p - 1][0]);
      }

      var cur = metricsAt(thr);
      var W = 760, H = 245;
      var ctx = setupHiDPICanvas(canvas, W, H);
      var bg = cssVar("--surface", "#fff");
      var border = cssVar("--border", "#ddd");
      var ink = cssVar("--ink", "#111");
      var muted = cssVar("--ink-muted", "#666");
      var accent = cssVar("--accent", "#1d4ed8");
      var teal = cssVar("--teal", "#0f766e");
      var amber = cssVar("--amber", "#b45309");

      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);

      function drawPlot(x0, y0, pw, ph, title, xLbl, yLbl, pts, baseStart, baseEnd, curPt, color, fillCol) {
        ctx.strokeStyle = border; ctx.lineWidth = 1;
        ctx.strokeRect(x0, y0, pw, ph);
        function px(u) { return x0 + u * pw; }
        function py(v) { return y0 + ph - v * ph; }

        // Baseline
        ctx.strokeStyle = muted; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(px(baseStart[0]), py(baseStart[1])); ctx.lineTo(px(baseEnd[0]), py(baseEnd[1])); ctx.stroke();
        ctx.setLineDash([]);

        // Area fill + curve
        ctx.fillStyle = fillCol;
        ctx.beginPath(); ctx.moveTo(px(0), py(0));
        pts.forEach(function (pt) { ctx.lineTo(px(pt[0]), py(pt[1])); });
        ctx.lineTo(px(1), py(0)); ctx.closePath(); ctx.fill();

        ctx.strokeStyle = color; ctx.lineWidth = 2.3;
        ctx.beginPath();
        pts.forEach(function (pt, idx) {
          if (idx === 0) ctx.moveTo(px(pt[0]), py(pt[1])); else ctx.lineTo(px(pt[0]), py(pt[1]));
        });
        ctx.stroke();

        // Active threshold marker
        ctx.fillStyle = amber;
        ctx.beginPath(); ctx.arc(px(curPt[0]), py(curPt[1]), 5, 0, Math.PI * 2); ctx.fill();

        ctx.fillStyle = ink; ctx.font = "600 12px Inter, sans-serif";
        ctx.fillText(title, x0, y0 - 8);
        ctx.fillStyle = muted; ctx.font = "10.5px Inter, sans-serif";
        ctx.fillText(xLbl, x0 + pw / 2 - 36, y0 + ph + 16);
        ctx.fillText(yLbl, x0 + 6, y0 + 14);
      }

      drawPlot(46, 30, 300, 185, "ROC Curve (AUC = " + rocAuc.toFixed(3) + ")", "False Positive Rate", "TPR", rocPts, [0, 0], [1, 1], [cur.fpr, cur.tpr], accent, "rgba(29,78,216,0.12)");
      drawPlot(424, 30, 300, 185, "Precision–Recall (PR-AUC = " + prAuc.toFixed(3) + ")", "Recall (TPR)", "Precision", prPts, [0, prev], [1, prev], [cur.tpr, cur.prec], teal, "rgba(15,118,110,0.12)");

      var N = 10000;
      readout.innerHTML =
        "<span>Acc = " + (cur.acc * 100).toFixed(1) + "%</span>" +
        "<span>Prec = " + (cur.prec * 100).toFixed(1) + "%</span>" +
        "<span>Recall = " + (cur.tpr * 100).toFixed(1) + "%</span>" +
        "<span>FPR = " + (cur.fpr * 100).toFixed(1) + "%</span>" +
        "<span>F1 = " + cur.f1.toFixed(3) + "</span>" +
        "<span>Per 10k: TP=" + Math.round(cur.tp * N) + " FP=" + Math.round(cur.fp * N) + " FN=" + Math.round(cur.fn * N) + " TN=" + Math.round(cur.tn * N) + "</span>";
    }

    [thrIn, sepIn, prevIn].forEach(function (el) { el.addEventListener("input", draw); });
    root._redraw = draw;
    draw();
  }

  var REGISTRY = {
    "bias-variance": initBiasVarianceLab,
    "l1-l2": initL1L2Lab,
    "hypothesis-power": initHypothesisLab,
    "roc-pr": initRocPrLab,
    "activations": initActivationsLab,
    "attention-kv": initAttentionKVLab,
    "xgboost-gain": initXgboostGainLab,
    "optimizer-race": initOptimizerRaceLab,
    "diffusion-flow": initDiffusionFlowLab
  };

  window.MLVisuals = {
    mountAll: function () {
      var nodes = document.querySelectorAll("[data-lab]");
      nodes.forEach(function (el) {
        var key = el.getAttribute("data-lab");
        if (REGISTRY[key]) REGISTRY[key](el);
      });
    },
    redrawAll: function () {
      document.querySelectorAll("[data-lab]").forEach(function (el) {
        if (typeof el._redraw === "function") el._redraw();
      });
    }
  };
})();
