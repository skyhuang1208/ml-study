window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "statistics-ab-testing",
  number: "02",
  title: "Statistical Testing, A/B Experiments & Classification Metrics",
  subtitle: "Hypothesis testing fundamentals (z, α, p-value, CI), production A/B preconditions, and classification evaluation (Confusion Matrix, ROC-AUC, PR-AUC).",
  readingTime: "24 min",
  sections: [
    {
      id: "hypothesis-testing-pvalue",
      title: "2.1 Hypothesis Testing: Framework, z & α, p-Values & Confidence Intervals",
      summary: "Structured lecture on hypothesis testing, exact definitions of z and alpha, followed by clarifying Q&As on p-value vs alpha, CI duality, the 5% in 2σ/95% CI, and base-rate false positives.",
      html: String.raw`
<h4>1. What Hypothesis Testing Is (The Core Framework)</h4>
<p>
  In ML engineering, we constantly compare a new model or product change against an existing baseline on finite, noisy data. <strong>Hypothesis testing</strong> gives a formal decision procedure to separate real improvements from random sampling luck:
</p>
<ol>
  <li><strong>State two competing hypotheses:</strong> The <strong>Null Hypothesis ($H_0$)</strong> assumes zero true difference (e.g., $\mu_{\text{new}} - \mu_{\text{base}} = 0$). The <strong>Alternative Hypothesis ($H_1$)</strong> posits a real effect ($\neq 0$).</li>
  <li><strong>Define the standardized test statistic $z$:</strong> We convert the raw observed difference into units of standard error ($\text{SE}$) so every metric lives on the standard normal bell curve $\mathcal{N}(0, 1)$ when $H_0$ is true:
    $$
    z = \frac{\text{Observed Difference} - 0}{\text{SE}}.
    $$
    So <strong>$z$ simply measures how many standard errors our observed result sits away from "no effect."</strong></li>
  <li><strong>Pick a significance threshold $\alpha$ <em>before</em> looking at data:</strong> <strong>$\alpha$ (Significance Level)</strong> is our pre-committed tolerance for a <strong>Type I Error (False Positive)</strong>—falsely rejecting $H_0$ when nothing actually changed. Standard choice: $\alpha = 0.05$.</li>
  <li><strong>Evaluate Power ($1 - \beta$):</strong> A <strong>Type II Error ($\beta$)</strong> is a false negative (failing to detect a real improvement). <strong>Statistical Power ($1-\beta$, typically $80\%$)</strong> is the probability of catching a true effect when one exists.</li>
</ol>

<div class="prose-with-aside">
  <div class="prose-main">
    <h4>2. Clarifying the Core Questions</h4>
    <p>
      <strong>Q1: Is $p$-value the same as $\alpha$?</strong><br/>
      No. <strong>$\alpha$ is the pre-chosen rule</strong> (your line in the sand before running the test, e.g., $0.05$). The <strong>$p$-value is the post-data evidence</strong>: assuming $H_0$ is strictly true, it is the probability of observing a test statistic at least as extreme as the one we got ($p = \mathbb{P}(|Z| \ge |z_{\text{obs}}| \mid H_0)$). Decision rule: reject $H_0$ whenever $p \le \alpha$.
    </p>
    <p>
      <strong>Q2: What does the 5% in "$2\sigma$ / 95% confidence" represent?</strong><br/>
      Under $\mathcal{N}(0,1)$, $95.0\%$ of probability sits inside <strong>$\pm 1.96\sigma$</strong> (leaving $5\%$ total outside: $2.5\%$ in the upper tail and $2.5\%$ in the lower tail), while $\pm 2.00\sigma$ is $95.45\%$—engineers use "$2\sigma$" as rounded shorthand for $1.96\sigma$. That <strong>$5\%$ is NOT</strong> "a 5% chance $H_0$ is true." It is the <strong>long-run procedure error rate</strong> across repeated experiments: $5\%$ false-alarm rejections when $H_0$ is true, and $5\%$ of repeated 95% confidence intervals missing the fixed true parameter.
    </p>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Two-Tailed 5% Rejection Regions</div>
    <svg viewBox="0 0 320 175" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Standard normal distribution showing ±1.96 sigma and 2.5% tails">
      <style>
        .zt-ax { stroke: var(--border-strong); stroke-width: 1.2; fill: none; }
        .zt-curve { stroke: var(--accent); stroke-width: 2.2; fill: none; }
        .zt-txt { font-family: var(--font-mono); font-size: 9.5px; fill: var(--ink-muted); }
      </style>
      <!-- Shaded left & right 2.5% tails -->
      <path d="M 22 135 L 55 135 L 72 125 L 72 135 Z" fill="rgba(190,18,60,0.28)"/>
      <path d="M 248 135 L 248 125 L 265 135 L 298 135 Z" fill="rgba(190,18,60,0.28)"/>
      <line x1="20" y1="135" x2="300" y2="135" class="zt-ax"/>
      <path d="M 24 134 C 72 133 105 30 160 28 C 215 30 248 133 296 134" class="zt-curve"/>
      <line x1="72" y1="75" x2="72" y2="138" stroke="var(--rose)" stroke-dasharray="3 2"/>
      <line x1="248" y1="75" x2="248" y2="138" stroke="var(--rose)" stroke-dasharray="3 2"/>
      <text x="160" y="92" text-anchor="middle" class="zt-txt" fill="var(--accent)">95% inside ±1.96σ</text>
      <text x="48" y="114" text-anchor="middle" class="zt-txt" fill="var(--rose)">2.5%</text>
      <text x="272" y="114" text-anchor="middle" class="zt-txt" fill="var(--rose)">2.5%</text>
      <text x="72" y="152" text-anchor="middle" class="zt-txt">-1.96</text>
      <text x="160" y="152" text-anchor="middle" class="zt-txt">0</text>
      <text x="248" y="152" text-anchor="middle" class="zt-txt">+1.96</text>
    </svg>
    <div class="diagram-caption">$\alpha=0.05$ splits $5\%$ across both tails ($2.5\%$ each) at $z_{\text{crit}} = \pm 1.96\sigma$ ($\approx 2\sigma$).</div>
  </aside>
</div>

<p>
  <strong>Q3: How is a $p$-value different from a Confidence Interval (are conditions reversed)?</strong><br/>
  Yes—they view the problem from opposite directions and are algebraic duals of each other:
</p>
<ul>
  <li><strong>$p$-value:</strong> Computes $\mathbb{P}(\text{Data this extreme} \mid \theta = \theta_0)$—conditioning on a <em>fixed</em> null parameter $\theta_0$ while treating data as random.</li>
  <li><strong>95% Confidence Interval ($[L(X), U(X)]$):</strong> Treats the interval endpoints as random functions of data satisfying $\mathbb{P}(L(X) \le \theta \le U(X)) = 0.95$. Once observed (say $[3.2, 5.4]$), the true $\theta$ is fixed (either inside or not); $95\%$ means 95 out of 100 repeated experiments build intervals that bracket $\theta$. <strong>Duality:</strong> A 95% CI contains all parameter values $\theta_0$ that a two-sided $\alpha=0.05$ test would <em>not</em> reject.</li>
</ul>

<p>
  <strong>Q4: Why does $p = 0.05$ NOT mean a 5% false-positive probability?</strong><br/>
  Because of Bayes' Theorem and the <strong>base rate</strong> of real effects! Suppose you test ideas where $90\%$ actually have no effect ($\mathbb{P}(H_0)=0.90$) and $10\%$ truly work ($\mathbb{P}(H_1)=0.10$), using $\alpha=0.05$ and $80\%$ power ($1-\beta=0.80$):
  $$
  \mathbb{P}(H_0 \mid p \le 0.05) = \frac{0.05 \times 0.90}{(0.05 \times 0.90) + (0.80 \times 0.10)} = \frac{0.045}{0.125} = \mathbf{36\%}.
  $$
  Even at $p \le 0.05$, <strong>36% of "significant" winners are false positives</strong>! (In product A/B teams where ~20% of ideas work, the false-positive share at $p \le 0.05$ is still $20\%$.)
</p>

<div class="interactive-lab" data-lab="hypothesis-power"></div>

<p>
  <em>For measure-theoretic definitions and general False Positive Risk formulas, see <a href="advanced.html#hypothesis-testing-pvalue">Advanced Math &amp; Theory → 2.1</a>.</em>
</p>
`
    },
    {
      id: "ab-testing-preconditions",
      title: "2.2 A/B Testing: Connection to Hypothesis Tests & Production Preconditions",
      summary: "How A/B tests operationalize two-sample hypothesis testing, the 16*sigma^2/delta^2 sample-size rule, and the production checklist (SRM, SUTVA, peeking, ratio metrics, CUPED).",
      html: String.raw`
<p>
  An online A/B test is a randomized controlled trial applying Section 2.1 directly. Randomizing traffic between Control ($W=0$) and Treatment ($W=1$) balances hidden confounders on average, so $\bar{Y}_1 - \bar{Y}_0$ estimates the causal Average Treatment Effect (ATE), tested via a two-sample $z$-test:
  $$
  Z = \frac{\bar{Y}_1 - \bar{Y}_0}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_0^2}{n_0}}}.
  $$
  To detect Minimum Detectable Effect (MDE) $\Delta$ at $\alpha=0.05$ and $80\%$ power, per-arm sample size follows $n \approx \frac{16\,\sigma^2}{\Delta^2}$—halving $\Delta$ requires $4\times$ more traffic.
</p>

<div class="prose-with-aside">
  <div class="prose-main">
    <h4>Preconditions for a Valid Production A/B Test</h4>
    <ol>
      <li><strong>No Sample Ratio Mismatch (SRM):</strong> If a 50/50 split lands at 505k vs. 495k ($p_{\chi^2} &lt; 10^{-3}$), logging drops or latency biases broke randomization—stop and fix telemetry first.</li>
      <li><strong>No Interference (SUTVA):</strong> Control users must not be impacted by treatment users. In marketplaces or social feeds (shared inventory/cannibalization), use cluster or time-switchback randomization.</li>
      <li><strong>Match Randomization &amp; Analysis Units:</strong> User-randomized tests evaluating per-pageview CTR must compute user-level ratios (Delta Method or user bootstrap), not naive click-level binomial SEs.</li>
      <li><strong>No Uncorrected Peeking:</strong> Stopping early the moment daily $p &lt; 0.05$ inflates real false positives to $25\text{–}40\%$. Commit to $n$ upfront or use sequential testing (mSPRT / Group Sequential).</li>
      <li><strong>Multiple Testing &amp; Seasonality:</strong> Apply Holm–Bonferroni or Benjamini–Hochberg (FDR) across multiple metrics/variants, run $\ge 1\text{–}2$ full weeks, and use <strong>CUPED</strong> ($Y - \theta(X_{\text{pre}} - \bar{X}_{\text{pre}})$) to cut variance by $(1-\rho^2)$.</li>
    </ol>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Pre-Launch Ship Gate</div>
    <ul>
      <li><strong>Power:</strong> Compute $n \approx 16\sigma^2/\Delta^2$ before launch.</li>
      <li><strong>SRM Check:</strong> $\chi^2$ split check on trigger count.</li>
      <li><strong>Variance:</strong> Enable CUPED with 14-day pre-period covariate.</li>
      <li><strong>Guardrails:</strong> Latency, crash rate, and OEC primary metric agreed upfront.</li>
    </ul>
  </aside>
</div>
<p>
  <em>For Neyman–Rubin potential outcomes, Delta Method ratio variance, and CUPED optimality proof, see <a href="advanced.html#ab-testing-preconditions">Advanced Math &amp; Theory → 2.2</a>.</em>
</p>
`
    },
    {
      id: "classification-metrics-roc-pr",
      title: "2.3 Classification Metrics: Precision, Recall, ROC-AUC & PR Curves",
      summary: "Confusion matrix (TP, FP, TN, FN) linked to Type I/II errors, accuracy paradox, precision vs. recall, exact ROC curve & probabilistic AUC meaning, and why PR curves win on rare positives.",
      html: String.raw`
<p>
  Binary classifiers output a continuous risk score or probability $s(x) \in [0, 1]$ rather than a hard label. Choosing a decision threshold $\tau$ (predict positive if $s(x) \ge \tau$) partitions predictions into four outcomes that map straight back to Hypothesis Testing (Section 2.1):
</p>

<div class="prose-with-aside">
  <div class="prose-main">
    <ul>
      <li><strong>True Positive ($TP$) &amp; True Negative ($TN$):</strong> Correctly identified positives and negatives.</li>
      <li><strong>False Positive ($FP$, Type I Error):</strong> Negative example wrongly flagged positive (false alarm).</li>
      <li><strong>False Negative ($FN$, Type II Error):</strong> Positive example missed by the model.</li>
    </ul>
    <p>From those four counts, every standard ML classification metric follows:</p>
    $$
    \text{Accuracy} = \frac{TP + TN}{TP + FP + TN + FN}, \qquad
    \text{Precision} = \frac{TP}{TP + FP},
    $$
    $$
    \text{Recall (TPR / Sensitivity)} = \frac{TP}{TP + FN}, \qquad
    \text{FPR} = \frac{FP}{FP + TN}, \qquad
    F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.
    $$
    <p>
      <strong>Why Accuracy Fails Under Imbalance:</strong> If fraud or disease prevalence is $0.5\%$, a useless constant predictor outputting "always negative" gets <strong>$99.5\%$ accuracy</strong> while catching zero positives ($\text{Recall} = 0$). Always evaluate Precision, Recall, and threshold-free ranking curves when classes are skewed.
    </p>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Confusion Matrix</div>
    <svg viewBox="0 0 300 185" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Binary confusion matrix">
      <style>
        .cm-hd { font-family: var(--font-sans); font-size: 10.5px; font-weight: 700; fill: var(--ink-muted); }
        .cm-lbl { font-family: var(--font-mono); font-size: 12px; font-weight: 700; fill: var(--ink); }
        .cm-sub { font-family: var(--font-sans); font-size: 9.5px; fill: var(--ink-muted); }
      </style>
      <text x="125" y="16" text-anchor="middle" class="cm-hd">Actual Positive</text>
      <text x="235" y="16" text-anchor="middle" class="cm-hd">Actual Negative</text>
      <text x="38" y="68" text-anchor="middle" class="cm-hd" transform="rotate(-90 38 68)">Pred +</text>
      <text x="38" y="138" text-anchor="middle" class="cm-hd" transform="rotate(-90 38 138)">Pred −</text>

      <rect x="74" y="28" width="102" height="68" rx="7" fill="var(--teal-soft)" stroke="var(--teal)" stroke-width="1.4"/>
      <text x="125" y="58" text-anchor="middle" class="cm-lbl">TP</text>
      <text x="125" y="74" text-anchor="middle" class="cm-sub">Hit / Recall</text>

      <rect x="184" y="28" width="102" height="68" rx="7" fill="var(--rose-soft)" stroke="var(--rose)" stroke-width="1.4"/>
      <text x="235" y="58" text-anchor="middle" class="cm-lbl">FP</text>
      <text x="235" y="74" text-anchor="middle" class="cm-sub">Type I (False Alarm)</text>

      <rect x="74" y="104" width="102" height="68" rx="7" fill="var(--amber-soft)" stroke="var(--amber)" stroke-width="1.4"/>
      <text x="125" y="134" text-anchor="middle" class="cm-lbl">FN</text>
      <text x="125" y="150" text-anchor="middle" class="cm-sub">Type II (Miss)</text>

      <rect x="184" y="104" width="102" height="68" rx="7" fill="var(--surface)" stroke="var(--border-strong)" stroke-width="1.3"/>
      <text x="235" y="134" text-anchor="middle" class="cm-lbl">TN</text>
      <text x="235" y="150" text-anchor="middle" class="cm-sub">Correct Reject</text>
    </svg>
    <div class="diagram-caption">Precision looks along the top row ($TP/(TP+FP)$); Recall looks down the left column ($TP/(TP+FN)$); FPR looks down the right column ($FP/(FP+TN)$).</div>
  </aside>
</div>

<h4>Exact ROC Curve &amp; ROC-AUC</h4>
<p>
  Sweeping threshold $\tau$ from $+\infty$ down to $-\infty$ (or $1 \to 0$) traces a curve from $(0, 0)$ to $(1, 1)$ plotting <strong>$\text{TPR}(\tau)$ (y-axis)</strong> against <strong>$\text{FPR}(\tau)$ (x-axis)</strong>. A random ranker follows the diagonal $\text{TPR} = \text{FPR}$ ($\text{AUC} = 0.5$); an ideal separator hugs the top-left corner $(0, 1)$ ($\text{AUC} = 1.0$).
</p>
<p>
  <strong>Exact Meaning of ROC-AUC:</strong> ROC-AUC equals the probability that your model assigns a strictly higher score to a randomly chosen positive example $x^+$ than to a randomly chosen negative example $x^-$:
  $$
  \text{ROC-AUC} = \mathbb{P}\!\left(s(x^+) &gt; s(x^-)\right).
  $$
  Because both TPR and FPR condition separately on actual positives and actual negatives, the ROC curve is <strong>invariant to class prevalence</strong>—and insensitive to score calibration (any strictly monotone transform of scores leaves ROC-AUC unchanged).
</p>

<h4>Precision–Recall (PR) Curve &amp; When to Prefer It Over ROC</h4>
<p>
  The <strong>Precision–Recall (PR) Curve</strong> sweeps the exact same threshold $\tau$, but plots <strong>Precision (y-axis)</strong> against <strong>Recall / TPR (x-axis)</strong>. Its baseline for a random classifier is a flat horizontal line equal to the positive prevalence $\pi = \frac{P}{P+N}$ (so on a $1\%$ dataset, random PR-AUC is $0.01$, not $0.50$).
</p>
<div class="callout insight">
  <div class="callout-title">ML Rule of Thumb · Why PR Curves Expose Imbalance Blind Spots in ROC</div>
  <p>
    Suppose positives are rare ($\pi = 0.5\%$: 50 positives, 9,950 negatives). If a model produces $100$ false positives, $\text{FPR} = \frac{100}{9950} \approx \mathbf{1\%}$—so the ROC curve still looks phenomenal near the left wall! Yet $\text{Precision} = \frac{45}{45+100} \approx \mathbf{31\%}$ (nearly 7 out of 10 alerts are garbage). Whenever negatives vastly outnumber positives and false-alarm cost matters (fraud, pathogen surveillance, rare click/ad ranking), always track <strong>PR-AUC (Average Precision)</strong> alongside ROC-AUC. Try dropping Prevalence $\pi$ from $50\%$ down to $1\%$ in the lab below—watch the ROC curve stay completely frozen while the PR curve collapses!
  </p>
</div>

<div class="interactive-lab" data-lab="roc-pr"></div>

<p>
  <em>For the Mann–Whitney U integral proof of ROC-AUC, Average Precision discretization, and Neyman–Pearson likelihood-ratio optimality, see <a href="advanced.html#classification-metrics-roc-pr">Advanced Math &amp; Theory → 2.3</a>.</em>
</p>
`
    }
  ]
});
