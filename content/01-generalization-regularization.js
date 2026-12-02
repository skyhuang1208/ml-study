window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "generalization-regularization",
  number: "01",
  title: "Generalization, Bias–Variance & Regularization",
  subtitle: "Core ML intuition for underfitting vs. overfitting, training & double-descent curves, measuring generalization, and L1/L2 in linear, neural, and tree models.",
  readingTime: "18 min",
  sections: [
    {
      id: "bias-variance-generalization",
      title: "1.1 Bias–Variance, Overfitting & Double Descent",
      summary: "Conceptual ML guide to high bias vs. high variance, train/validation & training curves, double descent special note + graph, concrete overfitting measurement, and prevention.",
      html: String.raw`
<p>
  Every supervised ML model tries to recover an unknown ground-truth relationship from finite, noisy training data:
  $$
  y = f^*(x) + \varepsilon
  $$
  Here, <strong>$f^*(x)$ is the true underlying signal</strong> (the ideal real-world function mapping inputs $x$ to outputs $y$ that we never observe directly), $\varepsilon$ is irreducible real-world noise (measurement error, ambiguous labels, unmeasured context with mean $0$ and variance $\sigma^2$), and <strong>$\hat{f}(x)$ is our trained model</strong> learned from a training set $\mathcal{D}$.
</p>
<p>
  Across repeated random training samples, expected squared test error at $x$ splits into three components:
  $$
  \mathbb{E}\!\left[(y - \hat{f}(x))^2\right]
  = \underbrace{\left(f^*(x) - \mathbb{E}[\hat{f}(x)]\right)^2}_{\text{Bias}^2}
  + \underbrace{\mathbb{E}\!\left[\left(\hat{f}(x) - \mathbb{E}[\hat{f}(x)]\right)^2\right]}_{\text{Variance}}
  + \underbrace{\sigma^2}_{\text{Irreducible Noise}}.
  $$
  <em>(For the algebraic proof, Bregman divergence generalization, and Rademacher bounds, see <a href="advanced.html#bias-variance-generalization">Advanced Math &amp; Theory → 1.1</a>.)</em>
</p>

<h4>High Bias vs. High Variance (Underfitting vs. Overfitting)</h4>
<div class="prose-with-aside">
  <div class="prose-main">
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Regime</th><th>What It Means Conceptually</th><th>Train vs. Validation Signal</th><th>Examples</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>High Bias (Underfitting)</strong></td>
            <td>Model assumptions are too rigid or capacity is too small to express $f^*(x)$. Even with more data, it misses the real structure.</td>
            <td><strong>Both</strong> train and validation error stay high, with a small gap.</td>
            <td>Linear model on curved data; depth-2 tree; too strong $\lambda$.</td>
          </tr>
          <tr>
            <td><strong>High Variance (Overfitting)</strong></td>
            <td>Model memorizes sample-specific noise $\varepsilon$ in $\mathcal{D}$. Retraining on another random split shifts $\hat{f}(x)$ wildly.</td>
            <td>Train error is <strong>very low</strong>, while validation error climbs <strong>much higher</strong>.</td>
            <td>Unpruned deep tree; high-degree polynomial; training too long on small data.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Train vs. Validation Error Curve</div>
    <svg viewBox="0 0 320 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Train vs Validation error across model capacity">
      <style>
        .bv-ax { stroke: var(--border-strong); stroke-width: 1.3; fill: none; }
        .bv-tr { stroke: var(--teal); stroke-width: 2.3; fill: none; }
        .bv-va { stroke: var(--rose); stroke-width: 2.3; fill: none; }
        .bv-txt { font-family: var(--font-sans); font-size: 10px; fill: var(--ink-muted); }
        .bv-lbl { font-family: var(--font-mono); font-size: 10px; font-weight: 600; }
      </style>
      <rect x="135" y="18" width="44" height="140" fill="var(--accent-soft)" rx="4"/>
      <line x1="34" y1="158" x2="304" y2="158" class="bv-ax"/>
      <line x1="34" y1="18" x2="34" y2="158" class="bv-ax"/>
      <!-- Train curve monotonically drops -->
      <path d="M 42 42 Q 115 112 295 148" class="bv-tr"/>
      <!-- Validation U-curve -->
      <path d="M 42 36 Q 115 102 157 96 T 295 36" class="bv-va"/>
      <line x1="157" y1="18" x2="157" y2="158" stroke="var(--accent)" stroke-dasharray="3 3"/>
      <text x="54" y="148" class="bv-txt">Underfit</text>
      <text x="157" y="14" text-anchor="middle" class="bv-lbl" fill="var(--accent)">Sweet Spot</text>
      <text x="234" y="148" class="bv-txt">Overfit</text>
      <text x="242" y="128" class="bv-lbl" fill="var(--teal)">Train</text>
      <text x="242" y="46" class="bv-lbl" fill="var(--rose)">Val</text>
      <text x="170" y="178" text-anchor="middle" class="bv-txt">Model Complexity / Capacity →</text>
    </svg>
    <div class="diagram-caption">Left of the sweet spot: both curves high (high bias). Right: training error drops toward zero while validation error rises (high variance).</div>
  </aside>
</div>

<div class="prose-with-aside">
  <div class="prose-main">
    <div class="callout insight">
      <div class="callout-title">Modern Regime · Double Descent &amp; Benign Overfitting</div>
      <p>
        The classical U-shaped curve breaks down in modern overparameterized deep learning where models have far more parameters than training samples ($p \gg n$):
      </p>
      <ol>
        <li><strong>Classical U-Curve ($p &lt; n$):</strong> Test error falls, then rises as capacity nears $n$.</li>
        <li><strong>Interpolation Threshold ($p \approx n$):</strong> Test error spikes sharply. Here the model has <em>just barely</em> enough parameters to pass through every training point—including noisy outliers—forcing wild wiggles between training samples.</li>
        <li><strong>Modern Second Descent ($p \gg n$):</strong> Beyond $n$, infinitely many functions interpolate the training set. Standard gradient descent implicitly picks the <em>smoothest, minimum-norm</em> interpolator, isolating local label noise without ruining global predictions (<strong>benign overfitting</strong>).</li>
      </ol>
      <p>
        In practice, explicit $L_2$ weight decay or early stopping suppresses that $p \approx n$ spike altogether. Experiment with Degree $d$ and Ridge $\lambda$ in the lab below to watch it appear and vanish.
      </p>
    </div>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Double Descent Curve</div>
    <svg viewBox="0 0 320 195" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Double descent test error curve">
      <style>
        .dd-ax { stroke: var(--border-strong); stroke-width: 1.3; fill: none; }
        .dd-te { stroke: var(--accent); stroke-width: 2.3; fill: none; }
        .dd-tr { stroke: var(--teal); stroke-width: 1.9; stroke-dasharray: 4 3; fill: none; }
        .dd-txt { font-family: var(--font-sans); font-size: 9.8px; fill: var(--ink-muted); }
      </style>
      <line x1="32" y1="158" x2="306" y2="158" class="dd-ax"/>
      <line x1="32" y1="18" x2="32" y2="158" class="dd-ax"/>
      <!-- Interpolation line -->
      <line x1="156" y1="22" x2="156" y2="158" stroke="var(--rose)" stroke-dasharray="3 3"/>
      <!-- Train curve hitting 0 at p=n -->
      <path d="M 40 52 Q 105 110 156 155 L 300 155" class="dd-tr"/>
      <!-- Test curve: U then spike at 156 then second descent -->
      <path d="M 40 44 Q 82 118 112 108 Q 138 96 156 26 Q 175 104 220 116 T 300 94" class="dd-te"/>
      <text x="156" y="16" text-anchor="middle" class="dd-txt" fill="var(--rose)">p ≈ n (Interp.)</text>
      <text x="80" y="144" text-anchor="middle" class="dd-txt">Classical</text>
      <text x="235" y="144" text-anchor="middle" class="dd-txt">Modern (p ≫ n)</text>
      <text x="250" y="84" class="dd-txt" fill="var(--accent)">Test Error</text>
      <text x="242" y="150" class="dd-txt" fill="var(--teal)">Train=0</text>
      <text x="170" y="178" text-anchor="middle" class="dd-txt">Parameters p / Model Width →</text>
    </svg>
    <div class="diagram-caption">Test error peaks right where training error first hits zero ($p \approx n$), then drops again in the heavily overparameterized regime.</div>
  </aside>
</div>

<div class="interactive-lab" data-lab="bias-variance"></div>

<h4>How to Measure Overfitting Reliably</h4>
<div class="prose-with-aside">
  <div class="prose-main">
    <ul>
      <li><strong>Training Curve (Loss vs. Epochs / Steps):</strong> Track train and validation loss every epoch. The point where validation loss stops falling and starts rising marks the onset of memorization—and where <strong>early stopping</strong> halts.</li>
      <li><strong>Calibration Drift (Cross-Entropy / ECE):</strong> Classifiers often start overfitting in log-loss confidence long before top-1 accuracy drops.</li>
      <li><strong>Sample-Size Learning Curves (Error vs. $n$):</strong> Plot train and validation error as training data grows ($10\% \to 100\%$). Converging high-error curves diagnose <em>high bias</em>; a persistent wide gap diagnoses <em>high variance</em>.</li>
      <li><strong>Leakage-Free Validation Splits:</strong> Random splits overestimate generalization whenever rows correlate. Use <strong>GroupKFold</strong> for repeated entities (patients, users, scaffolds), <strong>time-ordered splits</strong> with purge gaps for temporal data, and <strong>Nested CV</strong> when tuning on small $n$.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Training &amp; Learning Curves</div>
    <svg viewBox="0 0 320 205" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Training curve over epochs and sample-size learning curve">
      <style>
        .lc-ax { stroke: var(--border-strong); stroke-width: 1.2; fill: none; }
        .lc-tr { stroke: var(--teal); stroke-width: 2; fill: none; }
        .lc-va { stroke: var(--rose); stroke-width: 2; fill: none; }
        .lc-txt { font-family: var(--font-sans); font-size: 9.8px; fill: var(--ink-muted); }
      </style>
      <!-- Top: Training Curve (Epochs) -->
      <text x="160" y="13" text-anchor="middle" class="lc-txt" font-weight="700">1. Training Curve (Loss vs. Epochs)</text>
      <line x1="28" y1="88" x2="298" y2="88" class="lc-ax"/>
      <line x1="28" y1="20" x2="28" y2="88" class="lc-ax"/>
      <path d="M 35 28 Q 110 72 290 83" class="lc-tr"/>
      <path d="M 35 26 Q 115 62 170 55 T 290 38" class="lc-va"/>
      <line x1="170" y1="22" x2="170" y2="88" stroke="var(--amber)" stroke-dasharray="3 3"/>
      <text x="170" y="99" text-anchor="middle" class="lc-txt" fill="var(--amber)">Early Stop</text>

      <!-- Bottom: Learning Curve (n) -->
      <text x="160" y="120" text-anchor="middle" class="lc-txt" font-weight="700">2. Learning Curve (Error vs. Data n)</text>
      <line x1="28" y1="190" x2="298" y2="190" class="lc-ax"/>
      <line x1="28" y1="128" x2="28" y2="190" class="lc-ax"/>
      <path d="M 35 182 Q 110 164 290 156" class="lc-tr"/>
      <path d="M 35 132 Q 115 144 290 150" class="lc-va"/>
      <text x="225" y="144" class="lc-txt" fill="var(--rose)">Val</text>
      <text x="225" y="172" class="lc-txt" fill="var(--teal)">Train</text>
    </svg>
    <div class="diagram-caption">Top: divergence over epochs triggers early stopping. Bottom: converging curves vs. persistent gap distinguishes high bias from high variance.</div>
  </aside>
</div>

<h4>Practical Mechanisms to Prevent Overfitting</h4>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Technique</th><th>How It Works in Practice</th><th>When to Use</th></tr>
    </thead>
    <tbody>
      <tr><td><strong>More / Augmented Data</strong></td><td>Cuts variance directly by enforcing realistic invariances (crops, flips, jitter, paraphrases).</td><td>First lever whenever labeled data is limited.</td></tr>
      <tr><td><strong>Weight Decay ($L_2$ / AdamW)</strong></td><td>Shrinks large weights so predictions rely smoothly on many features rather than spikes.</td><td>Universal default for linear and deep models.</td></tr>
      <tr><td><strong>Early Stopping</strong></td><td>Halts training at minimum validation loss before late-stage noise memorization.</td><td>GBDTs and neural fine-tuning.</td></tr>
      <tr><td><strong>Dropout / DropPath</strong></td><td>Randomly masks activations or residual blocks during training to stop brittle co-adaptation.</td><td>ViTs, small MLPs, multi-epoch fine-tuning.</td></tr>
      <tr><td><strong>Label Smoothing &amp; Mixup</strong></td><td>Softens $0/1$ targets or linearly blends pairs of samples to smooth decision boundaries.</td><td>Classifiers with overconfident logits.</td></tr>
      <tr><td><strong>Ensembling / Bagging</strong></td><td>Averages diverse models (e.g., Random Forests) to cancel independent variance errors.</td><td>Tabular ML and high-stakes predictions.</td></tr>
    </tbody>
  </table>
</div>
`
    },
    {
      id: "l1-l2-regularization",
      title: "1.2 L1 vs. L2 Regularization: Linear, Neural Nets & Tree Models",
      summary: "Why L1 produces exact zeros for feature selection while L2 shrinks smoothly, Elastic Net, and how L1/L2 behave in neural networks vs. GBDT trees.",
      html: String.raw`
<p>
  Regularized empirical risk adds a norm penalty to the training loss $\mathcal{L}(w)$:
  $$
  \mathcal{L}_{\text{reg}}(w) = \mathcal{L}(w) + \lambda \, R(w),
  $$
  where <strong>$L_2$ (Ridge / Weight Decay)</strong> uses $R(w) = \frac{1}{2}\|w\|_2^2 = \frac{1}{2}\sum_j w_j^2$, <strong>$L_1$ (Lasso)</strong> uses $R(w) = \|w\|_1 = \sum_j |w_j|$, and <strong>Elastic Net</strong> blends both ($\lambda_1\|w\|_1 + \frac{\lambda_2}{2}\|w\|_2^2$).
</p>

<h4>Why $L_1$ Does Feature Selection While $L_2$ Only Shrinks</h4>
<ol>
  <li><strong>Constraint Geometry (Diamond Corners vs. Smooth Circle):</strong> Minimizing loss plus $\lambda\|w\|_q^q$ equals minimizing loss inside a budget ball $\|w\|_q \le t$. The $L_1$ diamond has sharp vertices sitting directly on coordinate axes $(t, 0)$ and $(0, t)$ that catch expanding loss contours and lock irrelevant weights to exact zero; the smooth $L_2$ sphere lacks corners, so tangency leaves both coordinates non-zero.</li>
  <li><strong>Gradient Force Near Zero:</strong> $L_2$ pulls with force $\lambda w_j$, which <em>vanishes</em> as $w_j \to 0$ (leaving small non-zero weights). $L_1$ pulls with a <strong>constant force $\pm\lambda$</strong> all the way down to $0$ (<em>Soft-Thresholding</em>), overpowering noisy correlations and snapping weak weights to exact $0.000$.</li>
  <li><strong>Correlated Features:</strong> $L_2$ splits weight evenly across correlated features (reducing variance); $L_1$ tends to pick one arbitrarily and zero the other. Elastic Net restores stability while keeping sparsity.</li>
</ol>

<div class="interactive-lab" data-lab="l1-l2"></div>

<h4>How $L_1$ and $L_2$ Work in Neural Networks vs. Tree Models (GBDTs)</h4>
<p>
  Do $L_1$ and $L_2$ keep the exact same sparsity vs. shrinkage behavior in neural networks and trees? <strong>Yes in principle, but what "weights" are regularized differs completely:</strong>
</p>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Property</th><th>Neural Networks (Continuous SGD / AdamW)</th><th>Tree Ensembles (XGBoost / LightGBM)</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>What is regularized?</strong></td>
        <td>Continuous connection weights $W$ inside Linear/Conv layers.</td>
        <td><strong>Leaf output scores $w_j$</strong> (plus leaf count penalty $\gamma T$), <em>not</em> input feature weights.</td>
      </tr>
      <tr>
        <td><strong>$L_1$ Effect</strong></td>
        <td>Drives unused connection weights to zero (in practice, noisy mini-batch gradients make pruning/MoE more common than raw $L_1$).</td>
        <td><code>reg_alpha</code> ($\alpha \sum |w_j|$): soft-thresholds leaf output weights $w_j$ to exact zero, pruning low-signal leaves.</td>
      </tr>
      <tr>
        <td><strong>$L_2$ Effect</strong></td>
        <td><code>weight_decay</code> ($\lambda \sum w^2$): smoothly shrinks weights proportionally, improving conditioning and generalization.</td>
        <td><code>reg_lambda</code> ($\lambda \sum w_j^2$): enters the Newton denominator $w_j^* = -\frac{G_j}{H_j+\lambda}$, dampening extreme leaf values on small samples.</td>
      </tr>
      <tr>
        <td><strong>Primary Feature Selection</strong></td>
        <td>$L_1$ / structured group-lasso penalties or pruning.</td>
        <td><strong>Greedy Split Gain</strong> (impurity/loss reduction) + depth limits, rather than $L_1$ on input features.</td>
      </tr>
    </tbody>
  </table>
</div>
<p>
  <em>For the full KKT subdifferential derivation, SVD shrinkage, and Bayesian MAP priors, see <a href="advanced.html#l1-l2-regularization">Advanced Math &amp; Theory → 1.2</a>.</em>
</p>
`
    }
  ]
});
