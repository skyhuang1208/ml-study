window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "ensembles-trees",
  number: "03",
  title: "Tree Ensembles: Random Forests, GBDT, XGBoost & LightGBM",
  subtitle: "Bootstrap OOB mechanics, how feature subsampling decorrelates trees, first-order gradient boosting, and XGBoost/LightGBM second-order engineering.",
  readingTime: "20 min",
  sections: [
    {
      id: "random-forest-bagging",
      title: "3.1 Bootstrapping, Bagging, Random Forests & Feature Handling",
      summary: "How 63.2% bootstrap sampling creates OOB validation, why feature subsampling breaks the bagging variance floor, Gini/Entropy/MSE split criteria, and practical feature pitfalls.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      Single deep decision trees have low bias (they can carve complex non-linear boundaries) but <strong>very high variance</strong>: dropping or perturbing a few training rows flips an early split and reshapes the whole tree. <strong>Bagging</strong> (Bootstrap Aggregating) fixes this by training $B$ independent trees on $B$ bootstrap datasets—each created by sampling $n$ rows uniformly <em>with replacement</em>—and averaging their predictions.
    </p>
    <ul>
      <li><strong>Out-of-Bag (OOB) Validation:</strong> Because sampling with replacement leaves out roughly $(1 - 1/n)^n \approx 1/e \approx \mathbf{36.8\%}$ of rows per tree, each training point $x_i$ can be evaluated using only the $\approx 37\%$ of trees that never saw it—giving a nearly free internal validation score.</li>
      <li><strong>Why Bagging Plateaus &amp; How Random Forests Fix It:</strong> Averaging $B$ trees with variance $\sigma^2$ and pairwise correlation $\rho$ gives ensemble variance:
        $$
        \operatorname{Var}(\bar{T}_B) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2.
        $$
        In plain bagging, one dominant feature gets picked near the root of almost every tree, keeping $\rho$ high and creating a variance floor $\rho\sigma^2$. <strong>Random Forests</strong> add a second randomness injection: at <em>every split</em>, each tree only considers a random subset of $m \ll p$ features (typically $\sqrt{p}$ for classification, $p/3$ for regression). That forces trees to use diverse feature pathways, lowering $\rho$ dramatically—and unlike boosting, adding more trees ($B \to \infty$) <strong>does not overfit</strong>.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Bagging vs. Boosting</div>
    <ul>
      <li><strong>Random Forest (Bagging):</strong> Parallel deep trees; cuts <strong>variance</strong>; safe as $B\to\infty$.</li>
      <li><strong>GBDT (Boosting):</strong> Sequential shallow trees; cuts <strong>bias</strong>; needs small $\nu$ + early stopping.</li>
      <li><strong>Tabular Rule:</strong> LightGBM/XGBoost usually win on accuracy; RF wins on zero-tuning robustness.</li>
    </ul>
  </aside>
</div>

<h4>How Each Tree Picks Splits: Gini Impurity, Entropy &amp; Regression Objectives</h4>
<p>
  At every internal node, a decision tree tests candidate thresholds across its $m$ randomly subsampled features and chooses the split $(j, s)$ that maximizes <strong>weighted impurity reduction</strong>:
  $$
  \Delta I = I_{\text{parent}} - \left(\frac{n_L}{n} I_L + \frac{n_R}{n} I_R\right),
  $$
  where $n = n_L + n_R$ is the parent node's sample count and $I$ measures node impurity or target variance.
</p>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Task &amp; Criterion</th><th>Node Impurity $I$</th><th>Engineering Behavior</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Gini Impurity</strong><br><span class="mono-dim">Classification · default</span></td>
        <td>$1 - \sum_{k=1}^K p_k^2$ ($p_k$: class-$k$ fraction in node)</td>
        <td>Probability of misclassifying a random node sample if labeled by the node distribution ($0$ = pure, $0.5$ = 50/50 binary). Fast (no logs); tends to isolate the largest class cleanly.</td>
      </tr>
      <tr>
        <td><strong>Shannon Entropy</strong><br><span class="mono-dim">Classification · Info Gain / Log-Loss</span></td>
        <td>$-\sum_{k=1}^K p_k \log_2 p_k$</td>
        <td>Slightly more sensitive to minority-class purity near $p_k \to 0$ and slightly slower due to <code>log</code>; typically produces nearly identical ensemble accuracy to Gini.</td>
      </tr>
      <tr>
        <td><strong>Variance / MSE</strong><br><span class="mono-dim">Regression · squared_error</span></td>
        <td>$\frac{1}{n}\sum_{i\in I}(y_i - \bar{y}_I)^2$</td>
        <td>Fast $O(1)$ incremental evaluation via running sums as thresholds scan; sensitive to heavy-tailed target outliers.</td>
      </tr>
      <tr>
        <td><strong>MAE ($L_1$) &amp; Poisson</strong><br><span class="mono-dim">Regression · specialized</span></td>
        <td>$\frac{1}{n}\sum_{i\in I}|y_i - \tilde{y}_I|$ (median $\tilde{y}_I$) / Poisson deviance</td>
        <td>$L_1$ resists extreme outliers at higher split-search cost (maintaining running medians); Poisson deviance fits non-negative count targets cleanly.</td>
      </tr>
    </tbody>
  </table>
</div>
<p class="muted">
  <strong>Practical rule:</strong> Unlike boosting—which differentiates a global loss across sequential trees—each Random Forest tree optimizes its local node impurity greedily. Switching <code>gini</code> vs. <code>entropy</code> rarely moves test accuracy noticeably compared to tuning <code>max_features</code>, <code>min_samples_leaf</code>, or features.
</p>

<h4>How Tree Ensembles Handle Real-World Features</h4>
<ul>
  <li><strong>No Feature Scaling Needed:</strong> Threshold splits $x_j \le s$ depend only on rank order, making trees invariant to log transforms or feature scales. (The flip side: trees cannot extrapolate smooth linear trends outside the training range.)</li>
  <li><strong>Missing Values:</strong> Classic sklearn Random Forests historically required imputation; modern GBDTs (XGBoost/LightGBM/HistGBDT) natively learn at every split whether missing values belong in the left or right child based on training gain.</li>
  <li><strong>High-Cardinality Categoricals:</strong> Naive one-hot encoding fragments trees into shallow sparse splits. Modern engines sort categories by target/gradient statistics (LightGBM's Fisher-exact grouping; CatBoost's permutation-ordered target encoding to stop target leakage).</li>
  <li><strong>Feature Importance Traps:</strong> Built-in impurity importance (<strong>MDI</strong>) systematically over-credits high-cardinality continuous/ID features and splits credit unevenly across correlated twins. Always prefer <strong>Permutation Importance</strong> on a held-out split or <strong>TreeSHAP</strong>.</li>
</ul>
`
    },
    {
      id: "gbdt-first-order",
      title: "3.2 First-Order Gradient Boosted Decision Trees (Friedman)",
      summary: "Boosting as sequential error correction in function space, fitting trees to negative gradients (pseudo-residuals), and leaf-value updates for MSE and Log-Loss.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      While Random Forests grow deep trees in parallel to <em>reduce variance</em>, <strong>Gradient Boosting (GBDT)</strong> grows shallow trees sequentially to <em>reduce bias</em>, each new tree correcting the mistakes left by the ensemble so far:
      $$
      F_M(x) = F_0(x) + \sum_{m=1}^M \nu\, f_m(x),
      $$
      where $\nu \in (0, 1]$ is the learning rate (shrinkage). Small $\nu$ (e.g., $0.03\text{–}0.1$) with more trees + early stopping almost always generalizes better than big greedy steps.
    </p>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Sequential Residual Correction</div>
    <svg viewBox="0 0 300 110" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Sequential boosting stages">
      <style>
        .gb-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .gb-t { font-family: var(--font-mono); font-size: 10px; fill: var(--ink); }
        .gb-a { stroke: var(--accent); stroke-width: 1.5; fill: none; }
      </style>
      <rect x="8" y="34" width="54" height="36" class="gb-b"/><text x="35" y="55" text-anchor="middle" class="gb-t">F₀</text>
      <text x="72" y="56" class="gb-t">+</text>
      <rect x="84" y="34" width="62" height="36" class="gb-b"/><text x="115" y="50" text-anchor="middle" class="gb-t">ν·Tree₁</text><text x="115" y="63" text-anchor="middle" class="gb-t" fill="var(--rose)">fit r₁</text>
      <text x="156" y="56" class="gb-t">+</text>
      <rect x="168" y="34" width="62" height="36" class="gb-b"/><text x="199" y="50" text-anchor="middle" class="gb-t">ν·Tree₂</text><text x="199" y="63" text-anchor="middle" class="gb-t" fill="var(--teal)">fit r₂</text>
      <text x="240" y="56" class="gb-t">→ F_M</text>
      <text x="150" y="92" text-anchor="middle" class="gb-t" fill="var(--ink-muted)">Each step fits negative gradient</text>
    </svg>
  </aside>
</div>

<div class="callout derivation">
  <div class="callout-title">How First-Order GBDT Works Step by Step</div>
  <ol>
    <li><strong>Start with a constant baseline $F_0(x)$</strong> (mean $y$ for MSE; log-odds for classification).</li>
    <li><strong>Compute pseudo-residuals (negative gradients):</strong> For every row $i$, measure which direction reduces loss $L(y_i, F)$ fastest:
      $$
      r_{im} = -\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\Bigg|_{F = F_{m-1}}.
      $$
      For MSE loss, $r_{im} = y_i - F_{m-1}(x_i)$ (literal residuals). For binary Log-Loss, $r_{im} = y_i - p_{i,m-1}$ (label minus predicted probability).</li>
    <li><strong>Fit a shallow CART regression tree $h_m(x)$ using MSE gain on $r_{im}$:</strong> During split search, tree $m$ does <em>not</em> evaluate the original loss $L$ directly. Instead, it finds splits $(I \to I_L, I_R)$ that maximize squared-error / variance reduction on the pseudo-residuals:
      $$
      \text{Gain}_{\text{CART}}(I \to I_L, I_R) = \sum_{i\in I}(r_{im}-\bar{r}_I)^2 - \left[\sum_{i\in I_L}(r_{im}-\bar{r}_{I_L})^2 + \sum_{i\in I_R}(r_{im}-\bar{r}_{I_R})^2\right].
      $$</li>
    <li><strong>Re-optimize leaf values $\gamma_{jm}$ under the true loss $L$:</strong> Once the tree's leaf partitions $\{R_{jm}\}$ are fixed, discard the CART leaf means and solve for the best constant step $\gamma_{jm} = \arg\min_{\gamma} \sum_{x_i \in R_{jm}} L(y_i, F_{m-1}(x_i) + \gamma)$ inside each leaf (for MSE it equals the leaf mean; for Log-Loss a 1-step Newton update gives $\frac{\sum (y_i - p_i)}{\sum p_i(1-p_i)}$), then add $\nu \gamma_{jm}$ to $F_{m-1}$.</li>
  </ol>
</div>

<div class="callout insight">
  <div class="callout-title">1st Derivative vs. $y - F_{m-1}(x)$: When Are They the Same?</div>
  <p>
    The pseudo-residual is <strong>always the negative 1st derivative</strong> $r_{im} = -\partial_F L(y_i, F_{m-1}(x_i))$. It only simplifies to the literal residual $y_i - F_{m-1}(x_i)$ when the loss is squared error:
  </p>
  <div class="table-wrap">
    <table>
      <thead>
        <tr><th>Loss $L(y, F)$</th><th>Pseudo-Residual $r_{im} = -\partial_F L$</th><th>Optimal Leaf Update $\gamma_{jm}$</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>MSE</strong> $\frac{1}{2}(y - F)^2$</td>
          <td>$y_i - F_{m-1}(x_i)$ (literal residual)</td>
          <td>Leaf mean of $r_{im}$</td>
        </tr>
        <tr>
          <td><strong>MAE / $L_1$</strong> $|y - F|$</td>
          <td>$\operatorname{sign}(y_i - F_{m-1}(x_i)) \in \{+1, -1\}$ (direction only; outlier-safe)</td>
          <td>Leaf <em>median</em> of $y_i - F_{m-1}(x_i)$</td>
        </tr>
        <tr>
          <td><strong>Binary Log-Loss</strong> $-yF + \log(1+e^F)$</td>
          <td>$y_i - p_{i,m-1}$ where $p_{i,m-1} = \sigma(F_{m-1}(x_i))$</td>
          <td>$\approx \frac{\sum (y_i - p_i)}{\sum p_i(1-p_i)}$ (1 Newton step)</td>
        </tr>
      </tbody>
    </table>
  </div>
</div>
<p>
  Notice the gap in first-order GBDT: the tree <em>structure</em> is built purely with first derivatives (squared error on $r_{im}$), ignoring loss curvature until after the splits are fixed. Second-order boosting solves this cleanly.
</p>
`
    },
    {
      id: "xgboost-lightgbm",
      title: "3.3 Second-Order Boosting: XGBoost & LightGBM Internals",
      summary: "Why adding second-order curvature (Hessian h_i) gives exact Newton leaf weights and split gain, histogram binning, Level-wise vs. Leaf-wise growth, GOSS, EFB, and native categorical splitting.",
      html: String.raw`
<p>
  <strong>XGBoost</strong> and <strong>LightGBM</strong> approximate the loss at iteration $t$ with a second-order Taylor expansion using both the first derivative (gradient $g_i = \partial_{\hat{y}} L$) and second derivative (curvature/Hessian $h_i = \partial^2_{\hat{y}} L$), plus tree regularization $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda\sum_{j=1}^T w_j^2$ ($T$ leaves, $L_2$ leaf penalty $\lambda$, per-leaf complexity cost $\gamma$).
</p>
<p>
  Summing gradients $G_j = \sum_{i \in I_j} g_i$ and Hessians $H_j = \sum_{i \in I_j} h_i$ inside each leaf $j$ gives a simple closed-form <strong>optimal Newton leaf weight</strong> and <strong>Split Gain</strong>:
  $$
  w_j^* = -\frac{G_j}{H_j + \lambda},
  \qquad
  \text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma.
  $$
  <strong>Why curvature $h_i$ helps:</strong> In log-loss, $h_i = p_i(1-p_i)$ acts as an automatic confidence weight. Already-confident points ($p_i \approx 0$ or $1$) contribute tiny $h_i$, while uncertain boundary points ($p_i \approx 0.5$) have maximum $h_i = 0.25$—stabilizing Newton steps and driving <code>min_child_weight</code> ($H_j \ge c_{\min}$). Note also how XGBoost's <code>reg_lambda</code> ($L_2$) shrinks $w_j^*$ smoothly while <code>reg_alpha</code> ($L_1$) can zero out entire low-gain leaf outputs.
</p>

<div class="diagram-box">
  <svg viewBox="0 0 760 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Level-wise vs Leaf-wise tree growth">
    <style>
      .svg-lbl { font-family: var(--font-sans); font-size: 12px; fill: var(--ink); font-weight: 600; }
      .svg-sub { font-family: var(--font-mono); font-size: 10.5px; fill: var(--ink-muted); }
      .node-act { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.8; }
      .node-leaf { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.6; }
      .edge { stroke: var(--border-strong); stroke-width: 1.6; fill: none; }
    </style>
    <text x="175" y="22" text-anchor="middle" class="svg-lbl">Level-Wise Growth (Classic XGBoost)</text>
    <text x="175" y="38" text-anchor="middle" class="svg-sub">Balanced depth; splits entire layer simultaneously</text>
    <line x1="175" y1="68" x2="105" y2="112" class="edge"/>
    <line x1="175" y1="68" x2="245" y2="112" class="edge"/>
    <line x1="105" y1="112" x2="68" y2="162" class="edge"/>
    <line x1="105" y1="112" x2="142" y2="162" class="edge"/>
    <line x1="245" y1="112" x2="208" y2="162" class="edge"/>
    <line x1="245" y1="112" x2="282" y2="162" class="edge"/>
    <circle cx="175" cy="68" r="14" class="node-act"/><text x="175" y="72" text-anchor="middle" class="svg-sub">1</text>
    <circle cx="105" cy="112" r="13" class="node-act"/><text x="105" y="116" text-anchor="middle" class="svg-sub">2</text>
    <circle cx="245" cy="112" r="13" class="node-act"/><text x="245" y="116" text-anchor="middle" class="svg-sub">2</text>
    <rect x="54" y="150" width="28" height="22" rx="5" class="node-leaf"/><text x="68" y="165" text-anchor="middle" class="svg-sub">L</text>
    <rect x="128" y="150" width="28" height="22" rx="5" class="node-leaf"/><text x="142" y="165" text-anchor="middle" class="svg-sub">L</text>
    <rect x="194" y="150" width="28" height="22" rx="5" class="node-leaf"/><text x="208" y="165" text-anchor="middle" class="svg-sub">L</text>
    <rect x="268" y="150" width="28" height="22" rx="5" class="node-leaf"/><text x="282" y="165" text-anchor="middle" class="svg-sub">L</text>

    <line x1="380" y1="15" x2="380" y2="205" stroke="var(--border)" stroke-dasharray="4 4"/>

    <text x="570" y="22" text-anchor="middle" class="svg-lbl">Leaf-Wise / Best-First Growth (LightGBM)</text>
    <text x="570" y="38" text-anchor="middle" class="svg-sub">Splits max-Gain leaf; lower loss per leaf, needs max_depth</text>
    <line x1="570" y1="68" x2="495" y2="110" class="edge"/>
    <line x1="570" y1="68" x2="645" y2="110" class="edge"/>
    <line x1="645" y1="110" x2="600" y2="152" class="edge"/>
    <line x1="645" y1="110" x2="690" y2="152" class="edge"/>
    <line x1="600" y1="152" x2="565" y2="192" class="edge"/>
    <line x1="600" y1="152" x2="635" y2="192" class="edge"/>
    <circle cx="570" cy="68" r="14" class="node-act"/><text x="570" y="72" text-anchor="middle" class="svg-sub">1</text>
    <rect x="481" y="99" width="28" height="22" rx="5" class="node-leaf"/><text x="495" y="114" text-anchor="middle" class="svg-sub">L</text>
    <circle cx="645" cy="110" r="13" class="node-act"/><text x="645" y="114" text-anchor="middle" class="svg-sub">2</text>
    <circle cx="600" cy="152" r="13" class="node-act"/><text x="600" y="156" text-anchor="middle" class="svg-sub">3</text>
    <rect x="676" y="141" width="28" height="22" rx="5" class="node-leaf"/><text x="690" y="156" text-anchor="middle" class="svg-sub">L</text>
    <rect x="551" y="181" width="28" height="22" rx="5" class="node-leaf"/><text x="565" y="196" text-anchor="middle" class="svg-sub">L</text>
    <rect x="621" y="181" width="28" height="22" rx="5" class="node-leaf"/><text x="635" y="196" text-anchor="middle" class="svg-sub">L</text>
  </svg>
  <div class="diagram-caption">Level-wise growth stays balanced and naturally regularized; LightGBM's leaf-wise growth always expands the highest-gain leaf (faster convergence per leaf count, so cap <code>max_depth</code> and <code>min_data_in_leaf</code> on small datasets).</div>
</div>

<h4>Why XGBoost &amp; LightGBM Are So Fast</h4>
<ul>
  <li><strong>Histogram Binning + Subtraction Trick:</strong> Instead of re-sorting continuous floats at every split, both engines bin features once into $\le 256$ integer buckets, accumulate $(G, H)$ histograms on the smaller child, and get the larger child's histogram by subtraction ($H_{\text{parent}} - H_{\text{left}}$).</li>
  <li><strong>LightGBM GOSS (Gradient-based One-Side Sampling):</strong> Keeps all large-gradient (hard) rows, randomly subsamples the small-gradient (already well-fit) rows, and scales their gradients up by $\frac{1-a}{b}$ to stay unbiased while scanning far fewer rows.</li>
  <li><strong>LightGBM EFB (Exclusive Feature Bundling):</strong> Packs mutually sparse one-hot/zero-inflated features into single dense bins so split finding scales with bundles rather than raw column count.</li>
</ul>

<h4>Native Categorical Feature Handling: XGBoost vs. LightGBM</h4>
<p>
  A categorical column with $K$ unique values has $2^{K-1} - 1$ possible binary subsets—intractable to enumerate when $K$ is large—while naive one-hot encoding forces trees into deep, sparse 1-vs-rest peels. Both XGBoost (<code>enable_categorical=True</code> with <code>hist</code>/<code>approx</code>) and LightGBM (<code>categorical_feature</code>) solve this via <strong>Gradient/Hessian Sorting</strong> (Fisher's optimal ordering): at each split node, aggregate $G_c = \sum_{i\in c} g_i$ and $H_c = \sum_{i\in c} h_i$ per category $c$, compute each category's regularized score $s_c = \frac{G_c}{H_c + \lambda}$ (matching optimal leaf weight $w_c^* = -s_c$), <strong>sort categories by $s_c$</strong>, and scan only the $K - 1$ contiguous prefix splits using the exact same second-order $\text{Gain}$ formula—dropping complexity from $O(2^K)$ to $O(K \log K)$.
</p>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Dimension</th><th>XGBoost (<code>enable_categorical=True</code>)</th><th>LightGBM (<code>categorical_feature</code>)</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Input &amp; Enabling</strong></td>
        <td>Requires <code>tree_method='hist'</code> (or <code>'approx'</code>) + pandas/Arrow <code>category</code> dtype + <code>enable_categorical=True</code>.</td>
        <td>Accepts pandas <code>category</code> or integer-encoded indices via <code>categorical_feature</code> directly.</td>
      </tr>
      <tr>
        <td><strong>Low vs. High $K$</strong></td>
        <td>1-vs-rest for small $K \le$ <code>max_cat_to_onehot</code> (default 4); partition sorting above, capped by <code>max_cat_threshold</code>.</td>
        <td>1-vs-rest for small $K \le$ <code>max_cat_to_onehot</code> (default 4); Fisher's $G_c/(H_c + \lambda)$ sort over histogram bins above.</td>
      </tr>
      <tr>
        <td><strong>Overfit Guardrails</strong></td>
        <td>Controlled by <code>reg_lambda</code>, <code>min_child_weight</code>, and <code>max_cat_threshold</code>.</td>
        <td>Adds dedicated smoothing (<code>cat_smooth</code> pseudocount, <code>cat_l2</code>) and <code>min_data_per_group</code> to suppress noisy rare categories.</td>
      </tr>
      <tr>
        <td><strong>Missing / Unseen</strong></td>
        <td colspan="2">Both learn a default branch direction for <code>NaN</code>; unseen categories at inference fall through to the default/fallback side. For extreme-cardinality text/IDs or multi-class tasks, CatBoost's permutation-ordered target encoding is often even stronger against target leakage.</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="interactive-lab" data-lab="xgboost-gain"></div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Breiman (2001), <a href="https://link.springer.com/article/10.1023/A:1010933404324" target="_blank" rel="noopener noreferrer">Random Forests</a> · Friedman (2001), <a href="https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full" target="_blank" rel="noopener noreferrer">Gradient Boosting Machine</a></li>
    <li>Chen &amp; Guestrin (2016), <a href="https://arxiv.org/abs/1603.02754" target="_blank" rel="noopener noreferrer">XGBoost</a> · Ke et al. (2017), <a href="https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree" target="_blank" rel="noopener noreferrer">LightGBM</a></li>
    <li><em>Full second-order Taylor &amp; ensemble variance derivations:</em> <a href="advanced.html#xgboost-lightgbm">Advanced Math &amp; Theory → Module 03</a></li>
  </ul>
</div>
`
    }
  ]
});
