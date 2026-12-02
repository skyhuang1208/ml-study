window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "ensembles-trees",
  number: "03",
  title: "Tree Ensembles: Bagging, Random Forests & Gradient Boosting",
  subtitle: "Bootstrap OOB asymptotics, correlation reduction, Friedman's functional gradient descent, and the exact second-order machinery of XGBoost & LightGBM.",
  readingTime: "28 min",
  sections: [
    {
      id: "random-forest-bagging",
      title: "3.1 Bootstrapping, Bagging, Random Forests & Feature Handling",
      summary: "0.632 OOB derivation, ensemble variance formula showing why mtry breaks the bagging floor, missingness handling, high-cardinality categorical splits, and MDI vs. TreeSHAP.",
      html: String.raw`
<p>
  Deep decision trees are low-bias, high-variance estimators: small perturbations in $\mathcal{D}$ alter early greedy splits and cascade through the entire subtree. <strong>Bagging</strong> (Bootstrap Aggregating) stabilizes unstable estimators by averaging across $B$ bootstrap resamples $\mathcal{D}_b^*$, each formed by sampling $n$ rows uniformly <em>with replacement</em> from $\mathcal{D}$.
</p>
<p>
  For any observation $x_i$, the probability it is omitted from a single bootstrap sample $\mathcal{D}_b^*$ is $(1 - \frac{1}{n})^n \xrightarrow{n\to\infty} e^{-1} \approx 0.3679$. Consequently, each tree trains on roughly $63.2\%$ unique examples and leaves $36.8\%$ as an internal <strong>Out-of-Bag (OOB)</strong> validation set. Averaging predictions for $x_i$ strictly across the $\approx 0.368 B$ trees where $x_i \notin \mathcal{D}_b^*$ yields an unbiased OOB generalization estimate without holding out a separate split.
</p>

<div class="callout derivation">
  <div class="callout-title">Derivation · Why Bagging Plateaus and Random Forests Break the Floor</div>
  <p>Let $T_1(x), \dots, T_B(x)$ be identically distributed trees with marginal variance $\sigma^2 = \operatorname{Var}(T_b(x))$ and pairwise correlation $\rho = \operatorname{Corr}(T_a(x), T_b(x))$ induced by sharing the same underlying dataset $\mathcal{D}$. The variance of the ensemble average $\bar{T}_B(x) = \frac{1}{B}\sum_{b=1}^B T_b(x)$ is:</p>
  $$
  \begin{aligned}
  \operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^B T_b(x)\right)
  &= \frac{1}{B^2}\left(\sum_{b=1}^B \operatorname{Var}(T_b) + \sum_{a \neq b}\operatorname{Cov}(T_a, T_b)\right) \\
  &= \frac{1}{B^2}\left(B\sigma^2 + B(B-1)\rho\sigma^2\right)
  = \underbrace{\rho\sigma^2}_{\text{irreducible floor as } B\to\infty} + \frac{1-\rho}{B}\sigma^2.
  \end{aligned}
  $$
  <p><strong>Key Insight:</strong> Pure bagging leaves $\rho$ large because a dominant strong predictor is chosen at the root of almost every bootstrap tree, making all $B$ trees structurally correlated. <strong>Random Forests</strong> inject feature subsampling at <em>every split node</em> (evaluating only $m \ll p$ random candidate features, typically $m = \lfloor\sqrt{p}\rfloor$ for classification and $m = \lfloor p/3 \rfloor$ for regression). Subsampling forces trees to explore orthogonal predictive pathways, drastically reducing $\rho$ at a minor cost to single-tree bias—and crucially, <strong>never overfits as $B \to \infty$</strong> (variance strictly decreases monotonically in $B$).</p>
</div>

<h4>CART Split Objectives &amp; Strict Concavity of Impurity Functions</h4>
<p>
  Within each bootstrap tree, every split $(j, s)$ over the sampled $m$ candidate predictors maximizes weighted impurity reduction $\Delta I = I(P) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R)$:
</p>
<ul>
  <li><strong>Gini Impurity (Classification):</strong> $I_{\text{Gini}}(p) = 1 - \sum_{k=1}^K p_k^2 = \sum_{k=1}^K p_k(1 - p_k)$, which equals the expected Brier variance (misclassification rate under random label draws matching $p$).</li>
  <li><strong>Shannon Entropy (Classification):</strong> $I_{\text{Ent}}(p) = -\sum_{k=1}^K p_k \log_2 p_k$.</li>
  <li><strong>Regression Objectives:</strong> Variance / MSE ($I_{\text{MSE}} = \frac{1}{n}\sum_{i\in I}(y_i - \bar{y}_I)^2$), Absolute Error / $L_1$ ($I_{\text{MAE}} = \frac{1}{n}\sum_{i\in I}|y_i - \tilde{y}_I|$ around node median $\tilde{y}_I$), and Poisson deviance for count targets.</li>
</ul>
<p>
  <strong>Why CART Uses Gini or Entropy Instead of Misclassification Rate $I_{\text{err}}(p) = 1 - \max_k p_k$:</strong> Both $I_{\text{Gini}}$ and $I_{\text{Ent}}$ are <em>strictly concave</em> functions of the probability vector $p$. By Jensen's inequality, any split where child class distributions differ ($p_L \neq p_R$) guarantees $\Delta I &gt; 0$. By contrast, $I_{\text{err}}(p)$ is piecewise-linear (only weakly concave): two pure-improving children whose argmax class stays the same yield $\Delta I_{\text{err}} = 0$, stalling greedy split search.
</p>

<h4>How Tree Ensembles Handle Features &amp; Their Pitfalls</h4>
<ul>
  <li><strong>Monotonic Invariance &amp; Interactions:</strong> Axis-aligned splits $x_j \le s$ depend only on rank order, making trees invariant to strictly monotone feature transformations ($\log x$, scaling) and immune to feature scale mismatch, while naturally capturing high-order interactions along depth-$d$ paths. Conversely, they struggle to extrapolate beyond the training convex hull or fit diagonal linear boundaries cleanly.</li>
  <li><strong>Missing Values:</strong> Classical CART uses <em>surrogate splits</em> (backup features maximizing agreement with the primary split). Modern RF implementations either impute or use Missing Incorporated in Attributes (MIA); GBDTs (XGBoost/LightGBM) learn a <strong>default branch direction</strong> at every node directly from training gain over non-missing vs. missing samples.</li>
  <li><strong>High-Cardinality Categoricals:</strong> Naive one-hot encoding induces fragmented sparse splits and deep unbalanced trees. Exact optimal binary partitioning over $K$ categories requires sorting categories by target mean (regression/binary, Fisher's theorem reduces $2^{K-1}-1$ subsets to $K-1$ threshold checks) or LightGBM's gradient-sum ratio $\frac{\sum_{i\in c} g_i}{\sum_{i\in c} h_i + \lambda}$. CatBoost prevents target leakage during this encoding via <em>ordered target statistics</em> on random permutations.</li>
  <li><strong>Collinearity &amp; Feature Importance Bias:</strong> Under correlated features, RF splits credit across collinear twins, halving Mean Decrease in Impurity (MDI). Worse, MDI is mathematically biased toward high-cardinality continuous/categorical features that offer more split points to overfit noise. Prefer <strong>Permutation Importance</strong> (evaluated out-of-sample) or <strong>TreeSHAP</strong> (exact polynomial-time $O(TLD^2)$ Shapley values).</li>
</ul>
`
    },
    {
      id: "gbdt-first-order",
      title: "3.2 First-Order Gradient Boosted Decision Trees (Friedman)",
      summary: "Functional gradient descent in function space, pseudo-residuals, two-step tree projection + Newton-free leaf line search, and worked losses (MSE, Log-Loss, Huber).",
      html: String.raw`
<p>
  Whereas Random Forests build deep trees independently in parallel to <em>reduce variance</em>, Gradient Boosting builds shallow trees sequentially to <em>reduce bias</em> via additive stagewise optimization:
  $$
  F_M(x) = F_0(x) + \sum_{m=1}^M \nu \, f_m(x), \qquad \nu \in (0, 1] \text{ (learning rate / shrinkage)}.
  $$
  Friedman (2001) framed boosting as <strong>steepest descent in function space</strong> $\mathcal{F}$, evaluating the functional gradient directly at the $n$ training points $\mathbf{F} = (F(x_1), \dots, F(x_n))^\top \in \mathbb{R}^n$.
</p>

<div class="callout derivation">
  <div class="callout-title">Algorithm · Friedman's First-Order GBDT</div>
  <ol>
    <li><strong>Initialize constant model:</strong> $F_0(x) = \arg\min_c \sum_{i=1}^n L(y_i, c)$.</li>
    <li><strong>For $m = 1, \dots, M$:</strong>
      <ul>
        <li>Compute <strong>pseudo-residuals</strong> (negative functional gradient at step $m-1$):
          $$
          r_{im} = -\left[\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}\right]_{F(x)=F_{m-1}(x)}, \qquad i=1,\dots,n.
          $$
        </li>
        <li><strong>Project onto tree space:</strong> Fit a regression tree $h_m(x)$ with $J_m$ disjoint leaf regions $\{R_{jm}\}_{j=1}^{J_m}$ to targets $\{(x_i, r_{im})\}_{i=1}^n$ via CART squared-error splitting (finding the tree direction best correlated in $\ell_2$ with the negative gradient, maximizing $\text{Gain}_{\text{CART}}(I \to I_L, I_R) = \sum_{i\in I}(r_{im}-\bar{r}_I)^2 - \sum_{c\in\{L,R\}}\sum_{i\in I_c}(r_{im}-\bar{r}_{I_c})^2$).</li>
        <li><strong>Exact Leaf Line Search:</strong> Discard the tree's raw squared-error leaf values and re-solve the optimal scalar step $\gamma_{jm}$ independently inside each leaf $R_{jm}$ under the <em>actual</em> loss $L$:
          $$
          \gamma_{jm} = \arg\min_{\gamma} \sum_{x_i \in R_{jm}} L\left(y_i, F_{m-1}(x_i) + \gamma\right).
          $$
        </li>
        <li><strong>Shrinkage Update:</strong> $F_m(x) = F_{m-1}(x) + \nu \sum_{j=1}^{J_m} \gamma_{jm} \mathbf{1}(x \in R_{jm})$.</li>
      </ul>
    </li>
  </ol>
</div>

<h4>Worked Losses: Pseudo-Residuals &amp; Leaf Values</h4>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Loss $L(y, F)$</th><th>Pseudo-Residual $r_{im}$</th><th>Optimal Leaf Value $\gamma_{jm}$</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Squared Error</strong> $\frac{1}{2}(y - F)^2$</td>
        <td>$y_i - F_{m-1}(x_i)$ (literal residual)</td>
        <td>$\frac{1}{|R_{jm}|}\sum_{i\in R_{jm}} r_{im}$</td>
      </tr>
      <tr>
        <td><strong>Absolute Error ($L_1$ / MAE)</strong> $|y - F|$</td>
        <td>$\operatorname{sign}(y_i - F_{m-1}(x_i)) \in \{+1, -1\}$</td>
        <td>$\operatorname{median}_{i\in R_{jm}}\!\left(y_i - F_{m-1}(x_i)\right)$</td>
      </tr>
      <tr>
        <td><strong>Binary Log-Loss</strong> $\log(1+e^{-yF})$ ($y\in\{\pm 1\}$) or $-yF + \log(1+e^F)$ ($y\in\{0,1\}$)</td>
        <td>$y_i - p_{i,m-1}$ where $p_i = \sigma(F_{m-1}(x_i))$</td>
        <td>No closed form; 1 Newton step gives $\frac{\sum (y_i - p_i)}{\sum p_i(1-p_i)}$</td>
      </tr>
      <tr>
        <td><strong>Huber Loss</strong> (quad for $|e|\le\delta$, linear for $|e|>\delta$)</td>
        <td>$r_i$ if $|y_i-F|\le\delta$, else $\delta\operatorname{sign}(y_i-F)$</td>
        <td>$\tilde{r}_j + \frac{1}{|R_{jm}|}\sum_{i\in R_{jm}} \operatorname{sign}(r_i - \tilde{r}_j)\min(\delta, |r_i-\tilde{r}_j|)$ ($\tilde{r}_j$: median)</td>
      </tr>
    </tbody>
  </table>
</div>
<p>
  Notice the bottleneck in first-order GBDT: for non-quadratic losses like log-loss, the tree structure is chosen purely using first-order gradients $r_{im}$, ignoring local curvature, and the line search must approximate $\gamma_{jm}$ per leaf afterward. Second-order boosting unifies structure scoring and leaf weights into a single closed-form Newton objective.
</p>
`
    },
    {
      id: "xgboost-lightgbm",
      title: "3.3 Second-Order Boosting: XGBoost & LightGBM Internals",
      summary: "Full 2nd-order Taylor derivation, closed-form Newton leaf weights and Split Gain, Weighted Quantile Sketch vs. Histograms, Level-wise vs. Leaf-wise growth, GOSS, and EFB.",
      html: String.raw`
<p>
  XGBoost (Chen &amp; Guestrin, 2016) and LightGBM (Ke et al., 2017) replace first-order gradient projection with a <strong>second-order Taylor approximation</strong> of the regularized objective at iteration $t$. Let a tree $f_t(x) = w_{q(x)}$ map $x$ to leaf index $q(x) \in \{1, \dots, T\}$ with leaf weights $w \in \mathbb{R}^T$ and structural penalty $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$.
</p>

<div class="callout derivation">
  <div class="callout-title">Derivation · Exact Second-Order Objective, Optimal Weights &amp; Split Gain</div>
  <p>Define first and second derivatives at $F^{(t-1)}(x_i)$:
  $$g_i = \partial_{\hat{y}^{(t-1)}} L(y_i, \hat{y}_i^{(t-1)}), \qquad h_i = \partial^2_{\hat{y}^{(t-1)}} L(y_i, \hat{y}_i^{(t-1)}) \ge 0.$$
  Expanding $\mathcal{L}^{(t)} = \sum_{i=1}^n L(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)) + \Omega(f_t)$ to second order and dropping the constant $\sum L(y_i, \hat{y}_i^{(t-1)})$:</p>
  $$
  \tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2\right] + \gamma T + \frac{1}{2}\lambda\sum_{j=1}^T w_j^2.
  $$
  <p>Group instances by leaf $I_j = \{i : q(x_i) = j\}$ and denote $G_j = \sum_{i\in I_j} g_i$ and $H_j = \sum_{i\in I_j} h_i$:</p>
  $$
  \tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^T \left[G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2\right] + \gamma T.
  $$
  <p>Because each leaf quadratic is decoupled and strictly convex (for $H_j + \lambda > 0$), setting $\frac{\partial \tilde{\mathcal{L}}^{(t)}}{\partial w_j} = 0$ yields the <strong>exact Newton leaf weight</strong> and the <strong>optimal structure score</strong>:</p>
  $$
  w_j^* = -\frac{G_j}{H_j + \lambda},
  \qquad
  \tilde{\mathcal{L}}^{(t)}(q) = -\frac{1}{2}\sum_{j=1}^T \frac{G_j^2}{H_j + \lambda} + \gamma T.
  $$
  <p>Splitting a node $I = I_L \cup I_R$ increases $T$ by $1$ and replaces one leaf score with two. Thus the exact <strong>Split Gain</strong> is:</p>
  $$
  \text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma.
  $$
</div>

<p>
  <strong>Why Curvature ($h_i$) Matters:</strong> In logistic loss, $h_i = p_i(1-p_i)$ acts as an adaptive sample weight. Already-confident examples ($p_i \approx 0$ or $1$) have $h_i \approx 0$, whereas uncertain boundary points ($p_i \approx 0.5$) have $h_i = 0.25$. Thus $w_j^* = -\frac{G_j}{H_j+\lambda}$ automatically scales step sizes inversely to local curvature, preventing wild Newton jumps in flat confidence tails while taking calibrated steps at the decision boundary. Furthermore, XGBoost enforces <code>min_child_weight</code> ($H_j \ge c_{\min}$), which bounds the Hessian denominator from below rather than merely counting rows.
</p>

<h4>Systems &amp; Algorithmic Innovations: XGBoost vs. LightGBM</h4>

<div class="diagram-box">
  <svg viewBox="0 0 760 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Level-wise vs Leaf-wise tree growth">
    <style>
      .svg-lbl { font-family: var(--font-sans); font-size: 12px; fill: var(--ink); font-weight: 600; }
      .svg-sub { font-family: var(--font-mono); font-size: 10.5px; fill: var(--ink-muted); }
      .node-act { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.8; }
      .node-leaf { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.6; }
      .edge { stroke: var(--border-strong); stroke-width: 1.6; fill: none; }
    </style>
    <!-- Left: Level-wise -->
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

    <!-- Right: Leaf-wise -->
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
  <div class="diagram-caption">Level-wise growth builds balanced trees (easier regularization via depth), whereas LightGBM's leaf-wise growth chases maximum $\text{Gain}$ across all active leaves—achieving lower loss for fixed leaf count <code>num_leaves</code>, but risking deep overfitted branches on small $n$ unless bounded by <code>max_depth</code> and <code>min_data_in_leaf</code>.</div>
</div>

<ul>
  <li><strong>Exact vs. Quantile Sketch vs. Histogram Binning:</strong> Exact greedy search sorts every feature at every node ($O(n \log n \cdot p)$). XGBoost's <em>Weighted Quantile Sketch</em> proposes candidate split bins weighted by Hessian $h_i$ (putting finer quantiles where curvature/uncertainty is highest). Both XGBoost (<code>tree_method='hist'</code>) and LightGBM discretize continuous features once into $B \le 256$ integer bins upfront, reducing split evaluation to $O(\#\text{bins})$ histogram scans. Moreover, the <strong>Histogram Subtraction Trick</strong> computes the right-child histogram as $H_{\text{parent}} - H_{\text{left}}$, halving memory bandwidth by only building the smaller child's histogram.</li>
  <li><strong>LightGBM GOSS (Gradient-based One-Side Sampling):</strong> Observations with tiny $|g_i|$ are already well-fit. GOSS retains the top $a \times 100\%$ largest-$|g_i|$ rows in full, randomly samples $b \times 100\%$ of the remaining small-gradient rows, and multiplies the sampled small-gradient rows' $(g_i, h_i)$ by $\frac{1-a}{b}$ so the variance-gain estimator remains unbiased without distorting the data distribution.</li>
  <li><strong>LightGBM EFB (Exclusive Feature Bundling):</strong> High-dimensional sparse features (e.g., one-hot bags) rarely take non-zero values simultaneously. EFB treats non-exclusivity as a graph-coloring problem and packs mutually near-exclusive features into single dense integer histograms with disjoint bin offsets, cutting feature scan complexity from $O(p)$ to $O(\#\text{bundles})$.</li>
  <li><strong>Fisher's 1958 Optimal Partitioning for Native Categoricals:</strong> For $K$ unordered categories, exact subset enumeration requires checking $2^{K-1}-1$ bipartitions. By Fisher's (1958) minimum-variance theorem generalized to second-order leaf scores, sorting categories along the 1D regularized statistic $s_c = G_c / (H_c + \lambda)$ (and scanning only the $K-1$ contiguous boundaries) is provably optimal for separable additive quadratic objectives, cutting complexity to $O(K\log K)$. LightGBM applies this over histogram bins with <code>cat_smooth</code>, <code>cat_l2</code>, and <code>min_data_per_group</code> to damp rare-category variance; XGBoost (<code>enable_categorical=True</code> on <code>hist</code>/<code>approx</code>) switches between one-hot splits below <code>max_cat_to_onehot</code> and partition sorting capped by <code>max_cat_threshold</code>.</li>
</ul>

<div class="interactive-lab" data-lab="xgboost-gain"></div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Breiman (2001), <a href="https://link.springer.com/article/10.1023/A:1010933404324" target="_blank" rel="noopener noreferrer">Random Forests</a> (Machine Learning 45)</li>
    <li>Friedman (2001), <a href="https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full" target="_blank" rel="noopener noreferrer">Greedy Function Approximation: A Gradient Boosting Machine</a> (Annals of Statistics)</li>
    <li>Chen &amp; Guestrin (2016), <a href="https://arxiv.org/abs/1603.02754" target="_blank" rel="noopener noreferrer">XGBoost: A Scalable Tree Boosting System</a> (KDD)</li>
    <li>Ke et al. (2017), <a href="https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree" target="_blank" rel="noopener noreferrer">LightGBM: A Highly Efficient Gradient Boosting Decision Tree</a> (NeurIPS)</li>
  </ul>
</div>
`
    }
  ]
});
