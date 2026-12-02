window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "generalization-regularization",
  number: "01",
  title: "Statistical Learning, Generalization & Regularization",
  subtitle: "Bias–variance geometry, Rademacher bounds, double descent, and the exact KKT mechanics of L1 sparsity vs. L2 shrinkage.",
  readingTime: "25 min",
  sections: [
    {
      id: "bias-variance-generalization",
      title: "1.1 Bias–Variance Decomposition, Overfitting & Double Descent",
      summary: "Exact squared-loss bias–variance–noise decomposition, Rademacher generalization bounds, classical vs. modern double descent regimes, rigorous measurement protocols, and implicit/explicit overfitting prevention.",
      html: String.raw`
<p>
  Consider a data-generating distribution $P(X,Y)$ on $\mathcal{X} \times \mathbb{R}$ where $Y = f^*(X) + \varepsilon$, with $\mathbb{E}[\varepsilon \mid X] = 0$ and $\operatorname{Var}(\varepsilon \mid X) = \sigma^2(X)$. Let $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^n \sim P^n$ be an i.i.d. training sample and $\hat{f}_{\mathcal{D}}$ an estimator learned from $\mathcal{D}$. At a fixed test point $x$, expectations over the joint draw $(\mathcal{D}, Y)$ yield the exact frequentist risk decomposition.
</p>

<div class="callout derivation">
  <div class="callout-title">Derivation · Pointwise Bias–Variance–Noise Decomposition</div>
  <p>Let $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$. Insert $\pm f^*(x)$ and $\pm \bar{f}(x)$ inside the squared error:</p>
  $$
  \begin{aligned}
  \mathbb{E}_{\mathcal{D}, Y}\!\left[(Y - \hat{f}_{\mathcal{D}}(x))^2 \mid X=x\right]
  &= \mathbb{E}_{\mathcal{D}, \varepsilon}\!\left[\left((f^*(x) - \hat{f}_{\mathcal{D}}(x)) + \varepsilon\right)^2\right] \\
  &= \mathbb{E}_{\mathcal{D}}\!\left[(f^*(x) - \hat{f}_{\mathcal{D}}(x))^2\right] + \underbrace{2\mathbb{E}_{\mathcal{D},\varepsilon}[\varepsilon(f^*(x)-\hat{f}_{\mathcal{D}}(x))]}_{=0\text{ since }\varepsilon \perp \mathcal{D},\, \mathbb{E}[\varepsilon]=0} + \sigma^2(x) \\
  &= \mathbb{E}_{\mathcal{D}}\!\left[\left((f^*(x) - \bar{f}(x)) + (\bar{f}(x) - \hat{f}_{\mathcal{D}}(x))\right)^2\right] + \sigma^2(x) \\
  &= \underbrace{\left(f^*(x) - \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]\right)^2}_{\operatorname{Bias}^2(\hat{f}(x))} + \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[\left(\hat{f}_{\mathcal{D}}(x) - \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]\right)^2\right]}_{\operatorname{Var}_{\mathcal{D}}(\hat{f}_{\mathcal{D}}(x))} + \underbrace{\sigma^2(x)}_{\text{Irreducible Bayes Risk}}.
  \end{aligned}
  $$
</div>

<p>
  For non-quadratic losses (e.g., cross-entropy or $0\text{–}1$ loss), additive decomposition breaks down cleanly only via Bregman divergences (e.g., KL divergence for exponential families). For a Bregman generator $\phi$, the expected divergence decomposes into a generalized bias term $D_\phi(y^* \,\|\, \bar{f})$ and generalized variance $\mathbb{E}_{\mathcal{D}}[D_\phi(\bar{f} \,\|\, \hat{f}_{\mathcal{D}})]$, where $\bar{f}$ is the dual-expectation (link-space) mean. Under $0\text{–}1$ loss, variance can even <em>reduce</em> error when the biased mean is on the wrong side of the decision boundary (Domingos, 2000).
</p>

<h4>Generalization Bounds: Capacity, Rademacher Complexity &amp; Double Descent</h4>
<p>
  Underfitting corresponds to high approximation error (hypothesis class $\mathcal{H}$ cannot represent $f^*$, yielding large $\operatorname{Bias}^2$); classical overfitting corresponds to high estimation error ($\mathcal{H}$ has excessive capacity relative to $n$, causing $\hat{f}_{\mathcal{D}}$ to fit sample noise $\varepsilon_i$ and inflating $\operatorname{Var}$). Uniform convergence formalizes the worst-case generalization gap $\sup_{h\in\mathcal{H}} |R(h) - \hat{R}_n(h)|$ using empirical Rademacher complexity:
</p>
$$
\hat{\mathfrak{R}}_S(\mathcal{H}) = \mathbb{E}_{\boldsymbol{\sigma}\sim\{\pm 1\}^n}\!\left[\sup_{h\in\mathcal{H}} \frac{1}{n}\sum_{i=1}^n \sigma_i h(x_i)\right],
\qquad R(h) \le \hat{R}_n(h) + 2L\hat{\mathfrak{R}}_S(\mathcal{H}) + 3\sqrt{\frac{\ln(2/\delta)}{2n}},
$$
<p>
  where $L$ is the Lipschitz constant of the loss. For norm-bounded linear predictors $\|w\|_2 \le B$ on inputs $\|x_i\|_2 \le R$, $\hat{\mathfrak{R}}_S \le \frac{BR}{\sqrt{n}}$ — notably <strong>dimension-independent</strong>, explaining why $L_2$-constrained high-dimensional models can generalize even when $p \gg n$.
</p>

<div class="callout insight">
  <div class="callout-title">Modern Regime · Double Descent &amp; Benign Overfitting</div>
  <p>
    The classical U-shaped bias–variance curve breaks down at the <strong>interpolation threshold</strong> ($p \approx n$ effective parameters, where $X^\top X$ or the neural tangent kernel acquires near-zero singular values $\sigma_{\min} \to 0^+$). At $p \approx n$, the unique interpolating solution must amplify label noise by $\sigma_{\min}^{-1}$, spiking variance to $\infty$. Once $p \gg n$ (overparameterized regime), gradient descent / minimum-norm interpolation selects the <em>minimum $\ell_2$-norm interpolator</em> $\hat{\theta} = X^\top(XX^\top)^{-1}y$, distributing noise energy across $p-n$ redundant directions and reducing test variance again (Belkin et al., 2019; Bartlett et al., 2020). Regularization (explicit $\lambda > 0$ or early stopping) suppresses the interpolation spike altogether.
  </p>
</div>

<div class="interactive-lab" data-lab="bias-variance"></div>

<h4>Rigorous Measurement of Overfitting</h4>
<p>
  Comparing raw train vs. validation loss on a random split is insufficient in production ML. Expert diagnostics include:
</p>
<ul>
  <li><strong>Generalization Gap &amp; Calibration Drift:</strong> Track both $\Delta \mathcal{L} = \mathcal{L}_{\text{val}} - \mathcal{L}_{\text{train}}$ and <em>Expected Calibration Error (ECE)</em> / Brier score. Deep networks frequently overfit in <strong>negative log-likelihood (confidence)</strong> long before classification accuracy degrades.</li>
  <li><strong>Learning Curves ($n$-scaling):</strong> Plot train and validation error as a function of sample size $n$. Converging high-error curves indicate irreducible bias (increase capacity/features); a persistent wide gap that narrows slowly indicates high variance (add data or regularize).</li>
  <li><strong>Leakage-Free Validation Topology:</strong> Use <em>GroupKFold</em> for clustered entities (patients, users, scaffolds), <em>Purged/Embargoed Time-Series CV</em> for non-stationary/autocorrelated processes, and <em>Nested CV</em> whenever hyperparameter selection itself risks meta-overfitting on small $n$.</li>
  <li><strong>Effective Degrees of Freedom ($\text{df}$):</strong> For linear smoothers $\hat{y} = Hy$, $\text{df} = \operatorname{tr}(H)$ (e.g., $\sum_i \frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ for Ridge). Stein's Unbiased Risk Estimate (SURE) uses $\operatorname{tr}(\nabla_y \hat{y})$ to estimate test MSE directly from training residuals.</li>
</ul>

<h4>Mechanisms to Prevent Overfitting</h4>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Mechanism</th><th>Mathematical Action</th><th>Variance / Bias Trade-off</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Weight Decay / $L_2$</strong></td>
        <td>Shrinks components along small singular values of $X$ by $\frac{\sigma_i^2}{\sigma_i^2+\lambda}$</td>
        <td>Strongly reduces variance in poorly conditioned directions; small bias on true signal</td>
      </tr>
      <tr>
        <td><strong>Early Stopping</strong></td>
        <td>Gradient flow for $t$ steps acts as spectral filter $1 - e^{-\eta t \sigma_i^2}$, matching Ridge with $\lambda \approx (\eta t)^{-1}$</td>
        <td>Prevents late-stage fitting of small-eigenvalue label noise</td>
      </tr>
      <tr>
        <td><strong>Label Smoothing &amp; Mixup</strong></td>
        <td>Targets $(1-\epsilon)y + \epsilon/K$; convex input-label interpolation $\tilde{x}=\lambda x_i+(1-\lambda)x_j$</td>
        <td>Penalizes logit norm explosion; enforces linear behavior between training manifolds</td>
      </tr>
      <tr>
        <td><strong>Stochastic Depth / Dropout</strong></td>
        <td>Randomly zeroes activations or residual blocks with rate $p$</td>
        <td>Approx. adaptive $L_2$ regularization on Fisher/diagonal Hessian; prevents co-adaptation</td>
      </tr>
      <tr>
        <td><strong>Inductive Bias &amp; Data Aug</strong></td>
        <td>Constrains $\mathcal{H}$ to symmetry group $G$ (e.g., CNN translation, $SE(3)$ equivariance)</td>
        <td>Reduces effective capacity without harming true $G$-invariant target $f^*$</td>
      </tr>
    </tbody>
  </table>
</div>
`
    },
    {
      id: "l1-l2-regularization",
      title: "1.2 L1 vs. L2 Regularization: KKT Proof of Sparsity & Shrinkage",
      summary: "Lagrangian duality, SVD spectral filtering in Ridge, the four-level proof of why L1 yields exact zeros while L2 only shrinks, and Elastic Net under collinearity.",
      html: String.raw`
<p>
  Regularized empirical risk minimization adds a norm penalty to the unregularized loss $\mathcal{L}(\theta)$. By convex duality (Slater's condition holds for any $t > 0$), the penalized Lagrangian problem and the norm-constrained problem define identical solution paths:
</p>
$$
\min_{\theta \in \mathbb{R}^p} \; \mathcal{L}(\theta) + \lambda \|\theta\|_q^q
\quad \Longleftrightarrow \quad
\min_{\theta \in \mathbb{R}^p} \; \mathcal{L}(\theta) \quad \text{s.t.} \quad \|\theta\|_q \le t(\lambda).
$$
<p>
  In linear regression $\mathcal{L}(\theta) = \frac{1}{2}\|y - X\theta\|_2^2$, <strong>Ridge ($L_2$)</strong> sets $q=2$ (squared $\ell_2$ norm $\frac{\lambda}{2}\|\theta\|_2^2$) while <strong>Lasso ($L_1$)</strong> sets $q=1$ ($\lambda\|\theta\|_1$). Despite superficial similarity, their geometric and optimization behaviors are fundamentally distinct.
</p>

<h4>Ridge Regression ($L_2$): Closed Form &amp; Spectral Shrinkage</h4>
<p>
  Setting $\nabla_\theta \left(\frac{1}{2}\|y - X\theta\|_2^2 + \frac{\lambda}{2}\|\theta\|_2^2\right) = 0$ gives $(X^\top X + \lambda I)\hat{\theta}_{\text{ridge}} = X^\top y$. Note that $X^\top X + \lambda I \succ 0$ for all $\lambda > 0$, making Ridge strictly convex and invertible even when $p > n$ or $X$ is rank-deficient. Writing the thin SVD $X = U \Sigma V^\top$ with singular values $\sigma_1 \ge \dots \ge \sigma_r > 0$:
</p>
$$
\hat{\theta}_{\text{ridge}} = V (\Sigma^2 + \lambda I)^{-1} \Sigma U^\top y = \sum_{j=1}^r v_j \frac{\sigma_j}{\sigma_j^2 + \lambda} u_j^\top y,
\qquad
\hat{y}_{\text{ridge}} = \sum_{j=1}^r \underbrace{\frac{\sigma_j^2}{\sigma_j^2 + \lambda}}_{\text{shrinkage factor } \in (0,1)} u_j (u_j^\top y).
$$
<p>
  Low-variance principal directions ($\sigma_j \ll \sqrt{\lambda}$) are heavily damped, whereas high-variance directions ($\sigma_j \gg \sqrt{\lambda}$) are nearly untouched. Because $\frac{\sigma_j^2}{\sigma_j^2 + \lambda} > 0$ strictly, <strong>Ridge never sets any coordinate identically to zero</strong> (except measure-zero accidents where $X_j^\top y = 0$ orthogonally).
</p>

<h4>Four Rigorous Proofs: Why $L_1$ Selects Features While $L_2$ Only Regularizes</h4>

<div class="callout theorem">
  <div class="callout-title">1 · Subdifferential KKT &amp; Soft-Thresholding vs. Proportional Scaling</div>
  <p>Consider orthogonal design $X^\top X = nI$ (or a single coordinate step with residual correlation $z_j = \frac{1}{n}X_j^\top y$). Since $\|\theta\|_1$ is non-differentiable at $\theta_j = 0$, the subdifferential is $\partial |\theta_j| = \{\operatorname{sign}(\theta_j)\}$ for $\theta_j \neq 0$ and the closed interval $[-1, 1]$ at $\theta_j = 0$. The KKT stationarity condition $0 \in \nabla_{\theta_j}\mathcal{L}(\theta) + \lambda\,\partial|\theta_j|$ requires:</p>
  $$
  -(z_j - \hat{\theta}_j) + \lambda s_j = 0, \qquad s_j \in \partial |\hat{\theta}_j|.
  $$
  <ul>
    <li>If $|z_j| \le \lambda$, setting $\hat{\theta}_j = 0$ and $s_j = z_j/\lambda \in [-1, 1]$ satisfies KKT <strong>exactly</strong>.</li>
    <li>If $|z_j| > \lambda$, $\hat{\theta}_j = \operatorname{sign}(z_j)(|z_j| - \lambda)$ (<strong>Soft-Thresholding</strong>).</li>
  </ul>
  <p>By contrast, Ridge KKT gives $-(z_j - \hat{\theta}_j) + \lambda\hat{\theta}_j = 0 \implies \hat{\theta}_j^{\text{ridge}} = \frac{z_j}{1 + \lambda}$, which vanishes <em>only</em> when $z_j = 0$.</p>
</div>

<p>
  <strong>2 · Polytope Geometry &amp; Normal Cones:</strong> In the constrained view, level sets of $\mathcal{L}(\theta)$ are ellipsoids centered at $\hat{\theta}_{\text{OLS}}$ expanding until they kiss the feasible ball $\{\theta : \|\theta\|_q \le t\}$. The $\ell_2$ ball is a smooth sphere whose normal vector at every boundary point is unique ($\propto \theta$), so tangency occurs almost surely off the coordinate axes. The $\ell_1$ ball is a cross-polytope (diamond in 2D, octahedron in 3D) with sharp vertices and edges lying on coordinate subspaces. At a vertex like $(t, 0)$, the <em>normal cone</em> spans an entire solid angle of slopes $[-1, 1]$ rather than a single ray, capturing expanding loss ellipsoids with strictly positive probability and locking $\hat{\theta}_2 = 0$.
</p>

<p>
  <strong>3 · Gradient Magnitude Near Zero:</strong> Near $\theta_j \to 0$, the $L_2$ penalty gradient $2\lambda\theta_j \to 0$, meaning the regularizer exerts vanishing restorative force on tiny irrelevant weights—the data gradient $\nabla_{\theta_j}\mathcal{L}$ always wins near zero, leaving dense small weights. The $L_1$ subgradient $\lambda \operatorname{sign}(\theta_j)$ maintains a <strong>constant restoring force of magnitude $\lambda$</strong> all the way down to $0$, snapping any coefficient whose marginal correlation $|X_j^\top r| / n \le \lambda$ straight to zero.
</p>

<p>
  <strong>4 · Bayesian MAP Equivalence:</strong> Minimizing $\mathcal{L}(\theta) + \lambda\|\theta\|_q^q$ equals Maximum A Posteriori estimation $\arg\max_\theta [\log p(\mathcal{D}\mid\theta) + \log p(\theta)]$. $L_2$ imposes a Gaussian prior $\theta_j \sim \mathcal{N}(0, \tau^2)$, whose density is flat at $0$; $L_1$ imposes a Laplace prior $p(\theta_j) = \frac{1}{2b}\exp(-|\theta_j|/b)$, which has a non-differentiable cusp at $0$ concentrating probability mass on sparse modes (though note: samples from the Laplace <em>posterior</em> are not sparse; sparsity is strictly a property of the MAP point estimate).
</p>

<div class="interactive-lab" data-lab="l1-l2"></div>

<h4>Limitations of Pure $L_1$ &amp; The Elastic Net Solution</h4>
<div class="callout pitfall">
  <div class="callout-title">Pitfall · Collinearity &amp; the $p &gt; n$ Saturation Bound</div>
  <p>
    Pure Lasso fails in two critical regimes: (1) when $p > n$, Lasso can select <strong>at most $n$</strong> non-zero variables because the dual polytope has rank $\le n$; (2) when features are strongly correlated ($x_1 \approx x_2$), Lasso exhibits arbitrary selection instability—picking one and zeroing the other—whereas $L_2$ splits weight evenly ($\frac{1}{2}, \frac{1}{2}$), reducing variance.
  </p>
</div>
<p>
  <strong>Elastic Net</strong> (Zou &amp; Hastie, 2005) combines both penalties: $\lambda_1 \|\theta\|_1 + \frac{\lambda_2}{2}\|\theta\|_2^2$. Adding the strictly convex quadratic term restores uniqueness, removes the $n$-variable cap, and produces a <em>grouping effect</em> where correlated predictive features enter or leave the active set together while retaining exact sparsity on irrelevant features. In deep networks, $L_1$ is rarely used during standard SGD/AdamW training because mini-batch gradient noise prevents weights from settling cleanly at zero without specialized proximal updates (e.g., ISTA/FISTA) or structured group-lasso pruning ($\ell_{2,1}$ mixed norms).
</p>
`
    }
  ]
});
