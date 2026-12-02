window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "statistics-ab-testing",
  number: "02",
  title: "Statistical Inference, Hypothesis Testing & A/B Testing",
  subtitle: "Exact frequentist definitions, the 5% in 2σ / 95% confidence, base-rate false positive risk, potential outcomes, and production A/B failure modes.",
  readingTime: "24 min",
  sections: [
    {
      id: "hypothesis-testing-pvalue",
      title: "2.1 Hypothesis Testing, Exact p-Values & What the 5% in 2σ / 95% Confidence Means",
      summary: "Measure-theoretic p-value definition, why p != P(H0|data), exact distinction between z=1.96 (95%) and 2σ (95.45%), two-tailed Type I error allocation, and CI-test duality.",
      html: String.raw`
<p>
  Let $X_1, \dots, X_n \sim P_\theta$ and test a null hypothesis $H_0: \theta \in \Theta_0$ against an alternative $H_1: \theta \in \Theta_1$ using a test statistic $T(X)$ whose larger values indicate stronger departure from $H_0$. Every confusion in applied statistics stems from conflating conditional probabilities over <em>sampling realizations</em> given $\theta$ with posterior probabilities over $\theta$ given data.
</p>

<div class="callout theorem">
  <div class="callout-title">Definition · Exact Frequentist p-Value</div>
  <p>Given an observed realization $x_{\text{obs}}$ with $t_{\text{obs}} = T(x_{\text{obs}})$, the $p$-value is the supremum over the null parameter space of the probability of observing a statistic at least as extreme as $t_{\text{obs}}$ under repeated sampling:</p>
  $$
  p(x_{\text{obs}}) = \sup_{\theta \in \Theta_0} \mathbb{P}_\theta\!\left(T(X) \ge t_{\text{obs}}\right).
  $$
  <p>Under a continuous simple null $H_0: \theta = \theta_0$, by the probability integral transform, $p(X)$ is an exact $\operatorname{Uniform}(0, 1)$ random variable: $\mathbb{P}_{H_0}(p(X) \le \alpha) = \alpha$ for every $\alpha \in [0, 1]$.</p>
</div>

<h4>What Does the 5% in "$2\sigma$ / 95% Confidence" Actually Represent?</h4>
<p>
  First, separate a common numerical approximation from the exact quantile. For $Z \sim \mathcal{N}(0,1)$:
</p>
<ul>
  <li>$\mathbb{P}(|Z| \le 1.95996) = 0.9500$, so the exact two-sided 95% threshold is $z_{0.975} \approx 1.96$, leaving <strong>5% outside</strong> ($2.5\%$ in the upper tail $Z > 1.96$ and $2.5\%$ in the lower tail $Z < -1.96$).</li>
  <li>$\mathbb{P}(|Z| \le 2.00) \approx 0.9545$, leaving $4.55\%$ outside ($2.275\%$ per tail). In engineering shorthand, "$2\sigma$" is routinely used as a convenient approximation for $1.96\sigma$ and $95\%$ confidence.</li>
</ul>
<p>
  Crucially, what is that 5%? It is <strong>NOT</strong> "a 5% probability that $H_0$ is true," nor "a 5% probability that the true parameter lies outside this specific realized interval $[L(x_{\text{obs}}), U(x_{\text{obs}})]$." Once $x_{\text{obs}}$ is observed, the true parameter $\theta$ is fixed (non-random), so $\theta \in [L, U]$ is deterministically either $0$ or $1$. Instead, the 5% represents two dual frequentist guarantees <em>over the sampling procedure</em> before data is drawn:
</p>
<ol>
  <li><strong>Type I Error Rate ($\alpha = 0.05$):</strong> If $H_0$ is true, the rejection rule $|Z| > 1.96$ will falsely reject $H_0$ in $5\%$ of independent repeated experiments ($2.5\%$ false positive upward, $2.5\%$ false positive downward).</li>
  <li><strong>Non-Coverage Probability ($1 - \text{confidence level} = 0.05$):</strong> The random interval estimator $[L(X), U(X)] = [\hat{\theta}(X) - 1.96\,\text{SE}, \; \hat{\theta}(X) + 1.96\,\text{SE}]$ satisfies $\mathbb{P}_\theta(\theta \in [L(X), U(X)]) = 0.95$. In $5\%$ of repeated experiments, the random interval fails to bracket $\theta$.</li>
</ol>
<p>
  <strong>CI–Hypothesis Test Duality:</strong> A $100(1-\alpha)\%$ two-sided confidence interval is the exact inversion of a level-$\alpha$ two-sided test: $C(X) = \{\theta_0 : p(X; H_0:\theta=\theta_0) > \alpha\}$. Consequently, $\theta_0 \notin C(X) \iff p \le \alpha$.
</p>

<h4>Why $p = 0.05$ Does NOT Mean a 5% False Discovery Risk</h4>
<div class="callout derivation">
  <div class="callout-title">Derivation · Positive Predictive Value &amp; False Positive Risk (Bayes' Theorem)</div>
  <p>Suppose a research team tests hypotheses where prior probability that $H_0$ is true is $\pi_0 = \mathbb{P}(H_0)$ (so $1 - \pi_0 = \mathbb{P}(H_1)$), at significance level $\alpha$ and statistical power $1 - \beta = \mathbb{P}(\text{reject } H_0 \mid H_1)$. The <strong>False Positive Risk (FPR / FPRP)</strong> given a statistically significant finding is:</p>
  $$
  \mathbb{P}(H_0 \mid \text{reject } H_0) = \frac{\alpha \pi_0}{\alpha \pi_0 + (1-\beta)(1-\pi_0)}.
  $$
  <p><strong>Numerical Reality Check:</strong> In product experimentation where only $1-\pi_0 = 20\%$ of ideas truly have an effect, tested at $\alpha = 0.05$ and $80\%$ power ($1-\beta = 0.80$):</p>
  $$
  \mathbb{P}(H_0 \mid p \le 0.05) = \frac{0.05 \times 0.80}{0.05 \times 0.80 + 0.80 \times 0.20} = \frac{0.04}{0.20} = \mathbf{20\%}!
  $$
  <p>Under exploratory screening with $\pi_0 = 0.90$ and underpowered $1-\beta = 0.50$, a "significant" $p \le 0.05$ result has a <strong>$47.4\%$ chance of being a false positive</strong>. If we condition on the exact boundary $p \approx 0.05$ rather than $p \le 0.05$ (using likelihood ratios $f_{H_0}(z)/f_{H_1}(z)$), the false positive risk is even higher.</p>
</div>

<div class="interactive-lab" data-lab="hypothesis-power"></div>
`
    },
    {
      id: "ab-testing-preconditions",
      title: "2.2 A/B Testing: Causal Identification, Power & Preconditions for Validity",
      summary: "Neyman–Rubin potential outcomes, MDE/sample-size derivation, SUTVA/interference, SRM diagnostics, Delta method for ratio metrics, sequential peeking (mSPRT), BH FDR, and CUPED variance reduction.",
      html: String.raw`
<p>
  An online A/B test is a randomized controlled trial (RCT) framed via the <strong>Neyman–Rubin Potential Outcomes</strong> model. Each unit $i$ has potential outcomes $(Y_i(0), Y_i(1))$ under control ($W_i = 0$) and treatment ($W_i = 1$), with individual treatment effect $\tau_i = Y_i(1) - Y_i(0)$. Only $Y_i^{\text{obs}} = W_i Y_i(1) + (1-W_i) Y_i(0)$ is observed. Randomization ensures <em>ignorability</em> $(Y_i(0), Y_i(1)) \perp W_i$, so the difference-in-means estimator $\hat{\tau} = \bar{Y}_1 - \bar{Y}_0$ unbiasedly identifies the Average Treatment Effect $\text{ATE} = \mathbb{E}[Y(1) - Y(0)]$.
</p>
<p>
  Testing $H_0: \text{ATE} = 0$ maps directly to Section 2.1 via Welch's two-sample $t$-test (or asymptotic $z$-test):
  $$
  Z = \frac{\bar{Y}_1 - \bar{Y}_0}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_0^2}{n_0}}} \xrightarrow{d} \mathcal{N}(0, 1) \text{ under } H_0.
  $$
  To detect a Minimum Detectable Effect (MDE) $\Delta$ with two-sided error $\alpha$ and power $1-\beta$ at equal allocation ($n_1=n_0=n$ and pooled variance $\sigma^2$):
  $$
  \frac{\Delta}{\sqrt{2\sigma^2 / n}} \ge z_{1-\alpha/2} + z_{1-\beta}
  \quad \Longrightarrow \quad
  n \approx \frac{2(z_{1-\alpha/2} + z_{1-\beta})^2 \sigma^2}{\Delta^2}.
  $$
  For $\alpha = 0.05$ ($1.96$) and $80\%$ power ($z_{0.8} = 0.84$), $2(1.96+0.84)^2 \approx 15.68 \approx 16$, yielding the classic rule of thumb $n_{\text{per arm}} \approx 16 \sigma^2 / \Delta^2$. Notice the quadratic penalty: halving the MDE quadruples required traffic.
</p>

<h4>Preconditions for a Valid &amp; Successful A/B Test</h4>
<ol>
  <li>
    <strong>SUTVA (Stable Unit Treatment Value Assumption) &amp; Network Interference:</strong> Unit $i$'s outcome must depend <em>only</em> on its own assignment $W_i$, not on peers' assignments ($W_{-i}$). In two-sided marketplaces (ridesharing, ads auctions, social feeds), cannibalization or shared inventory violates SUTVA and biases $\hat{\tau}$ (spillover bias). <em>Remedies:</em> Graph-cluster randomization, ego-cluster randomization, or time-based <strong>Switchback experiments</strong> with washout periods.
  </li>
  <li>
    <strong>Randomization Integrity &amp; Sample Ratio Mismatch (SRM):</strong> If planned split is $p_0 : (1-p_0)$ (e.g., 50/50) and observed counts are $(N_0, N_1)$, run Pearson's $\chi^2$ goodness-of-fit test:
    $$
    \chi^2 = \frac{(N_0 - N p_0)^2}{N p_0} + \frac{(N_1 - N(1-p_0))^2}{N(1-p_0)} \sim \chi_1^2.
    $$
    An SRM flag ($p_{\text{SRM}} < 10^{-3}$ or $10^{-4}$) invalidates causal inference immediately—it indicates bot filtering differential, redirect latency drops, or trigger-logging bugs (post-treatment selection bias).
  </li>
  <li>
    <strong>Unit of Randomization vs. Unit of Analysis (Delta Method):</strong> Randomizing by <em>user</em> while computing <em>per-pageview</em> CTR violates i.i.d. observations across pageviews because clicks by the same user are positively correlated. You must treat each user $i$ as one observation $(C_i, V_i)$ and compute the variance of the ratio $\hat{R} = \bar{C}/\bar{V}$ via the <strong>Delta Method</strong>:
    $$
    \operatorname{Var}\!\left(\frac{\bar{C}}{\bar{V}}\right) \approx \frac{1}{n\,\mu_V^2}\left(\sigma_C^2 - 2R\,\operatorname{Cov}(C, V) + R^2\sigma_V^2\right), \quad R = \frac{\mu_C}{\mu_V}.
    $$
  </li>
  <li>
    <strong>No Uncorrected Peeking (Optional Stopping):</strong> Monitoring a fixed-horizon $p$-value daily and stopping as soon as $p < 0.05$ inflates the true Type I error from $5\%$ to $25\text{–}40\%$ (an uncontrolled random-walk boundary crossing). <em>Remedies:</em> Pre-commit to sample size $n$, use <strong>Group Sequential Testing</strong> (alpha-spending functions like O'Brien–Fleming), or use <strong>Always-Valid $p$-values (mSPRT / Confidence Sequences)</strong> based on mixture martingales.
  </li>
  <li>
    <strong>Multiple Testing Control:</strong> Testing $m$ metrics or $k$ variants at $\alpha=0.05$ gives $1-(1-0.05)^m$ family-wise false positives. Use Holm–Bonferroni for strict FWER control on primary guardrails, or <strong>Benjamini–Hochberg (BH)</strong> to control False Discovery Rate (FDR) across exploratory segments.
  </li>
  <li>
    <strong>Stationarity, Novelty/Primacy Effects &amp; Simpson's Paradox:</strong> Run tests over full weekly cycles ($\ge 7\text{–}14$ days) to span weekday/weekend periodicity and separate transient novelty spikes from steady-state ATE. Never pool heterogeneous traffic proportions across days/geos with uneven splits (Simpson's paradox: compute strata-weighted ATE rather than naive pooled ratios).
  </li>
</ol>

<div class="callout derivation">
  <div class="callout-title">Variance Reduction · CUPED (Controlled-experiment Using Pre-Experiment Data)</div>
  <p>Let $X_i$ be a pre-experiment covariate (e.g., user's metric value in the 14 days prior to randomization), so $\mathbb{E}[X_i \mid W_i=1] = \mathbb{E}[X_i \mid W_i=0] = \mu_X$. Define the adjusted outcome:</p>
  $$
  Y_i^{\text{CUPED}} = Y_i - \theta(X_i - \mu_X).
  $$
  <p>Because $\mathbb{E}[X_i - \mu_X] = 0$ identically across both arms, $\mathbb{E}[Y_i^{\text{CUPED}}(1) - Y_i^{\text{CUPED}}(0)] = \text{ATE}$ remains <strong>strictly unbiased</strong> for any $\theta$. Minimizing $\operatorname{Var}(Y_i - \theta X_i) = \sigma_Y^2 + \theta^2\sigma_X^2 - 2\theta\operatorname{Cov}(Y,X)$ gives the optimal OLS slope $\theta^* = \frac{\operatorname{Cov}(Y, X)}{\operatorname{Var}(X)}$, yielding variance:</p>
  $$
  \operatorname{Var}(Y_i^{\text{CUPED}}) = \sigma_Y^2 (1 - \rho_{XY}^2).
  $$
  <p>If pre-period and experiment-period user engagement correlate at $\rho = 0.7$, CUPED cuts variance by $49\%$—effectively <strong>doubling sample size for free</strong>. In ML-augmented experimentation (CUPAC / ML-rate), $X_i$ is replaced by a cross-fitted ML prediction $\hat{f}(X_{i,\text{pre}})$.</p>
</div>
`
    },
    {
      id: "classification-metrics-roc-pr",
      title: "2.3 Classification Metrics, ROC-AUC & Precision–Recall Theory",
      summary: "Confusion matrix error decomposition, Mann-Whitney U equivalence of ROC-AUC, Neyman-Pearson optimality of likelihood-ratio ranking, PR-AUC prevalence dependence, and proper scoring rules.",
      html: String.raw`
<p>
  Let a scoring classifier $s: \mathcal{X} \to \mathbb{R}$ induce conditional score densities $f_+(t)$ on $Y=1$ (prevalence $\pi = \mathbb{P}(Y=1)$) and $f_-(t)$ on $Y=0$ ($1-\pi$). Thresholding $\hat{Y}_\tau = \mathbf{1}(s(X) \ge \tau)$ defines $\operatorname{TPR}(\tau) = 1 - F_+(\tau)$ and $\operatorname{FPR}(\tau) = 1 - F_-(\tau)$.
</p>
<div class="callout theorem">
  <div class="callout-title">Theorem · Mann–Whitney U Equivalence &amp; Neyman–Pearson ROC Optimality</div>
  <p>Substituting $u = \operatorname{FPR}(\tau)$ with $du = -f_-(\tau)\,d\tau$ gives the exact probabilistic meaning of ROC-AUC:</p>
  $$
  \operatorname{ROC-AUC} = \int_0^1 \operatorname{TPR}(\operatorname{FPR}^{-1}(u))\,du
  = \int_{-\infty}^{\infty} \left(1 - F_+(\tau)\right) f_-(\tau)\,d\tau
  = \mathbb{P}\!\left(s(X^+) &gt; s(X^-)\right),
  $$
  <p>which equals the normalized Mann–Whitney $U$ rank statistic. Moreover, by the Neyman–Pearson Lemma, the optimal ROC frontier dominating all other classifiers at every fixed FPR ranks strictly by the likelihood ratio $s^*(x) = \frac{p(x \mid Y=1)}{p(x \mid Y=0)}$ (or any monotone transform of the calibrated posterior $\mathbb{P}(Y=1 \mid x)$).</p>
</div>

<h4>Precision–Recall Curve Prevalence Dependence &amp; Proper Scoring Rules</h4>
<p>
  Using Bayes' rule, Precision at threshold $\tau$ links directly to $\operatorname{TPR}$, $\operatorname{FPR}$, and positive prevalence $\pi$:
  $$
  \operatorname{Precision}(\tau) = \frac{\pi \operatorname{TPR}(\tau)}{\pi \operatorname{TPR}(\tau) + (1-\pi)\operatorname{FPR}(\tau)}.
  $$
  Differentiating shows that whenever $\pi \ll 1$, small changes in $\operatorname{FPR}$ dominate the denominator $\frac{1-\pi}{\pi}\operatorname{FPR}$, explaining why PR-AUC ($\int_0^1 \operatorname{Precision}(r)\,dr$) separates models cleanly in heavy-imbalance regimes where ROC curves saturate near $(0, 1)$. Note that <em>linear interpolation</em> between distant PR points is optimistically biased (Davis &amp; Goadrich, 2006); use step-wise <strong>Average Precision</strong> $\text{AP} = \sum_k (R_k - R_{k-1}) P_k$. Finally, because both ROC-AUC and PR-AUC are purely rank-based and ignore calibration, pair them with strictly proper scoring rules (Log-Loss or Brier Score) whenever predicted probabilities drive downstream expected-value decisions.
</p>

<div class="interactive-lab" data-lab="roc-pr"></div>
`
    }
  ]
});
