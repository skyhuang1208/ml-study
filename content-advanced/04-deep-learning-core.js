window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "deep-learning-core",
  number: "04",
  title: "Deep Learning Mechanics: Architectures, Normalization, Activations & Optimizers",
  subtitle: "BPTT Jacobian spectra, residual identity highways, why BatchNorm fails on sequences, SwiGLU, and AdamW vs. Muon.",
  readingTime: "34 min",
  sections: [
    {
      id: "cnn-rnn-lstm",
      title: "4.1 CNN, RNN & LSTM: Inductive Biases and Gradient Dynamics",
      summary: "CNN weight sharing, translation equivariance, depthwise separable convolutions, RNN BPTT Jacobian product proof, and LSTM additive Constant Error Carousel.",
      html: String.raw`
<p>
  Classical neural architectures encode structural inductive biases about data geometry before scaling to general attention:
</p>
<ul>
  <li><strong>Convolutional Neural Networks (CNNs):</strong> Enforce <em>locality</em> and <em>shift/translation equivariance</em> ($T_\delta(K * x) = K * T_\delta(x)$) via weight sharing across spatial coordinates. A 2D convolution with kernel $k \times k$, $C_{\text{in}}$ inputs, and $C_{\text{out}}$ outputs requires $k^2 C_{\text{in}} C_{\text{out}}$ parameters; <strong>depthwise separable convolutions</strong> (MobileNet/ConvNeXt) factor this into spatial $k\times k$ per-channel filtering plus $1\times 1$ pointwise mixing ($k^2 C_{\text{in}} + C_{\text{in}} C_{\text{out}}$). <strong>Dilated (atrous) convolutions</strong> expand the receptive field exponentially $O(2^L)$ without losing spatial resolution.</li>
  <li><strong>Recurrent Neural Networks (RNNs):</strong> Maintain hidden state $h_t = \phi(W_{hh} h_{t-1} + W_{xh} x_t + b)$, sharing parameters across time $t$.</li>
</ul>

<div class="callout derivation">
  <div class="callout-title">Derivation · Vanishing &amp; Exploding Gradients in BPTT</div>
  <p>By Backpropagation Through Time (BPTT), the gradient of a step-$T$ loss $\mathcal{L}_T$ with respect to state $h_t$ multiplies $T - t$ step Jacobians:</p>
  $$
  \frac{\partial \mathcal{L}_T}{\partial h_t} = \frac{\partial \mathcal{L}_T}{\partial h_T} \prod_{k=t+1}^{T} \frac{\partial h_k}{\partial h_{k-1}},
  \qquad
  \frac{\partial h_k}{\partial h_{k-1}} = \operatorname{diag}(\phi'(z_k)) W_{hh}^\top.
  $$
  <p>Let $\gamma = \sup_z |\phi'(z)|$ (for $\tanh$, $\gamma=1$; for $\sigma$, $\gamma = 1/4$) and $\rho(W_{hh})$ be the spectral radius (largest singular value $\|W_{hh}\|_2$ governs worst-case norm growth). Then:</p>
  $$
  \left\|\prod_{k=t+1}^T \frac{\partial h_k}{\partial h_{k-1}}\right\|_2 \le \left(\gamma \|W_{hh}\|_2\right)^{T-t}.
  $$
  <p>If $\gamma \|W_{hh}\|_2 < 1$, long-range gradients decay exponentially to zero (<strong>vanishing</strong>, making $W_{hh}$ learn only short-range correlations); if $> 1$, gradients explode exponentially (mitigated crudely by gradient norm clipping, which shrinks step size but cannot restore directional signal from distant steps).</p>
</div>

<h4>LSTM: The Additive Constant Error Carousel</h4>
<p>
  Long Short-Term Memory (Hochreiter &amp; Schmidhuber, 1997) solves vanishing gradients by introducing a dedicated <strong>additive cell state</strong> $c_t$ gated elementwise:
  $$
  \begin{aligned}
  f_t &= \sigma(W_f[h_{t-1}, x_t] + b_f), &
  i_t &= \sigma(W_i[h_{t-1}, x_t] + b_i), &
  o_t &= \sigma(W_o[h_{t-1}, x_t] + b_o), \\
  \tilde{c}_t &= \tanh(W_c[h_{t-1}, x_t] + b_c), &
  c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, &
  h_t &= o_t \odot \tanh(c_t).
  \end{aligned}
  $$
  Unlike the vanilla RNN's repeated dense matrix multiplication $W_{hh}$, the cell-state Jacobian is $\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t) + (\text{gate feedback terms})$. When the forget gate $f_t \approx \mathbf{1}$ (initialized via positive forget-gate bias $b_f = 1$), gradients flow nearly unimpeded across hundreds of steps along the additive highway. GRU merges $(c_t, h_t)$ with update/reset gates for fewer parameters. Today, sequential recurrence has evolved into <strong>Structured State Space Models (S4 / Mamba-2)</strong>, which achieve $O(L)$ linear-time inference via hardware-aware parallel associative scans while retaining long-context memory.
</p>
`
    },
    {
      id: "skip-connections",
      title: "4.2 Skip Connections (Residuals): Purpose & Gradient Vanishing vs. Exploding",
      summary: "The degradation problem (higher training error), additive Jacobian identity I + dF/dx, variance growth O(L) nuance, and Pre-LN vs. Post-LN Transformer highways.",
      html: String.raw`
<p>
  <strong>Original Purpose — The Degradation Problem:</strong> Before ResNet (He et al., 2015), deep plain networks equipped with Batch Normalization <em>already</em> avoided classical sigmoid gradient vanishing, yet adding layers (e.g., 56-layer vs. 20-layer CIFAR-10 ConvNet) caused <strong>higher training error</strong>, not overfitting. Optimization got stuck because initializing/learning an identity mapping $H(x) = x$ through stacked nonlinearities + BN is poorly conditioned. Reformulating the layer to learn a residual perturbation $H(x) = x + \mathcal{F}(x; W)$ makes identity trivial ($W \to 0$).
</p>

<div class="callout derivation">
  <div class="callout-title">Gradient Analysis · Vanishing vs. Exploding Under Residuals</div>
  <p>Unrolling $x_{l+1} = x_l + \mathcal{F}(x_l)$ from layer $l$ to $L$ yields $x_L = x_l + \sum_{i=l}^{L-1} \mathcal{F}(x_i)$. Differentiating $\mathcal{L}$ w.r.t. $x_l$ gives:</p>
  $$
  \frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left(I + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} \mathcal{F}(x_i)\right).
  $$
  <ul>
    <li><strong>Vanishing Gradients (Solved):</strong> Unlike a plain product $\prod_{i=l}^{L-1} J_i$ whose eigenvalues shrink exponentially as $\lambda^L \to 0$, the additive $I$ guarantees a direct unattenuated gradient path from the loss to any early layer $l$, barring adversarial exact cancellation $-I$.</li>
    <li><strong>Exploding Gradients / Activations (Nuance!):</strong> Skip connections alone do <em>not</em> automatically prevent forward variance explosion! If each residual branch adds independent unit-variance output ($\operatorname{Var}(\mathcal{F}(x_l)) \approx 1$), then $\operatorname{Var}(x_L) = \operatorname{Var}(x_0) + \sum_{l=0}^{L-1} \operatorname{Var}(\mathcal{F}(x_l)) = O(L)$, causing activations and gradients to grow with depth unless bounded by Normalization (Post-LN vs. Pre-LN) or residual branch scaling ($\frac{1}{\sqrt{2L}}$ in GPT-2/DeepNet).</li>
  </ul>
</div>

<div class="diagram-box">
  <svg viewBox="0 0 760 215" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Post-LN vs Pre-LN residual gradient highway">
    <style>
      .p-box { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.5; rx: 7; }
      .p-ln { fill: var(--amber-soft); stroke: var(--amber); stroke-width: 1.5; rx: 7; }
      .p-fn { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.5; rx: 7; }
      .p-txt { font-family: var(--font-mono); font-size: 11px; fill: var(--ink); }
      .p-hd { font-family: var(--font-sans); font-size: 12.5px; font-weight: 700; fill: var(--ink); }
      .p-line { stroke: var(--ink-muted); stroke-width: 1.8; fill: none; }
      .p-hi { stroke: var(--teal); stroke-width: 2.6; fill: none; }
    </style>
    <!-- Post-LN -->
    <text x="180" y="22" text-anchor="middle" class="p-hd">Post-LN (Original Transformer 2017)</text>
    <text x="180" y="38" text-anchor="middle" class="p-txt">Norm sits ON the residual spine (needs warmup)</text>
    <line x1="180" y1="54" x2="180" y2="85" class="p-line"/>
    <path d="M 180 65 L 270 65 L 270 142 L 194 142" class="p-line"/>
    <rect x="115" y="85" width="130" height="32" class="p-fn"/><text x="180" y="105" text-anchor="middle" class="p-txt">Attn / FFN(x)</text>
    <line x1="180" y1="117" x2="180" y2="132" class="p-line"/>
    <circle cx="180" cy="142" r="11" class="p-box"/><text x="180" y="146" text-anchor="middle" class="p-txt">+</text>
    <line x1="180" y1="153" x2="180" y2="168" class="p-line"/>
    <rect x="115" y="168" width="130" height="30" class="p-ln"/><text x="180" y="187" text-anchor="middle" class="p-txt">LayerNorm</text>

    <line x1="380" y1="15" x2="380" y2="205" stroke="var(--border)" stroke-dasharray="4 4"/>

    <!-- Pre-LN -->
    <text x="570" y="22" text-anchor="middle" class="p-hd">Pre-LN (Modern LLMs: Llama / Gemma / Qwen)</text>
    <text x="570" y="38" text-anchor="middle" class="p-txt">Unbroken identity highway from input to logits</text>
    <line x1="485" y1="54" x2="485" y2="196" class="p-hi"/>
    <path d="M 485 68 L 620 68 L 620 82" class="p-line"/>
    <rect x="555" y="82" width="130" height="28" class="p-ln"/><text x="620" y="100" text-anchor="middle" class="p-txt">RMSNorm</text>
    <line x1="620" y1="110" x2="620" y2="124" class="p-line"/>
    <rect x="555" y="124" width="130" height="30" class="p-fn"/><text x="620" y="143" text-anchor="middle" class="p-txt">Attn / FFN</text>
    <path d="M 620 154 L 620 174 L 497 174" class="p-line"/>
    <circle cx="485" cy="174" r="11" class="p-box"/><text x="485" y="178" text-anchor="middle" class="p-txt">+</text>
  </svg>
  <div class="diagram-caption">In Post-LN, every layer's normalization rescales the main spine, shrinking gradients near the output at initialization (Xiong et al., 2020). Pre-LN keeps the residual spine purely additive, enabling stable training without aggressive LR warmup (plus a final RMSNorm before the LM head).</div>
</div>

<p>
  <strong>Additional Insights:</strong> Veit et al. (2016) showed an $L$-block ResNet behaves like an <em>unraveled ensemble</em> of $2^L$ variable-length paths, where most gradient signal flows along moderate-depth paths ($O(\sqrt{L})$). Li et al. (2018) visualized that skip connections dramatically flatten chaotic non-convex loss landscapes into smooth, near-convex basins.
</p>
`
    },
    {
      id: "normalization-layers",
      title: "4.3 Normalization: BatchNorm, LayerNorm, RMSNorm, GroupNorm & QK-Norm",
      summary: "BatchNorm equations, ICS vs. Santurkar optimization smoothing, stochastic regularization mechanism, why BN fails in RNNs/Transformers, and modern RMSNorm + QK-Norm.",
      html: String.raw`
<h4>Batch Normalization: Exact Mechanics</h4>
<p>
  Given a mini-batch $\mathcal{B} = \{x^{(1)}, \dots, x^{(m)}\}$ of activations (for CNNs, averaged across both batch $B$ and spatial positions $H \times W$ per channel $C$):
  $$
  \mu_{\mathcal{B}} = \frac{1}{m}\sum_{i=1}^m x^{(i)}, \qquad
  \sigma_{\mathcal{B}}^2 = \frac{1}{m}\sum_{i=1}^m (x^{(i)} - \mu_{\mathcal{B}})^2, \qquad
  \hat{x}^{(i)} = \frac{x^{(i)} - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \qquad
  y^{(i)} = \gamma \odot \hat{x}^{(i)} + \beta.
  $$
  At inference time, mini-batch statistics are replaced by exponential moving averages $(\hat{\mu}_{\text{pop}}, \hat{\sigma}_{\text{pop}}^2)$ tracked during training, turning BN into a fixed linear affine transform that can be folded into the preceding Conv/Linear weights.
</p>

<h4>Original Purpose vs. True Reason It Works &amp; Why It Regularizes</h4>
<ul>
  <li><strong>Original Hypothesis (Internal Covariate Shift):</strong> Ioffe &amp; Szegedy (2015) argued BN speeds training by stabilizing layer input distributions as earlier weights update.</li>
  <li><strong>True Mechanism (Santurkar et al., 2018):</strong> BN actually <em>does not</em> eliminate distribution shift; instead, it makes the loss landscape dramatically smoother—reducing the Lipschitz constant of the loss gradient ($\beta$-smoothness) and decoupling weight norm from directional optimization (scale invariance: $\text{BN}(aW x) = \text{BN}(Wx)$, forcing effective step size $\propto 1/\|W\|_2^2$).</li>
  <li><strong>Why BN Regularizes:</strong> Because $\mu_{\mathcal{B}}$ and $\sigma_{\mathcal{B}}$ are computed from a random mini-batch $\mathcal{B}$, every activation $\hat{x}^{(i)}$ is perturbed by multiplicative and additive stochastic noise dependent on the other $m-1$ samples in the batch. This noise discourages fragile memorization—but vanishes if $m$ is very large (large-batch training requires extra regularization) or breaks if $m$ is too small (noisy estimates).</li>
</ul>

<h4>Why BatchNorm Fails in Sequences, Transformers &amp; Small Batches</h4>
<div class="callout pitfall">
  <div class="callout-title">Pitfall · Failure Modes of BatchNorm</div>
  <ol>
    <li><strong>Variable-Length Sequences &amp; Autoregressive Decoding:</strong> In RNNs/Transformers, token positions have heterogeneous statistics (e.g., sentence-initial vs. late positions, padding tokens), and batch-averaging across time steps mixes causal future tokens with past tokens or requires separate statistics per time step $t$ (breaking generalization to longer lengths $T_{\text{test}} > T_{\text{train}}$).</li>
    <li><strong>Micro-Batch Sensitivity:</strong> In LLM/detection/3D training with micro-batch size $1\text{–}4$ per GPU, $\sigma_{\mathcal{B}}^2$ has huge variance and causes train–inference discrepancy; synchronizing BN across GPUs (<code>SyncBatchNorm</code>) adds heavy all-reduce overhead.</li>
    <li><strong>Non-IID / RL &amp; Train–Eval Mismatch:</strong> In online RL, replay buffers and on-policy rollouts shift rapidly, making running EMA stats stale.</li>
  </ol>
</div>

<div class="diagram-box">
  <svg viewBox="0 0 760 175" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Normalization axes across Batch, Channel/Feature, and Sequence/Spatial dimensions">
    <style>
      .n-title { font-family: var(--font-sans); font-size: 12px; font-weight: 700; fill: var(--ink); }
      .n-sub { font-family: var(--font-mono); font-size: 10px; fill: var(--ink-muted); }
      .n-cell { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1; }
      .n-hi { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; }
    </style>
    <!-- BatchNorm -->
    <g transform="translate(20,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">BatchNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm over (N, L) per C</text>
      <rect x="20" y="38" width="22" height="90" class="n-hi"/>
      <rect x="44" y="38" width="22" height="90" class="n-cell"/>
      <rect x="68" y="38" width="22" height="90" class="n-cell"/>
      <rect x="92" y="38" width="22" height="90" class="n-cell"/>
      <text x="12" y="88" class="n-sub" transform="rotate(-90 12 88)" text-anchor="middle">Batch N × L</text>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Features C</text>
    </g>
    <!-- LayerNorm / RMSNorm -->
    <g transform="translate(205,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">LayerNorm / RMSNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm over (C) per (n, t)</text>
      <rect x="20" y="38" width="94" height="22" class="n-hi"/>
      <rect x="20" y="62" width="94" height="22" class="n-cell"/>
      <rect x="20" y="86" width="94" height="22" class="n-cell"/>
      <rect x="20" y="110" width="94" height="18" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Independent of batch!</text>
    </g>
    <!-- GroupNorm -->
    <g transform="translate(390,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">GroupNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm over (C/G, H, W) per n</text>
      <rect x="20" y="38" width="46" height="44" class="n-hi"/>
      <rect x="68" y="38" width="46" height="44" class="n-cell"/>
      <rect x="20" y="84" width="46" height="44" class="n-cell"/>
      <rect x="68" y="84" width="46" height="44" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Vision / Diffusion UNets</text>
    </g>
    <!-- InstanceNorm -->
    <g transform="translate(575,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">InstanceNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm over (H, W) per (n, c)</text>
      <rect x="20" y="38" width="22" height="22" class="n-hi"/>
      <rect x="44" y="38" width="22" height="22" class="n-cell"/>
      <rect x="68" y="38" width="22" height="22" class="n-cell"/>
      <rect x="92" y="38" width="22" height="22" class="n-cell"/>
      <rect x="20" y="62" width="22" height="66" class="n-cell"/>
      <rect x="44" y="62" width="70" height="66" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Style transfer / Audio</text>
    </g>
  </svg>
  <div class="diagram-caption">Normalization reductions across tensor axes. Batch-independent norms (LayerNorm, RMSNorm, GroupNorm) behave identically at train and inference time.</div>
</div>

<h4>Modern Defaults: RMSNorm &amp; QK-Norm</h4>
<p>
  <strong>LayerNorm</strong> normalizes across the $d$-dimensional feature vector of a single token: $\frac{x - \mu}{\sigma}\odot\gamma + \beta$. Zhang &amp; Sennrich (2019) observed that mean re-centering contributes little compared to variance re-scaling, leading to <strong>RMSNorm</strong> (now universal across Llama, Gemma, Qwen, DeepSeek, Mistral):
  $$
  \operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma.
  $$
  RMSNorm removes mean subtraction and bias $\beta$, reducing memory-bandwidth passes and accelerating kernels by $7\text{–}30\%$. At frontier scale, models also apply <strong>QK-Norm</strong> (applying RMSNorm/LayerNorm to $Q$ and $K$ vectors per head right before dot-product attention) to prevent attention entropy collapse and logit growth spikes.
</p>
`
    },
    {
      id: "dropout-regularization",
      title: "4.4 Dropout: Inverted Scaling, Ensembling & Modern Status",
      summary: "Inverted dropout formulation, co-adaptation prevention, geometric-mean subnetwork ensembling, adaptive L2 equivalence, MC Dropout, and why pretraining LLMs drop it.",
      html: String.raw`
<p>
  During training, <strong>Inverted Dropout</strong> multiplies each activation $h_j$ by an independent Bernoulli mask $m_j \sim \operatorname{Bernoulli}(1 - p)$ and divides by $1-p$:
  $$
  \tilde{h}_j = \frac{m_j}{1 - p} h_j, \qquad \mathbb{E}[\tilde{h}_j] = h_j.
  $$
  Because training activations are scaled by $\frac{1}{1-p}$, inference requires no rescaling at all ($\tilde{h}^{\text{eval}} = h$).
</p>
<ul>
  <li><strong>Breaking Co-Adaptation &amp; Exponential Ensembling:</strong> A layer of $d$ units cannot rely deterministically on a fragile partner feature being present, forcing redundant, individually informative representations. Training with dropout approximates optimizing an ensemble of $2^d$ weight-sharing subnetworks; at test time, using the deterministic mean weights approximates the <em>normalized geometric mean</em> of those subnetworks' predictive distributions (exact for softmax linear models).</li>
  <li><strong>Exact Equivalence to Adaptive $L_2$:</strong> For linear regression $\min_w \mathbb{E}_m[\|y - (m\odot x)^\top w\|^2]$ with $m_j \sim \operatorname{Bernoulli}(1-p)$, expanding the expectation gives:
    $$
    \mathbb{E}_m\!\left[\|(m\odot x)^\top w / (1-p) - y\|^2\right] = \|y - x^\top w\|^2 + \frac{p}{1-p}\sum_{j=1}^d x_j^2 w_j^2.
    $$
    Dropout is mathematically an <strong>adaptive $L_2$ regularizer weighted by feature second moments</strong> $\operatorname{diag}(X^\top X)$—applying stronger shrinkage to high-variance / rare directions!</li>
  <li><strong>MC Dropout &amp; Modern Usage:</strong> Retaining dropout at test time across $T$ stochastic passes approximates variational inference over a spike-and-slab posterior for epistemic uncertainty (Gal &amp; Ghahramani, 2016). In modern large-scale <strong>LLM pretraining</strong> (trillions of tokens, ~1 epoch), dropout is typically set to <strong>$p = 0.0$</strong> because massive single-pass data already prevents memorization, while dropout slows initial convergence and wastes capacity; however, dropout and <strong>DropPath (Stochastic Depth)</strong> remain vital in multi-epoch fine-tuning (SFT/LoRA), Vision Transformers, and small-data regimes.</li>
</ul>
`
    },
    {
      id: "activation-functions",
      title: "4.5 Activation Functions: From ReLU to SwiGLU",
      summary: "Saturation in Sigmoid/Tanh, dying ReLU, smooth probabilistic gating in GELU and SiLU/Swish, and the bilinear SwiGLU architecture powering modern Transformers.",
      html: String.raw`
<p>
  Non-linear activations break layer composition collapse ($\prod W_l x = W_{\text{eff}} x$). Classical <strong>Sigmoid</strong> $\sigma(x)$ and <strong>Tanh</strong> saturate symmetrically/asymmetrically as $|x| \to \infty$ ($\sigma'(x) \le 0.25$, causing vanishing gradients), and Sigmoid outputs are strictly positive (inducing zig-zagging gradient updates). <strong>ReLU</strong> ($\max(0,x)$) resolved saturation for $x>0$ with constant unit derivative, but suffers from <strong>Dying ReLU</strong>: if a large gradient step pushes weights so $x^\top w + b < 0$ across all inputs, $\text{ReLU}' = 0$ permanently kills the neuron.
</p>
<p>
  Smooth variants preserve negative gradient flow and improve Hessian conditioning:
</p>
<ul>
  <li><strong>GELU</strong> (Gaussian Error Linear Unit, BERT/GPT-2/ViT): $\operatorname{GELU}(x) = x\,\Phi(x) \approx 0.5x\left(1 + \tanh\!\left[\sqrt{2/\pi}(x + 0.044715x^3)\right]\right)$, weighting input $x$ by the probability that a standard normal is less than $x$.</li>
  <li><strong>SiLU / Swish</strong> (Ramachandran et al., 2017): $\operatorname{SiLU}(x) = x\,\sigma(x)$, smooth, non-monotonic near $x \approx -1.28$, and cheap to differentiate ($\sigma(x) + x\sigma(x)(1-\sigma(x))$).</li>
</ul>

<div class="callout insight">
  <div class="callout-title">Modern Standard · SwiGLU (Gated Linear Units)</div>
  <p>Almost all frontier LLMs (Llama 3, Gemma 2/3, Qwen 2.5/3, DeepSeek-V3, Mistral) replace the standard 2-matrix MLP $W_2 \phi(W_1 x)$ with <strong>SwiGLU</strong> (Shazeer, 2020):</p>
  $$
  \operatorname{SwiGLU}(x, W, V, W_2) = \left(\operatorname{SiLU}(xW) \odot (xV)\right) W_2.
  $$
  <p>Because SwiGLU uses three weight matrices ($W, V \in \mathbb{R}^{d\times d_{\text{ff}}}$, $W_2 \in \mathbb{R}^{d_{\text{ff}}\times d}$) instead of two, parameter and FLOP parity with a $4d$ standard FFN sets $d_{\text{ff}} = \frac{2}{3}(4d) = \frac{8}{3}d$ (rounded to a hardware multiple of 128 or 256). Multiplicative bilinear gating acts like a dynamic input-conditioned feature filter and consistently beats ReLU and GELU on pretraining perplexity at matched compute. (Some architectures like Gemma 2 use <strong>GeGLU</strong>, swapping SiLU for GELU.)</p>
</div>

<div class="interactive-lab" data-lab="activations"></div>
`
    },
    {
      id: "optimizers",
      title: "4.6 Optimizers: SGD, Momentum, Adam, AdamW & Modern Muon/SOAP",
      summary: "Polyak & Nesterov momentum, Adam bias-corrected preconditioning, exact proof why Adam+L2 != AdamW, and the 2025-2026 frontier optimizer landscape (Muon, SOAP).",
      html: String.raw`
<p>
  Deep neural optimization traverses highly anisotropic, non-convex loss valleys where Hessian eigenvalues span orders of magnitude across parameters (e.g., embeddings vs. attention projections vs. layer norms).
</p>
<ul>
  <li><strong>SGD + Polyak Momentum &amp; Nesterov (NAG):</strong> Accumulates velocity $v_t = \beta v_{t-1} + g_t$ (dampening high-frequency oscillations across steep ravine walls while accelerating along flat valleys). Nesterov evaluates the gradient at the <em>lookahead</em> point $\theta_{t-1} - \eta \beta v_{t-1}$, achieving accelerated $O(1/t^2)$ convex convergence and lower overshoot.</li>
  <li><strong>Adam (Kingma &amp; Ba, 2015):</strong> Maintains exponential moving averages of the first moment $m_t$ (momentum) and uncentered second moment $v_t$ (per-coordinate RMSProp curvature proxy), with zero-initialization bias correction:
    $$
    m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,
    $$
    $$
    \hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
    $$
    Dividing by $\sqrt{\hat{v}_t}$ makes Adam roughly invariant to diagonal rescaling of gradients (making it far more robust than SGD on sparse/heavy-tailed Transformer gradients).</li>
</ul>

<div class="callout derivation">
  <div class="callout-title">Crucial Distinction · Why Adam + $L_2$ $\neq$ AdamW (Decoupled Weight Decay)</div>
  <p>In plain SGD, adding $\frac{\lambda}{2}\|\theta\|_2^2$ to the loss modifies $g_t \leftarrow g_t + \lambda\theta_{t-1}$, giving $\theta_t = (1 - \eta\lambda)\theta_{t-1} - \eta g_t$, which is identical to weight decay. In <strong>Adam + $L_2$</strong>, however, $\lambda\theta_{t-1}$ enters <em>inside</em> both $m_t$ and $v_t$:</p>
  $$
  \theta_t^{\text{Adam+}L_2} = \theta_{t-1} - \eta \frac{\widehat{m_t(g + \lambda\theta)}}{\sqrt{\widehat{v_t(g + \lambda\theta)}} + \epsilon}.
  $$
  <p>Weights with historically large gradients have large $\sqrt{\hat{v}_t}$, so their effective weight decay $\frac{\eta\lambda}{\sqrt{\hat{v}_t}}$ is <strong>inadvertently shrunk</strong>—weakening regularization precisely on the parameters with the largest gradients! <strong>AdamW</strong> (Loshchilov &amp; Hutter, 2019) decouples weight decay from the adaptive preconditioner:</p>
  $$
  \theta_t^{\text{AdamW}} = (1 - \eta \lambda)\theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
  $$
  <p>Every weight decays at the uniform rate $\eta\lambda$ independent of gradient variance, dramatically improving generalization and hyperparameter separability between $(\eta, \lambda)$.</p>
</div>

<h4>What Is Most Popular Right Now (2025–2026)?</h4>
<ul>
  <li><strong>AdamW (with Cosine or WSD—Warmup-Stable-Decay—LR schedules):</strong> Remains the universal baseline across LLMs, multimodal Transformers, and diffusion models (typical $\beta_1=0.9, \beta_2=0.95$ for LLMs to forget stale curvature faster).</li>
  <li><strong>Muon (MomentUm Orthogonalized by Newton-schulz):</strong> Rapidly gaining adoption for hidden 2D weight matrices in LLMs (e.g., Moonlight, NanoGPT speedruns, Kimi K2 scale runs). Instead of diagonal elementwise normalization like AdamW, Muon takes the 2D momentum matrix $M_t \in \mathbb{R}^{m\times n}$ and applies 5 fast <strong>Newton–Schulz iterations</strong> in bfloat16 to approximate its polar factor $U V^\top = \operatorname{msign}(M_t)$—making the update step orthogonal across singular directions, cutting optimizer state memory in half ($1$ state vs. AdamW's $2$), and reducing training FLOPs by $20\text{–}40\%$ (paired with AdamW for 1D biases, norms, and embeddings).</li>
  <li><strong>SOAP &amp; Memory-Efficient Variants:</strong> <strong>SOAP</strong> (Shampoo with Adam in the eigenbasis) runs Adam inside Kronecker-factored eigenbases for near-second-order speed; <strong>8-bit AdamW</strong> (bitsandbytes), <strong>Adafactor</strong>, and <strong>GaLore</strong> (low-rank gradient projection) target memory-constrained fine-tuning.</li>
</ul>

<div class="interactive-lab" data-lab="optimizer-race"></div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>He et al. (2015), <a href="https://arxiv.org/abs/1512.03385" target="_blank" rel="noopener noreferrer">Deep Residual Learning for Image Recognition</a> (ResNet)</li>
    <li>Ioffe &amp; Szegedy (2015), <a href="https://arxiv.org/abs/1502.03167" target="_blank" rel="noopener noreferrer">Batch Normalization</a>; Santurkar et al. (2018), <a href="https://arxiv.org/abs/1805.11604" target="_blank" rel="noopener noreferrer">How Does Batch Normalization Help Optimization?</a></li>
    <li>Loshchilov &amp; Hutter (2019), <a href="https://arxiv.org/abs/1711.05101" target="_blank" rel="noopener noreferrer">Decoupled Weight Decay Regularization (AdamW)</a></li>
    <li>Shazeer (2020), <a href="https://arxiv.org/abs/2002.05202" target="_blank" rel="noopener noreferrer">GLU Variants Improve Transformer (SwiGLU)</a></li>
  </ul>
</div>
`
    }
  ]
});
