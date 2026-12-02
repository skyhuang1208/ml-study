window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "deep-learning-core",
  number: "04",
  title: "Deep Learning Mechanics: Architectures, Normalization, Activations & Optimizers",
  subtitle: "CNN/RNN/LSTM inductive biases, residual highways, why BatchNorm fails on sequences, SwiGLU, and AdamW vs. Muon.",
  readingTime: "24 min",
  sections: [
    {
      id: "cnn-rnn-lstm",
      title: "4.1 CNN, RNN & LSTM: Inductive Biases and Gradient Flow",
      summary: "Why CNNs use weight sharing, why vanilla RNNs lose long-range gradients, and how LSTM's additive cell state preserves memory (plus modern SSMs/Mamba).",
      html: String.raw`
<ul>
  <li><strong>Convolutional Neural Networks (CNNs):</strong> Bake in two strong assumptions—<em>local connectivity</em> and <em>translation equivariance</em> (a shifted feature triggers the same shifted activation)—by sliding shared $k\times k$ kernels across space. Modern efficient CNNs (MobileNet/ConvNeXt) factor dense convolutions into <em>depthwise</em> spatial filtering + $1\times 1$ channel mixing, and use <em>dilated</em> convolutions to widen receptive fields quickly.</li>
  <li><strong>Recurrent Neural Networks (RNNs):</strong> Process sequences step-by-step using a shared transition matrix $W_{hh}$: $h_t = \phi(W_{hh} h_{t-1} + W_{xh} x_t + b)$. Because backpropagation through time (BPTT) multiplies the same weight matrix $W_{hh}$ and activation derivative at every step, gradients over $T$ steps scale roughly like $(\gamma \|W_{hh}\|)^{T}$: they either <strong>vanish exponentially</strong> (forgetting long-range context) or <strong>explode</strong> (requiring gradient clipping).</li>
  <li><strong>LSTMs (Long Short-Term Memory):</strong> Fix vanishing gradients by adding a separate <strong>additive cell state</strong> $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ controlled by learned forget ($f_t$), input ($i_t$), and output ($o_t$) gates. Because the update to $c_t$ is <em>additive</em> rather than a repeated matrix multiplication, gradients flow directly backward across hundreds of steps whenever $f_t \approx 1$. Today, sequential recurrence lives on in linear-time <strong>State Space Models (Mamba)</strong>.</li>
</ul>
<p>
  <em>For the full BPTT Jacobian product proof and exact LSTM gate equations, see <a href="advanced.html#cnn-rnn-lstm">Advanced Math &amp; Theory → 4.1</a>.</em>
</p>
`
    },
    {
      id: "skip-connections",
      title: "4.2 Skip Connections (Residuals): Purpose & Vanishing vs. Exploding Gradients",
      summary: "The original degradation problem, why x + F(x) solves vanishing gradients, why exploding variance still needs normalization, and Pre-LN vs. Post-LN highways.",
      html: String.raw`
<p>
  <strong>Original Purpose (The Degradation Problem):</strong> ResNet (He et al., 2015) wasn't created just to fix vanishing gradients—plain 56-layer ConvNets <em>with</em> BatchNorm already had healthy gradient norms, yet still got <strong>worse training error</strong> than 20-layer ConvNets. Pushing an identity mapping $H(x) = x$ through dozens of nonlinear layers is simply hard for SGD to optimize. Reformulating each block as $y = x + \mathcal{F}(x)$ makes the identity mapping trivial ($\mathcal{F}(x) \to 0$), so adding depth never hurts training optimization.
</p>
<p>
  <strong>Vanishing vs. Exploding Gradients:</strong> Differentiating $x_L = x_l + \sum_{i=l}^{L-1} \mathcal{F}(x_i)$ gives:
  $$
  \frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L}\left(I + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1}\mathcal{F}(x_i)\right).
  $$
  The identity term $I$ guarantees a direct, unattenuated gradient highway from the loss back to every early layer—solving <strong>vanishing gradients</strong>. However, skip connections alone do <em>not</em> prevent <strong>exploding activations/gradients</strong>: if every layer adds independent unit-variance noise, activation variance grows linearly with depth $O(L)$, which is why deep Transformers rely on <strong>Pre-LN / RMSNorm</strong> or residual branch scaling.
</p>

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
  <div class="diagram-caption">Pre-LN keeps the residual spine purely additive, giving clean gradient flow without fragile learning-rate warmup sensitivity.</div>
</div>
`
    },
    {
      id: "normalization-layers",
      title: "4.3 Normalization: BatchNorm, LayerNorm, RMSNorm, GroupNorm & QK-Norm",
      summary: "How BatchNorm works, why it regularizes, why it breaks in Transformers/small batches, and why LayerNorm/RMSNorm/QK-Norm dominate modern architectures.",
      html: String.raw`
<p>
  <strong>Batch Normalization (BN)</strong> normalizes each feature channel across the current mini-batch $\mathcal{B}$ (and spatial pixels $H\times W$ in CNNs), then applies learned scale $\gamma$ and shift $\beta$:
  $$
  \hat{x} = \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}, \qquad y = \gamma \odot \hat{x} + \beta.
  $$
  At inference time, BN swaps in exponential moving averages $(\hat{\mu}_{\text{pop}}, \hat{\sigma}_{\text{pop}}^2)$ tracked during training.
</p>
<ul>
  <li><strong>Original Purpose vs. Why It Really Works:</strong> BN was proposed to stop <em>Internal Covariate Shift</em> (earlier layer updates shifting later inputs). Later research (Santurkar et al., 2018) showed BN actually works because it <strong>smooths the loss landscape</strong>, preventing sharp gradient cliffs and letting you train with larger learning rates.</li>
  <li><strong>Why BN Also Regularizes:</strong> Because $\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2$ depend on which other random samples landed in the mini-batch, every activation gets a small dose of batch-dependent stochastic noise during training—discouraging fragile memorization.</li>
  <li><strong>Why We Cannot Use BatchNorm in Transformers, RNNs, or Small Micro-Batches:</strong>
    <ol>
      <li><em>Variable Sequence Lengths &amp; Causality:</em> Token positions have different statistics (and padding tokens), and averaging across a batch risks mixing or misaligning sequence steps.</li>
      <li><em>Tiny Micro-Batches:</em> LLM and diffusion training often uses micro-batch size $1\text{–}4$ per GPU, where batch variance estimates are too noisy and diverge from inference EMAs.</li>
      <li><em>Non-IID / RL Data:</em> Replay buffers shift constantly, making BN's running stats stale.</li>
    </ol>
  </li>
</ul>

<div class="diagram-box">
  <svg viewBox="0 0 760 175" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Normalization axes across Batch, Channel/Feature, and Sequence/Spatial dimensions">
    <style>
      .n-title { font-family: var(--font-sans); font-size: 12px; font-weight: 700; fill: var(--ink); }
      .n-sub { font-family: var(--font-mono); font-size: 10px; fill: var(--ink-muted); }
      .n-cell { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1; }
      .n-hi { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; }
    </style>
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
    <g transform="translate(205,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">LayerNorm / RMSNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm over (C) per (n, t)</text>
      <rect x="20" y="38" width="94" height="22" class="n-hi"/>
      <rect x="20" y="62" width="94" height="22" class="n-cell"/>
      <rect x="20" y="86" width="94" height="22" class="n-cell"/>
      <rect x="20" y="110" width="94" height="18" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Independent of batch!</text>
    </g>
    <g transform="translate(390,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">GroupNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm over (C/G, H, W) per n</text>
      <rect x="20" y="38" width="46" height="44" class="n-hi"/>
      <rect x="68" y="38" width="46" height="44" class="n-cell"/>
      <rect x="20" y="84" width="46" height="44" class="n-cell"/>
      <rect x="68" y="84" width="46" height="44" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Vision / Diffusion UNets</text>
    </g>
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
  <div class="diagram-caption">Batch-independent norms (LayerNorm, RMSNorm, GroupNorm) behave identically during training and single-sample inference.</div>
</div>

<h4>Modern Norms: LayerNorm, RMSNorm, GroupNorm &amp; QK-Norm</h4>
<p>
  <strong>LayerNorm</strong> normalizes across the feature dimension of each individual token independently of the batch. Modern LLMs go one step simpler with <strong>RMSNorm</strong>, which skips subtracting the mean and scales strictly by root-mean-square magnitude ($\frac{x}{\operatorname{RMS}(x)}\odot\gamma$), cutting memory-bandwidth passes by $7\text{–}30\%$ with equal quality. Large Vision/Diffusion U-Nets use <strong>GroupNorm</strong> (splitting channels into $G$ groups per image), and frontier Transformers add <strong>QK-Norm</strong> on queries and keys before attention to stop attention-logit spikes.
</p>
`
    },
    {
      id: "dropout-regularization",
      title: "4.4 Dropout: How It Works & Modern Status",
      summary: "Inverted dropout scaling, breaking neuron co-adaptation, implicit ensembling, and why large-scale LLM pretraining sets dropout to 0.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      During training, <strong>Inverted Dropout</strong> randomly zeroes each neuron activation with probability $p$ and divides the surviving ones by $(1 - p)$ so expected activation magnitude stays unchanged at test time (no rescaling needed during inference).
    </p>
    <ul>
      <li><strong>Prevents Co-Adaptation:</strong> No unit can rely blindly on a specific partner neuron always being active, forcing representations to be redundant and individually meaningful.</li>
      <li><strong>Implicit Subnetwork Ensemble:</strong> Each mini-batch trains a different random subset of the network; at inference, using the full deterministic weights approximates averaging an exponential ensemble of thinned subnetworks. (In linear models, dropout is equivalent to adaptive $L_2$ regularization scaled by feature variance.)</li>
      <li><strong>Modern Usage:</strong> Multi-trillion-token <strong>LLM pretraining</strong> usually sets dropout to <strong>$0.0$</strong> because single-pass data already prevents overfitting and dropout slows early convergence. However, dropout and <strong>DropPath (Stochastic Depth)</strong> remain very useful in Vision Transformers, small-data MLPs, and multi-epoch SFT/LoRA fine-tuning.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Inverted Dropout (p = 0.5)</div>
    <svg viewBox="0 0 300 140" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Inverted dropout train vs eval scaling">
      <style>
        .dr-txt { font-family: var(--font-mono); font-size: 10px; fill: var(--ink); }
        .dr-on { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.5; }
        .dr-off { fill: var(--rose-soft); stroke: var(--rose); stroke-width: 1.2; stroke-dasharray: 2 2; }
      </style>
      <text x="72" y="18" text-anchor="middle" class="dr-txt" font-weight="700">Train: scale 1/(1−p)</text>
      <circle cx="42" cy="52" r="14" class="dr-on"/><text x="42" y="56" text-anchor="middle" class="dr-txt">2x</text>
      <circle cx="96" cy="52" r="14" class="dr-off"/><text x="96" y="56" text-anchor="middle" class="dr-txt">0</text>
      <circle cx="42" cy="96" r="14" class="dr-off"/><text x="42" y="100" text-anchor="middle" class="dr-txt">0</text>
      <circle cx="96" cy="96" r="14" class="dr-on"/><text x="96" y="100" text-anchor="middle" class="dr-txt">2x</text>

      <line x1="145" y1="15" x2="145" y2="126" stroke="var(--border)" stroke-dasharray="3 3"/>

      <text x="225" y="18" text-anchor="middle" class="dr-txt" font-weight="700">Eval: identity (1x)</text>
      <circle cx="195" cy="52" r="14" class="dr-on"/><text x="195" y="56" text-anchor="middle" class="dr-txt">1x</text>
      <circle cx="249" cy="52" r="14" class="dr-on"/><text x="249" y="56" text-anchor="middle" class="dr-txt">1x</text>
      <circle cx="195" cy="96" r="14" class="dr-on"/><text x="195" y="100" text-anchor="middle" class="dr-txt">1x</text>
      <circle cx="249" cy="96" r="14" class="dr-on"/><text x="249" y="100" text-anchor="middle" class="dr-txt">1x</text>
      <text x="150" y="130" text-anchor="middle" class="dr-txt" fill="var(--ink-muted)">E[Train] = Eval exactly</text>
    </svg>
  </aside>
</div>
`
    },
    {
      id: "activation-functions",
      title: "4.5 Activation Functions: From ReLU to SwiGLU",
      summary: "Why Sigmoid/Tanh saturate, dying ReLU, smooth GELU and SiLU, and why gated SwiGLU is today's LLM standard.",
      html: String.raw`
<p>
  Classical <strong>Sigmoid</strong> and <strong>Tanh</strong> squash extreme inputs into flat tails where gradients vanish ($\sigma' \le 0.25$). <strong>ReLU</strong> ($\max(0,x)$) solved positive-side saturation with derivative $1$, but can suffer from <strong>Dying ReLU</strong>: if a big gradient step pushes a neuron's pre-activation negative for all inputs, its gradient becomes $0$ forever.
</p>
<ul>
  <li><strong>GELU</strong> ($x\Phi(x)$, BERT/GPT-2/ViT) and <strong>SiLU / Swish</strong> ($x\sigma(x)$) smooth the kink near $0$ and allow small negative gradients, improving optimization stability.</li>
  <li><strong>Most Popular Today — SwiGLU:</strong> Modern frontier LLMs (Llama 3, Qwen, Gemma, DeepSeek, Mistral) use a 3-matrix gated MLP:
    $$
    \operatorname{SwiGLU}(x) = \left(\operatorname{SiLU}(xW) \odot (xV)\right) W_2,
    $$
    with hidden width $\frac{8}{3}d$ (instead of $4d$) to match parameter and FLOP counts. Multiplicative gating lets the network dynamically filter features per token and consistently outperforms ReLU and GELU on pretraining loss.</li>
</ul>

<div class="interactive-lab" data-lab="activations"></div>
`
    },
    {
      id: "optimizers",
      title: "4.6 Optimizers: SGD, Momentum, Adam, AdamW & Muon",
      summary: "Why Momentum smooths ravines, why Adam + L2 != AdamW, and why AdamW (and Muon for 2D matrices) dominate modern training.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <ul>
      <li><strong>SGD + Momentum / Nesterov:</strong> Vanilla SGD zig-zags across steep narrow valleys. Momentum keeps an exponential moving average of past gradients, canceling sideways oscillations and accelerating smoothly along flat directions. Still a top choice for many CNNs.</li>
      <li><strong>Adam:</strong> Tracks both the mean ($m_t$, momentum) and uncentered variance ($v_t$, per-parameter curvature scale) of gradients, dividing each parameter's step by $\sqrt{\hat{v}_t} + \epsilon$. That automatic per-weight learning-rate scaling makes Adam vastly more stable than SGD on sparse/anisotropic Transformer gradients.</li>
      <li><strong>Why AdamW Replaced Adam + $L_2$:</strong> In plain SGD, adding an $L_2$ penalty $\frac{\lambda}{2}\|w\|^2$ to the loss is identical to multiplying weights by $(1-\eta\lambda)$ each step. In Adam, adding $\lambda w$ into the gradient sends it through the $\sqrt{\hat{v}_t}$ denominator—inadvertently <em>shrinking</em> weight decay on weights with large gradients! <strong>AdamW</strong> decouples weight decay cleanly:
        $$
        w_t = (1 - \eta \lambda) w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
        $$
      </li>
      <li><strong>Most Popular Right Now:</strong> <strong>AdamW</strong> (paired with cosine or Warmup-Stable-Decay LR schedules) remains the universal workhorse across LLMs, diffusion models, and ViTs. For large LLM pretraining, <strong>Muon</strong>—which orthogonalizes the 2D momentum matrix via fast Newton–Schulz iterations—is rapidly gaining adoption because it cuts optimizer memory in half and reduces training FLOPs by $20\text{–}40\%$ on hidden linear layers (with AdamW kept for embeddings and norms).</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Optimizer Cheat Sheet</div>
    <ul>
      <li><strong>CNNs / ResNets:</strong> SGD + Momentum ($0.9$) + cosine decay.</li>
      <li><strong>Transformers / ViTs / LoRA:</strong> <strong>AdamW</strong> ($\beta_1=0.9, \beta_2=0.95\text{–}0.999$).</li>
      <li><strong>LLM Pretraining Speedup:</strong> <strong>Muon</strong> on 2D matrices + AdamW on 1D/embeddings.</li>
      <li><strong>Memory-Tight Fine-Tuning:</strong> 8-bit AdamW or LoRA + AdamW.</li>
    </ul>
  </aside>
</div>

<div class="interactive-lab" data-lab="optimizer-race"></div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>He et al. (2015), <a href="https://arxiv.org/abs/1512.03385" target="_blank" rel="noopener noreferrer">ResNet</a> · Santurkar et al. (2018), <a href="https://arxiv.org/abs/1805.11604" target="_blank" rel="noopener noreferrer">How BatchNorm Helps Optimization</a></li>
    <li>Loshchilov &amp; Hutter (2019), <a href="https://arxiv.org/abs/1711.05101" target="_blank" rel="noopener noreferrer">AdamW</a> · Shazeer (2020), <a href="https://arxiv.org/abs/2002.05202" target="_blank" rel="noopener noreferrer">SwiGLU</a></li>
    <li><em>Full BPTT proofs, adaptive L2 dropout math &amp; Adam bias correction:</em> <a href="advanced.html#cnn-rnn-lstm">Advanced Math &amp; Theory → Module 04</a></li>
  </ul>
</div>
`
    }
  ]
});
