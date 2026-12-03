window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "deep-learning-core",
  number: "04",
  title: "Deep Learning & Neural Networks: Core Building Blocks",
  subtitle: "How neural networks train, CNNs for images, RNNs & LSTMs for sequences, skip connections, BatchNorm vs. LayerNorm, Dropout, activation functions, and optimizers.",
  readingTime: "20 min",
  sections: [
    {
      id: "cnn-rnn-lstm",
      title: "4.1 Neural Network Basics, CNNs, RNNs & LSTMs",
      summary: "Forward pass and backpropagation basics, CNN filters/stride/padding/pooling for images, why vanilla RNNs forget long context, and LSTM's conveyor-belt cell state with 3 gates.",
      html: String.raw`
<h4>How Every Neural Network Learns</h4>
<p>
  At its core, a standard neural network (<strong>MLP / Multi-Layer Perceptron</strong>) stacks layers of simple linear math followed by a non-linear curve: $y = \phi(Wx + b)$, where $W$ are learned weights, $b$ is a bias, and $\phi$ is an activation function. Training repeats a simple 4-step loop on mini-batches of examples:
  <strong>(1) Forward Pass</strong> (compute predictions), <strong>(2) Loss Calculation</strong> (measure how wrong the predictions are), <strong>(3) Backpropagation</strong> (use the calculus chain rule to compute gradients $\frac{\partial \mathcal{L}}{\partial W}$ from output back to input), and <strong>(4) Optimizer Step</strong> (nudge weights in the direction that lowers loss).
</p>

<div class="prose-with-aside">
  <div class="prose-main">
    <h4>Convolutional Neural Networks (CNNs) — For Grid &amp; Image Data</h4>
    <p>
      Connecting every pixel of a $224\times 224$ image to a dense layer requires tens of millions of weights and ignores spatial layout. <strong>CNNs</strong> solve this by sliding small learned <strong>filters (kernels)</strong> (e.g., $3\times 3$) across the image:
    </p>
    <ul>
      <li><strong>Parameter Sharing &amp; Local Patterns:</strong> The exact same filter slides across every location in the image. Early layers learn edges and colors; deeper layers combine them into textures, shapes, and objects—with a fraction of the parameters of a dense network.</li>
      <li><strong>Stride &amp; Padding:</strong> <em>Stride</em> controls how many pixels the filter jumps each step (stride 2 shrinks height/width by half). <em>Padding</em> adds zeros around image borders so edge pixels aren't ignored and output dimensions stay predictable.</li>
      <li><strong>Pooling (Max / Avg Pooling):</strong> Downsamples feature maps (for example, keeping only the maximum value in each $2\times 2$ patch), cutting compute and making predictions robust to small pixel shifts.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Which Architecture When?</div>
    <ul>
      <li><strong>MLP / Dense:</strong> Fixed-size vectors or embeddings (though GBDTs often beat MLPs on tabular data).</li>
      <li><strong>CNN:</strong> Images, spectrograms, grid/spatial signals (ResNet, ConvNeXt).</li>
      <li><strong>RNN / LSTM:</strong> Classic streaming time series &amp; lightweight sequence models.</li>
      <li><strong>Transformer:</strong> Modern standard for text, audio, multimodal &amp; large-scale vision (ViT).</li>
    </ul>
  </aside>
</div>

<h4>Recurrent Neural Networks (RNNs) &amp; LSTMs — For Sequential Data</h4>
<ul>
  <li><strong>RNNs (Short-Term Memory):</strong> Text, audio, and time series vary in length and depend on order. An RNN reads one step $x_t$ at a time and updates a running memory vector called the <strong>hidden state</strong>:
    $$
    h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b).
    $$
    <em>The catch:</em> During training (Backpropagation Through Time), gradients have to flow backward step-by-step through the same matrix $W_{hh}$ over and over. Across long sentences, gradients either shrink to near zero (<strong>vanishing gradients</strong>—the network forgets words from 30 steps ago) or blow up (<strong>exploding gradients</strong>).</li>
  <li><strong>LSTMs (Long Short-Term Memory):</strong> Fixed the vanishing-gradient memory loss by adding a separate <strong>Cell State ($c_t$)</strong>—think of it as a clean conveyor belt running across time with very little interference—regulated by three learned sigmoid gates:
    <ol>
      <li><strong>Forget Gate ($f_t$):</strong> Decides what old information to throw away from $c_{t-1}$.</li>
      <li><strong>Input Gate ($i_t$):</strong> Decides what new information from $x_t$ to write into $c_t$.</li>
      <li><strong>Output Gate ($o_t$):</strong> Decides which parts of $c_t$ to expose as the current hidden state $h_t$.</li>
    </ol>
    A popular lighter alternative is the <strong>GRU</strong> (merges cell and hidden state into 2 gates). Today, <strong>Transformers</strong> have largely replaced RNNs/LSTMs in NLP because attention handles long context in parallel without waiting step-by-step.</li>
</ul>
<p>
  <em>For the full BPTT Jacobian proof and gate equations, see <a href="advanced.html#cnn-rnn-lstm">Advanced Math &amp; Theory → 4.1</a>.</em>
</p>
`
    },
    {
      id: "skip-connections",
      title: "4.2 Skip Connections (Residuals) & Vanishing/Exploding Gradients",
      summary: "Why deep plain networks struggle to train, vanishing vs. exploding gradients, how y = F(x) + x creates a gradient highway, and Post-LN vs. Pre-LN placement.",
      html: String.raw`
<h4>The Problem: Vanishing Gradients &amp; Deep Network Degradation</h4>
<p>
  When you stack 50 or 100 neural layers, backpropagation multiplies local derivatives together layer by layer via the chain rule:
</p>
<ul>
  <li><strong>Vanishing Gradients:</strong> If each layer shrinks its signal slightly (say by $0.8\times$), multiplying across 50 layers gives $0.8^{50} \approx 0.000014$. Early layers receive almost zero learning signal and stop improving.</li>
  <li><strong>Exploding Gradients:</strong> If derivatives are slightly $> 1$ (say $1.3\times$), they grow exponentially until weights turn into <code>NaN</code> (fixed using normalization and gradient clipping).</li>
  <li><strong>Degradation Problem:</strong> Even with normalization, ResNet (He et al., 2015) showed that a plain 56-layer CNN actually had <em>higher training error</em> than a 20-layer CNN—deep stacks struggle to pass input information through dozens of layers unchanged.</li>
</ul>

<h4>How Skip (Residual) Connections Solve It</h4>
<p>
  Instead of asking a block of layers to learn the full output $H(x)$ from scratch, a <strong>Skip Connection</strong> copies the input directly around the block and adds it to the output:
  $$
  y = \mathcal{F}(x) + x.
  $$
  This simple shortcut gives two big benefits:
</p>
<ul>
  <li><strong>Easy Identity Mapping:</strong> If a layer isn't needed yet, setting $\mathcal{F}(x) \approx 0$ leaves $y \approx x$. The network only has to learn the small adjustment (the <em>residual</em>), so adding depth doesn't hurt optimization.</li>
  <li><strong>Direct Gradient Highway:</strong> During backpropagation, taking the derivative of $y = \mathcal{F}(x) + x$ produces a constant $+1$ term ($\frac{\partial y}{\partial x} = \frac{\partial \mathcal{F}}{\partial x} + I$). Gradients can flow straight backward through the $+x$ spine from the loss all the way to the earliest layers without fading away.</li>
</ul>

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
    <text x="180" y="22" text-anchor="middle" class="p-hd">Post-LN (Original 2017 Transformer)</text>
    <text x="180" y="38" text-anchor="middle" class="p-txt">Norm sits on the main path (harder to train)</text>
    <line x1="180" y1="54" x2="180" y2="85" class="p-line"/>
    <path d="M 180 65 L 270 65 L 270 142 L 194 142" class="p-line"/>
    <rect x="115" y="85" width="130" height="32" class="p-fn"/><text x="180" y="105" text-anchor="middle" class="p-txt">Attn / FFN(x)</text>
    <line x1="180" y1="117" x2="180" y2="132" class="p-line"/>
    <circle cx="180" cy="142" r="11" class="p-box"/><text x="180" y="146" text-anchor="middle" class="p-txt">+</text>
    <line x1="180" y1="153" x2="180" y2="168" class="p-line"/>
    <rect x="115" y="168" width="130" height="30" class="p-ln"/><text x="180" y="187" text-anchor="middle" class="p-txt">LayerNorm</text>

    <line x1="380" y1="15" x2="380" y2="205" stroke="var(--border)" stroke-dasharray="4 4"/>

    <text x="570" y="22" text-anchor="middle" class="p-hd">Pre-LN (Modern Standard in LLMs)</text>
    <text x="570" y="38" text-anchor="middle" class="p-txt">Clean unbroken shortcut from input to output</text>
    <line x1="485" y1="54" x2="485" y2="196" class="p-hi"/>
    <path d="M 485 68 L 620 68 L 620 82" class="p-line"/>
    <rect x="555" y="82" width="130" height="28" class="p-ln"/><text x="620" y="100" text-anchor="middle" class="p-txt">LayerNorm / RMSNorm</text>
    <line x1="620" y1="110" x2="620" y2="124" class="p-line"/>
    <rect x="555" y="124" width="130" height="30" class="p-fn"/><text x="620" y="143" text-anchor="middle" class="p-txt">Attn / FFN</text>
    <path d="M 620 154 L 620 174 L 497 174" class="p-line"/>
    <circle cx="485" cy="174" r="11" class="p-box"/><text x="485" y="178" text-anchor="middle" class="p-txt">+</text>
  </svg>
  <div class="diagram-caption">In modern Pre-LN blocks, normalization happens inside the side branch so the main residual path stays completely direct and stable.</div>
</div>
`
    },
    {
      id: "normalization-layers",
      title: "4.3 Normalization: BatchNorm vs. LayerNorm",
      summary: "Why normalizing layer activations stabilizes training and permits higher learning rates, and when to use BatchNorm, LayerNorm, GroupNorm, or RMSNorm.",
      html: String.raw`
<h4>Why Normalize Inside a Neural Network?</h4>
<p>
  Just as we standardize input features before training linear models, hidden activations inside deep networks can drift or grow too large as weights update. <strong>Normalization layers</strong> stabilize training by rescaling activations to mean $0$ and standard deviation $1$ (using $\epsilon$ for numerical stability), then applying two learned parameters—scale $\gamma$ and shift $\beta$—so the layer can still express any range it needs:
  $$
  \hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}, \qquad y = \gamma \odot \hat{x} + \beta.
  $$
  Practically, normalization smooths the loss surface, reduces sensitivity to weight initialization, and lets you safely use higher learning rates.
</p>

<h4>Batch Normalization vs. Layer Normalization</h4>
<ul>
  <li><strong>Batch Normalization (BatchNorm):</strong> Normalizes each feature channel across all examples in the current <strong>mini-batch</strong> (and spatial $H\times W$ grid in CNNs). At test time, it switches to running averages tracked during training.
    <br><em>Great for:</em> CNNs / ResNets and standard computer vision with medium-to-large batch sizes (e.g., 32+).
    <br><em>Weakness:</em> Breaks down when batch size is tiny (1–4 images) because batch mean/variance become too noisy, and works poorly on variable-length sequences. Also adds slight batch noise during training, acting as a mild regularizer.</li>
  <li><strong>Layer Normalization (LayerNorm):</strong> Normalizes across all <strong>features of a single example (or token)</strong> independently—completely ignoring other samples in the batch! Behaves identically during training and single-sample inference.
    <br><em>Great for:</em> <strong>Transformers, LLMs, and RNNs</strong>, where sequence lengths vary and per-GPU micro-batches are often small.</li>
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
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm across Batch N</text>
      <rect x="20" y="38" width="22" height="90" class="n-hi"/>
      <rect x="44" y="38" width="22" height="90" class="n-cell"/>
      <rect x="68" y="38" width="22" height="90" class="n-cell"/>
      <rect x="92" y="38" width="22" height="90" class="n-cell"/>
      <text x="12" y="88" class="n-sub" transform="rotate(-90 12 88)" text-anchor="middle">Batch N × L</text>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Features C</text>
    </g>
    <g transform="translate(205,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">LayerNorm / RMSNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Norm across Features C</text>
      <rect x="20" y="38" width="94" height="22" class="n-hi"/>
      <rect x="20" y="62" width="94" height="22" class="n-cell"/>
      <rect x="20" y="86" width="94" height="22" class="n-cell"/>
      <rect x="20" y="110" width="94" height="18" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Independent of batch!</text>
    </g>
    <g transform="translate(390,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">GroupNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Groups of channels per image</text>
      <rect x="20" y="38" width="46" height="44" class="n-hi"/>
      <rect x="68" y="38" width="46" height="44" class="n-cell"/>
      <rect x="20" y="84" width="46" height="44" class="n-cell"/>
      <rect x="68" y="84" width="46" height="44" class="n-cell"/>
      <text x="67" y="144" text-anchor="middle" class="n-sub">Small-batch Vision / U-Nets</text>
    </g>
    <g transform="translate(575,18)">
      <text x="72" y="12" text-anchor="middle" class="n-title">InstanceNorm</text>
      <text x="72" y="26" text-anchor="middle" class="n-sub">Per channel, per image</text>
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

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Method</th><th>What It Normalizes Over</th><th>Where You See It Most</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>BatchNorm</strong></td>
        <td>Mini-batch + spatial dimensions per channel</td>
        <td>CNNs (ResNet, YOLO, EfficientNet) with normal batch sizes</td>
      </tr>
      <tr>
        <td><strong>LayerNorm</strong></td>
        <td>All features inside each single token / sample</td>
        <td>Transformers (BERT, GPT, ViT), RNNs/LSTMs</td>
      </tr>
      <tr>
        <td><strong>RMSNorm</strong></td>
        <td>Same axis as LayerNorm, but skips subtracting the mean (scales by root-mean-square only)</td>
        <td>Modern LLMs (Llama, Qwen, Gemma) — faster with identical accuracy</td>
      </tr>
      <tr>
        <td><strong>GroupNorm</strong></td>
        <td>Splits image channels into $G$ groups per sample</td>
        <td>Diffusion U-Nets, object detection (where batch size = 1–4)</td>
      </tr>
    </tbody>
  </table>
</div>
`
    },
    {
      id: "dropout-regularization",
      title: "4.4 Dropout Regularization",
      summary: "How randomly zeroing neurons during training breaks co-adaptation, why inverted dropout scales by 1/(1-p), and when modern models still use it.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      <strong>Dropout</strong> is a simple, effective regularization technique for preventing overfitting in neural networks: on every training step, each neuron in a layer is randomly turned off (set to $0$) with probability $p$ (commonly $0.1\text{–}0.5$).
    </p>
    <ul>
      <li><strong>Stops Co-Adaptation:</strong> Because any neighbor neuron might disappear on the next batch, neurons cannot rely on memorizing fragile combinations with one specific partner. Every unit is forced to learn useful, redundant features on its own.</li>
      <li><strong>Implicit Ensembling:</strong> Each training step effectively trains a slightly different thinned sub-network. At evaluation time, using all weights together approximates averaging an exponential ensemble of sub-networks.</li>
      <li><strong>Train vs. Test (Inverted Dropout):</strong> If half the neurons are turned off during training ($p=0.5$), activations at test time (when all neurons are on) would be twice as big! Frameworks avoid test-time rescaling by using <strong>Inverted Dropout</strong>: during training, surviving activations are divided by $(1 - p)$, and at inference (<code>model.eval()</code>) Dropout simply does nothing.</li>
      <li><strong>When It's Used Today:</strong> Still very helpful on small-to-medium datasets, MLPs, CNN classification heads, and fine-tuning (e.g., LoRA dropout $0.05$). By contrast, trillion-token <strong>LLM pretraining</strong> usually sets dropout to $0$ because each batch of text is seen only once, so overfitting isn't the bottleneck.</li>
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
      <text x="150" y="130" text-anchor="middle" class="dr-txt" fill="var(--ink-muted)">Expected scale matches at test time</text>
    </svg>
  </aside>
</div>
`
    },
    {
      id: "activation-functions",
      title: "4.5 Activation Functions: Why Non-Linearity Matters",
      summary: "Why neural nets collapse to linear models without activations, and practical trade-offs across Sigmoid, Tanh, ReLU, Leaky ReLU, GELU, SwiGLU, and Softmax.",
      html: String.raw`
<p>
  <strong>Why do we need activation functions?</strong> Without non-linear activation functions between layers, stacking 100 linear layers $W_2(W_1 x)$ algebraically collapses into a single linear matrix $(W_2 W_1) x$—no different from basic linear regression. Activation functions bend the feature space so neural networks can learn curves, interactions, and complex decision boundaries.
</p>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Activation</th><th>Formula &amp; Range</th><th>Pros, Cons &amp; Typical Use</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Sigmoid</strong></td>
        <td>$\sigma(x) = \frac{1}{1 + e^{-x}}$<br><span class="mono-dim">Range: $(0, 1)$</span></td>
        <td>Great for <strong>binary classification output layers</strong> (outputs a probability). Bad for deep hidden layers because large $\pm x$ inputs saturate flat ($\sigma' \approx 0 \implies$ vanishing gradients).</td>
      </tr>
      <tr>
        <td><strong>Tanh</strong></td>
        <td>$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$<br><span class="mono-dim">Range: $(-1, 1)$</span></td>
        <td>Zero-centered (easier to optimize than Sigmoid), standard inside <strong>RNNs / LSTMs</strong>, though still saturates at extremes.</td>
      </tr>
      <tr>
        <td><strong>ReLU</strong></td>
        <td>$\max(0, x)$<br><span class="mono-dim">Range: $[0, \infty)$</span></td>
        <td>Fast, simple, and doesn't saturate on positive values—classic default for CNNs &amp; MLPs. <em>Drawback:</em> <strong>Dying ReLU</strong> (if weights push inputs always $\le 0$, gradient is $0$ forever).</td>
      </tr>
      <tr>
        <td><strong>Leaky ReLU</strong></td>
        <td>$\max(\alpha x, x)$ ($\alpha \approx 0.01$)<br><span class="mono-dim">Range: $(-\infty, \infty)$</span></td>
        <td>Fixes Dying ReLU by keeping a tiny negative slope so stuck neurons can recover.</td>
      </tr>
      <tr>
        <td><strong>GELU / SiLU</strong></td>
        <td>$x\Phi(x)$ / $x\sigma(x)$<br><span class="mono-dim">Smooth ReLU</span></td>
        <td>Smooth curve near $0$ with small non-zero negative gradients. Standard in Transformers (BERT, GPT-2, ViT).</td>
      </tr>
      <tr>
        <td><strong>Softmax</strong></td>
        <td>$\frac{e^{z_k}}{\sum_j e^{z_j}}$<br><span class="mono-dim">Sums to $1$</span></td>
        <td>Used at <strong>multi-class output layers</strong> (and inside Transformer attention) to turn raw scores (logits) into probabilities.</td>
      </tr>
    </tbody>
  </table>
</div>

<p class="muted">
  <strong>Modern LLM note — SwiGLU:</strong> Recent LLMs (Llama, Qwen, Gemma) pair <strong>SiLU</strong> with a learned multiplicative gate ($\operatorname{SwiGLU}(x) = (\operatorname{SiLU}(xW) \odot xV)W_2$), consistently beating plain ReLU/GELU on language modeling loss.
</p>

<div class="interactive-lab" data-lab="activations"></div>
`
    },
    {
      id: "optimizers",
      title: "4.6 Optimizers & Learning Rate Schedules",
      summary: "From mini-batch SGD and Momentum to RMSProp, Adam, and AdamW (decoupled weight decay), plus warmup + cosine learning rate schedules.",
      html: String.raw`
<p>
  Training a neural network means minimizing a loss function $\mathcal{L}(\theta)$ by stepping opposite the gradient: $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}(\theta)$, where $\eta$ is the <strong>learning rate</strong>. Because computing gradients over an entire million-row dataset is slow, deep learning uses <strong>Mini-Batch SGD</strong> (averaging gradients over small batches of 32–4096 examples).
</p>

<div class="prose-with-aside">
  <div class="prose-main">
    <h4>How Standard Optimizers Improve on Plain SGD</h4>
    <ol>
      <li><strong>SGD + Momentum:</strong> Vanilla SGD zig-zags back and forth in steep, narrow valleys. Momentum keeps an exponential moving average of past gradients—like a heavy ball rolling downhill—canceling sideways jitter and speeding up along consistent slopes.</li>
      <li><strong>RMSProp:</strong> Different weights can have very different gradient scales. RMSProp tracks a running average of squared gradients $v_t$ per parameter and divides the update by $\sqrt{v_t} + \epsilon$, automatically taking smaller steps on noisy/steep weights and larger steps on flat ones.</li>
      <li><strong>Adam (Adaptive Moment Estimation):</strong> Combines <strong>Momentum</strong> ($m_t$, running mean of gradients) and <strong>RMSProp</strong> ($v_t$, running mean of squared gradients) plus early-step bias correction. It converges fast out-of-the-box with minimal tuning.</li>
      <li><strong>AdamW (Decoupled Weight Decay):</strong> Plain L2 regularization adds $\lambda w$ inside the gradient, which gets watered down when Adam divides by $\sqrt{\hat{v}_t}$. <strong>AdamW</strong> separates ("decouples") weight shrinkage from the gradient step:
        $$
        w_t = (1 - \eta \lambda) w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}.
        $$
        That clean fix improves generalization noticeably, making <strong>AdamW</strong> the universal default for Transformers, LLMs, and ViTs.</li>
    </ol>

    <h4>Learning Rate Schedules</h4>
    <p>
      Almost no real training run keeps one fixed learning rate from start to finish. Standard practice combines a short <strong>Linear Warmup</strong> (ramping $\eta$ from $0$ up to peak LR over the first 1–5% of steps so early noisy gradients don't destabilize random weights) with <strong>Cosine Decay</strong> (smoothly lowering $\eta$ toward zero so weights settle cleanly into a wide minimum).
    </p>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Which Optimizer When?</div>
    <ul>
      <li><strong>Default / Transformers / LLMs / Fine-tuning:</strong> <strong>AdamW</strong> ($\beta_1=0.9, \beta_2=0.95\text{–}0.999$).</li>
      <li><strong>CNNs / Image Classification:</strong> <strong>SGD + Momentum ($0.9$)</strong> + weight decay + cosine decay (often generalizes slightly better on ResNets).</li>
      <li><strong>Low-VRAM Fine-Tuning:</strong> <strong>LoRA</strong> + AdamW (or 8-bit AdamW).</li>
    </ul>
  </aside>
</div>

<div class="interactive-lab" data-lab="optimizer-race"></div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>He et al. (2015), <a href="https://arxiv.org/abs/1512.03385" target="_blank" rel="noopener noreferrer">Deep Residual Learning (ResNet)</a> · Ioffe &amp; Szegedy (2015), <a href="https://arxiv.org/abs/1502.03167" target="_blank" rel="noopener noreferrer">Batch Normalization</a></li>
    <li>Ba et al. (2016), <a href="https://arxiv.org/abs/1607.06450" target="_blank" rel="noopener noreferrer">Layer Normalization</a> · Loshchilov &amp; Hutter (2019), <a href="https://arxiv.org/abs/1711.05101" target="_blank" rel="noopener noreferrer">AdamW</a></li>
    <li><em>Full BPTT proofs, adaptive L2 dropout math &amp; optimizer derivations:</em> <a href="advanced.html#cnn-rnn-lstm">Advanced Math &amp; Theory → Module 04</a></li>
  </ul>
</div>
`
    }
  ]
});