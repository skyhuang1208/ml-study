window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "transformers-llms",
  number: "05",
  title: "Transformers, Large Language Models & Diffusion / Flow Matching",
  subtitle: "Self-attention, causal masking, RoPE, KV-cache bottlenecks & GQA/MLA, LLM training & QA alignment, and score-based diffusion vs. Rectified Flow.",
  readingTime: "26 min",
  sections: [
    {
      id: "transformer-deep-dive",
      title: "5.1 Transformer Mechanics: Self-Attention, MHA, Masking, RoPE & KV Cache",
      summary: "Why 1/sqrt(dk) stops softmax saturation, Multi-Head subspaces, Encoder-Decoder vs. Decoder-only, parallel causal masked training, RoPE, KV cache prefill vs. decode, and FlashAttention.",
      html: String.raw`
<h4>Scaled Dot-Product Attention &amp; Why $\sqrt{d_k}$ Matters</h4>
<p>
  Each token creates a Query ($Q$), Key ($K$), and Value ($V$) vector. Attention computes compatibility scores between every query and key, normalizes them into weights, and mixes the values:
  $$
  \operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M_{\text{mask}}\right) V.
  $$
  <strong>Why divide by $\sqrt{d_k}$?</strong> When $Q$ and $K$ entries have unit variance, their $d_k$-dimensional dot product has variance $d_k$. For $d_k = 128$, raw dot products hit $\pm 30$, pushing softmax into saturated $0/1$ spikes where gradients vanish. Dividing by $\sqrt{d_k}$ keeps logits unit-variance so softmax stays smooth and trainable.
</p>

<h4>Multi-Head Attention (MHA) &amp; Encoder–Decoder Topologies</h4>
<p>
  Instead of one big attention map, MHA splits $d_{\text{model}}$ into $h$ smaller subspaces ($d_k = d_{\text{model}} / h$) at the same total compute, letting different heads simultaneously track local syntax, long-range coreference, and positional offsets before concatenating and projecting via $W^O$.
</p>
<ul>
  <li><strong>Encoder-Only (BERT, ESM-2):</strong> Unmasked bidirectional attention—every token sees every other token; great for embeddings and classification.</li>
  <li><strong>Encoder–Decoder (2017 Transformer, T5, Whisper):</strong> Bidirectional encoder processes the source input once; causal decoder generates target tokens step-by-step and queries the encoder via <em>cross-attention</em> ($Q$ from decoder, $K/V$ from encoder).</li>
  <li><strong>Decoder-Only (GPT, Llama, Claude, Gemini):</strong> One unified causal sequence—wins on scaling simplicity, prompt-prefix sharing, and in-context learning.</li>
</ul>

<h4>How Causal Masked Training Works in Parallel</h4>
<p>
  At inference, an LLM generates one token at a time. During training, however, we already know the full ground-truth sequence $(x_1, \dots, x_N)$ and train all $N$ next-token predictions in <strong>one parallel forward pass</strong> (teacher forcing) by adding an upper-triangular causal mask $M_{\text{mask}}$ before softmax: setting future positions $j &gt; i$ to $-\infty$ forces $e^{-\infty} = 0$, blocking future token leakage while keeping training as fast matrix multiplications.
</p>

<h4>Positional Encodings &amp; RoPE</h4>
<p>
  Attention is order-blind without position info. Modern LLMs use <strong>RoPE (Rotary Position Embedding)</strong>, which rotates each 2D pair of coordinates in $Q$ and $K$ by an angle proportional to token position $m$. Because a rotation matrix satisfies $R_m^\top R_n = R_{n-m}$, the dot product $(R_m q)^\top (R_n k)$ depends purely on <strong>relative distance $n - m$</strong> and scales cleanly to long contexts (e.g., via YaRN frequency scaling).
</p>

<h4>KV Cache, Prefill vs. Decode &amp; FlashAttention</h4>
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      During autoregressive generation at step $t$, past keys and values $K_{1:t-1}, V_{1:t-1}$ never change under causal masking. Caching them in GPU memory avoids $O(N^3)$ redundant recomputation:
    </p>
    <ul>
      <li><strong>Prefill (Prompt Processing):</strong> Processes all prompt tokens in parallel via big matrix–matrix multiplications (<strong>compute-bound</strong>).</li>
      <li><strong>Decode (Token Generation):</strong> Generates 1 token per step by streaming model weights + the entire KV cache from GPU HBM (<strong>memory-bandwidth bound</strong>).</li>
      <li><strong>Shrinking the KV Cache:</strong> Standard MHA KV caches can exceed GPU VRAM at 128k context. <strong>GQA (Grouped-Query Attention)</strong> shares one $K, V$ head across $4\text{–}8$ query heads; DeepSeek's <strong>MLA (Multi-Head Latent Attention)</strong> compresses $K, V$ into a single tiny latent vector (&gt;$90\%$ memory cut); <strong>PagedAttention (vLLM)</strong> eliminates KV memory fragmentation.</li>
      <li><strong>FlashAttention:</strong> Computes exact attention in fast on-chip GPU SRAM tile-by-tile without ever writing the giant $N\times N$ score matrix to slow HBM, cutting memory from $O(N^2)$ to $O(N)$.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Modern Decoder Block</div>
    <svg viewBox="0 0 300 185" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Modern Pre-RMSNorm Transformer decoder block">
      <style>
        .tb-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .tb-a { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; rx: 6; }
        .tb-t { font-family: var(--font-mono); font-size: 10px; fill: var(--ink); }
      </style>
      <rect x="65" y="10" width="170" height="24" class="tb-b"/><text x="150" y="25" text-anchor="middle" class="tb-t">RMSNorm → GQA/MLA (+RoPE)</text>
      <rect x="65" y="44" width="170" height="22" class="tb-a"/><text x="150" y="59" text-anchor="middle" class="tb-t">+ Residual Skip</text>
      <rect x="65" y="76" width="170" height="24" class="tb-b"/><text x="150" y="91" text-anchor="middle" class="tb-t">RMSNorm → SwiGLU / MoE</text>
      <rect x="65" y="110" width="170" height="22" class="tb-a"/><text x="150" y="125" text-anchor="middle" class="tb-t">+ Residual Skip</text>
      <rect x="65" y="144" width="170" height="24" class="tb-b"/><text x="150" y="159" text-anchor="middle" class="tb-t">Final RMSNorm → Logits</text>
    </svg>
    <div class="diagram-caption">Standard decoder block repeated $L$ times across Llama, Qwen, Gemma, and DeepSeek models.</div>
  </aside>
</div>

<div class="interactive-lab" data-lab="attention-kv"></div>
`
    },
    {
      id: "llm-architecture-training-qa",
      title: "5.2 Modern LLMs: Architecture, Pretraining, QA Alignment & Inference",
      summary: "The 2025-2026 LLM blueprint (Pre-RMSNorm, SwiGLU, RoPE, GQA/MLA, Sparse MoE), Chinchilla vs. overtraining small models, SFT -> RLHF/DPO -> GRPO, and serving tricks.",
      html: String.raw`
<h4>The Standard 2025–2026 LLM Blueprint</h4>
<ul>
  <li><strong>Dense Block:</strong> <code>Pre-RMSNorm → GQA/MLA (with RoPE + QK-Norm) → Residual</code> followed by <code>Pre-RMSNorm → SwiGLU FFN → Residual</code>.</li>
  <li><strong>Sparse MoE (Mixture of Experts):</strong> Replaces the dense FFN with $E$ smaller SwiGLU experts (plus 1–2 shared experts) and routes each token to only the top-$k$ (e.g., $k=2\text{–}8$) experts—giving huge knowledge capacity ($P_{\text{total}}$) at the inference speed of a much smaller active model ($P_{\text{active}}$).</li>
  <li><strong>Pretraining Scaling:</strong> Classical <em>Chinchilla</em> optimality trains on ~20 tokens per parameter ($D \approx 20N$). Today's open models intentionally <strong>overtrain smaller models</strong> on 15T–36T+ tokens (using cosine or Warmup–Stable–Decay schedules) because inference cost dominates production budgets—a well-trained 8B model is dramatically cheaper to serve than a Chinchilla-optimal 70B model.</li>
</ul>

<h4>Turning a Next-Token Predictor into a QA &amp; Reasoning Assistant</h4>
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      A raw pretrained LLM simply completes text—if asked a question, it might generate five more questions. Converting it into an aligned QA/reasoning engine takes three stages:
    </p>
    <ol>
      <li><strong>Supervised Fine-Tuning (SFT):</strong> Formats conversations with chat-role tokens and computes cross-entropy loss <strong>only on assistant response tokens</strong> (masking system/user tokens) over curated instruction, coding, and tool-use examples.</li>
      <li><strong>Preference Alignment (RLHF / DPO):</strong> Teaches nuance, calibration, and safety by training on ranked response pairs (chosen $y_w \succ$ rejected $y_l$). <em>RLHF (PPO)</em> trains a separate reward model and optimizes the LLM with a KL penalty so it doesn't hack the reward; <strong>DPO (Direct Preference Optimization)</strong> collapses that entire RL loop into a direct supervised loss comparing policy vs. reference log-probs on $(y_w, y_l)$.</li>
      <li><strong>Verifiable RL for Reasoning (GRPO):</strong> Reasoning models (o1/o3, DeepSeek-R1, Gemini Thinking) run on-policy RL against deterministic verifiers (math checkers, unit tests), rewarding models for generating long Chain-of-Thought exploration, self-checks, and backtracking.</li>
    </ol>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">LLM Post-Training Pipeline</div>
    <svg viewBox="0 0 300 170" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Base LLM to SFT to DPO/RLHF to Reasoning GRPO">
      <style>
        .lp-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .lp-hi { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.4; rx: 6; }
        .lp-t { font-family: var(--font-mono); font-size: 9.8px; fill: var(--ink); }
      </style>
      <rect x="35" y="10" width="230" height="28" class="lp-b"/><text x="150" y="28" text-anchor="middle" class="lp-t">1. Pretrain (Trillions of tokens)</text>
      <rect x="35" y="50" width="230" height="28" class="lp-b"/><text x="150" y="68" text-anchor="middle" class="lp-t">2. SFT (Chat format + assistant mask)</text>
      <rect x="35" y="90" width="230" height="28" class="lp-b"/><text x="150" y="108" text-anchor="middle" class="lp-t">3. Alignment (DPO / PPO-RLHF)</text>
      <rect x="35" y="130" width="230" height="28" class="lp-hi"/><text x="150" y="148" text-anchor="middle" class="lp-t">4. Verifiable RL / GRPO (CoT Reasoning)</text>
    </svg>
    <div class="diagram-caption">Each stage narrows raw next-token distributions into calibrated QA, preference-aligned, and self-verifying behavior.</div>
  </aside>
</div>

<h4>Production Inference Optimization</h4>
<p>
  Because decode is memory-bandwidth bound, modern serving engines (vLLM, SGLang, TensorRT-LLM) combine <strong>Continuous Batching</strong> (dynamically swapping finished sequences out mid-batch), <strong>Speculative Decoding</strong> (a tiny draft model guesses $\gamma$ tokens verified in one parallel pass by the main model—lossless speedup), and <strong>FP8 / INT4 (AWQ)</strong> weight quantization.
</p>
`
    },
    {
      id: "diffusion-flow-matching",
      title: "5.3 Diffusion Models & Flow Matching: Score Matching, CFG & Rectified Flow",
      summary: "Forward noising and reverse denoising intuition, how noise prediction learns the score, Classifier-Free Guidance, why Rectified Flow straight paths need fewer steps, and Latent DiT.",
      html: String.raw`
<p>
  While LLMs generate discrete tokens one at a time, continuous generative models (images, video, audio, protein 3D coordinates in AlphaFold 3) transform pure Gaussian noise $x_0 \sim \mathcal{N}(0, I)$ into structured data $x_1 \sim p_{\text{data}}$ over multiple refinement steps.
</p>

<h4>Core Diffusion Intuition (DDPM &amp; Score Matching)</h4>
<ul>
  <li><strong>Forward Process (Easy):</strong> Gradually add Gaussian noise to a clean image $x_0$ over steps $t$: $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon$.</li>
  <li><strong>Reverse Denoising (Learned):</strong> Train a network $\epsilon_\theta(x_t, t)$ to predict the noise $\epsilon$ that was added (or equivalently $v$-prediction blending noise and clean signal). Predicting the noise is mathematically equivalent to learning the <strong>score</strong> $\nabla_{x_t}\log p_t(x_t)$—a vector field pointing toward higher-density real data regions.</li>
  <li><strong>Classifier-Free Guidance (CFG):</strong> During training, randomly drop the text prompt $c \leftarrow \varnothing$ ~10% of the time. At inference, extrapolate away from the unconditioned prediction:
    $$
    \tilde{\epsilon}_\theta(x_t, c) = \epsilon_\theta(x_t, \varnothing) + w\left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing)\right),
    $$
    where $w &gt; 1$ sharpens prompt adherence and visual detail at the expense of sample diversity.</li>
</ul>

<h4>Modern Standard: Flow Matching, Rectified Flow &amp; Latent DiT</h4>
<p>
  Classic DDPM trajectories curve noticeably in high dimensions, forcing 50–1000 solver steps to avoid drift. <strong>Flow Matching / Rectified Flow</strong> (powering SD3, FLUX, and modern DiTs) replaces curved noise schedules with a straight-line interpolation between noise $x_0$ and data $x_1$:
  $$
  x_t = (1 - t)\,x_0 + t\,x_1, \qquad \mathcal{L}_{\text{FM}} = \mathbb{E}\!\left[\left\|v_\theta(x_t, t) - (x_1 - x_0)\right\|_2^2\right].
  $$
  Because the target velocity $(x_1 - x_0)$ points along straight lines, the learned ODE trajectories are far straighter—achieving crisp generation in just <strong>8–28 steps</strong>. To scale to megapixel images and video, models encode inputs into a compact <strong>VAE latent space</strong> and replace convolutional U-Nets with <strong>Diffusion Transformers (DiT)</strong> conditioned via <code>adaLN-Zero</code>.
</p>

<div class="interactive-lab" data-lab="diffusion-flow"></div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener noreferrer">Attention Is All You Need</a> · Dao (2023), <a href="https://arxiv.org/abs/2307.08691" target="_blank" rel="noopener noreferrer">FlashAttention-2</a></li>
    <li>Hoffmann et al. (2022), <a href="https://arxiv.org/abs/2203.15556" target="_blank" rel="noopener noreferrer">Chinchilla</a> · Rafailov et al. (2023), <a href="https://arxiv.org/abs/2305.18290" target="_blank" rel="noopener noreferrer">DPO</a></li>
    <li>Ho et al. (2020), <a href="https://arxiv.org/abs/2006.11239" target="_blank" rel="noopener noreferrer">DDPM</a> · Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747" target="_blank" rel="noopener noreferrer">Flow Matching</a></li>
    <li><em>Full RoPE orthogonality, Tweedie's score proof &amp; KV byte math:</em> <a href="advanced.html#transformer-deep-dive">Advanced Math &amp; Theory → Module 05</a></li>
  </ul>
</div>
`
    }
  ]
});
