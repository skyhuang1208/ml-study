window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "transformers-llms",
  number: "05",
  title: "Transformers, Large Language Models & Diffusion / Flow Matching",
  subtitle: "Attention variance scaling, RoPE geometry, KV-cache bottlenecks, FlashAttention, post-training alignment, score-based diffusion, Rectified Flow, and Distillation & Quantization theory.",
  readingTime: "52 min",
  sections: [
    {
      id: "transformer-deep-dive",
      title: "5.1 Transformer Mechanics: Self-Attention, MHA, Masking, RoPE, KV Cache & FlashAttention",
      summary: "1/sqrt(dk) variance proof, MHA FLOPs parity, Encoder-Decoder vs. Decoder-only, causal teacher-forced parallel training, RoPE relative proof, KV cache memory math, GQA/MLA, and FlashAttention online softmax.",
      html: String.raw`
<h4>Scaled Dot-Product Attention &amp; The $\frac{1}{\sqrt{d_k}}$ Variance Proof</h4>
<p>
  Given query $Q \in \mathbb{R}^{N\times d_k}$, key $K \in \mathbb{R}^{M\times d_k}$, and value $V \in \mathbb{R}^{M\times d_v}$ projections of token embeddings $X$:
  $$
  \operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M_{\text{mask}}\right) V.
  $$
  <strong>Why divide by $\sqrt{d_k}$?</strong> Suppose entries $q_i, k_j \sim \text{i.i.d.}$ with mean $0$ and variance $1$. Their dot product $s = \sum_{r=1}^{d_k} q_r k_r$ has $\mathbb{E}[s] = 0$ and $\operatorname{Var}(s) = \sum_{r=1}^{d_k} \operatorname{Var}(q_r k_r) = d_k$. Without scaling, as $d_k$ grows (e.g., $d_k = 128$), logits span $\pm 3\sqrt{d_k} \approx \pm 34$, pushing $\operatorname{softmax}$ into extreme saturated peaks where $\frac{\partial \operatorname{softmax}(s)_i}{\partial s_j} = p_i(\delta_{ij} - p_j) \approx 0$—vanishing attention gradients at initialization. Dividing by $\sqrt{d_k}$ restores unit logit variance ($\operatorname{Var}(s/\sqrt{d_k}) = 1$).
</p>

<h4>Multi-Head Attention (MHA) &amp; Encoder–Decoder Topologies</h4>
<p>
  Rather than computing one $d_{\text{model}}$-dimensional attention map, MHA projects $X$ into $h$ parallel subspaces of dimension $d_k = d_v = d_{\text{model}} / h$:
  $$
  \operatorname{MHA}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \qquad \text{head}_i = \operatorname{Attention}(X W_i^Q, X W_i^K, X W_i^V).
  $$
  Total projection FLOPs remain identical to single-head $d_{\text{model}}$ attention ($4 N d_{\text{model}}^2$), while allowing distinct heads to simultaneously attend to local syntax, long-range coreference, induction heads, and positional offsets without interference.
</p>
<ul>
  <li><strong>Encoder-Only (BERT / ESM-2):</strong> $M_{\text{mask}} = 0$ (full bidirectional self-attention). Every token attends to all $N$ tokens; ideal for embeddings, classification, and protein contact maps.</li>
  <li><strong>Encoder–Decoder (Original 2017 Transformer / T5 / Whisper):</strong> A bidirectional encoder builds contextualized memory $H_{\text{enc}}$; an autoregressive decoder applies (1) <em>causal self-attention</em> over target tokens, then (2) <em>cross-attention</em> where queries $Q = H_{\text{dec}} W^Q$ attend to encoder keys/values $K = H_{\text{enc}} W^K, V = H_{\text{enc}} W^V$. Best when conditioning on a clean, fixed modality (e.g., audio spectrogram or source sentence).</li>
  <li><strong>Decoder-Only (GPT / Llama / Claude / Gemini):</strong> Unifies prompt and generation in one sequence under causal masking. Wins on scaling simplicity, prefix caching, and unified in-context learning.</li>
</ul>

<h4>How Causal Masked Training Works in Parallel</h4>
<p>
  During training on a token sequence $(x_1, \dots, x_N)$, we compute all $N$ hidden states and next-token predictions $(p(x_2|x_1), \dots, p(x_{N+1}|x_{\le N}))$ in a <strong>single parallel forward pass</strong> (teacher forcing) by adding an upper-triangular causal mask $M_{\text{mask}}$ before softmax:
  $$
  (M_{\text{mask}})_{ij} = \begin{cases} 0 &amp; \text{if } j \le i, \\ -\infty &amp; \text{if } j &gt; i. \end{cases}
  $$
  Since $e^{-\infty} = 0$, position $i$'s attention distribution assigns strictly zero weight to future tokens $j > i$, guaranteeing zero information leakage while keeping all $N$ time steps parallelized as dense GEMMs on Tensor Cores.
</p>

<h4>Positional Encodings &amp; RoPE (Rotary Position Embedding)</h4>
<p>
  Self-attention is permutation-equivariant without positional injection. Modern LLMs replace fixed sinusoidal additions with <strong>RoPE</strong> (Su et al., 2021), which rotates each 2D pair of query/key coordinates at index $m$ by angle $m\theta_i$, where $\theta_i = \theta_{\text{base}}^{-2(i-1)/d}$ (e.g., $\theta_{\text{base}} = 500{,}000$ in Llama 3):
  $$
  \mathbf{R}_{\Theta, m}^d = \operatorname{diag}\!\left(\begin{pmatrix} \cos m\theta_1 &amp; -\sin m\theta_1 \\ \sin m\theta_1 &amp; \cos m\theta_1 \end{pmatrix}, \dots, \begin{pmatrix} \cos m\theta_{d/2} &amp; -\sin m\theta_{d/2} \\ \sin m\theta_{d/2} &amp; \cos m\theta_{d/2} \end{pmatrix}\right).
  $$
  By orthogonality $(\mathbf{R}_{\Theta, m}^d)^\top \mathbf{R}_{\Theta, n}^d = \mathbf{R}_{\Theta, n-m}^d$, the inner product $(R_m q)^\top (R_n k) = q^\top R_{n-m} k$ depends <strong>exclusively on relative displacement $n - m$</strong>, decaying naturally with distance and enabling context-window extension via base-frequency scaling (ABF / <strong>YaRN</strong>).
</p>

<h4>KV Cache, Prefill vs. Decode &amp; Memory-Bandwidth Bottlenecks</h4>
<p>
  During autoregressive generation at step $t$, causal masking implies previous tokens $1, \dots, t-1$ never change their keys $k_1, \dots, k_{t-1}$ or values $v_1, \dots, v_{t-1}$. Recomputing them at every step would cost $O(t^2)$ per token ($O(N^3)$ total). Caching $K_{1:t-1}, V_{1:t-1}$ in GPU HBM reduces step-$t$ work to projecting only the single new token $x_t$ into $(q_t, k_t, v_t)$, appending $(k_t, v_t)$ to the cache, and computing $q_t K_{1:t}^\top$—bringing total generation complexity down to $O(N^2)$.
</p>
<p>
  This creates two sharply different hardware regimes:
</p>
<ul>
  <li><strong>Prefill (Prompt Processing):</strong> Processes all $N_{\text{prompt}}$ tokens via large matrix–matrix GEMMs; <strong>compute-bound</strong> (high arithmetic intensity).</li>
  <li><strong>Decode (Token-by-Token Generation):</strong> Generates 1 token per batch item per step via matrix–vector GEMVs while streaming all model weights + the entire KV cache from HBM; severely <strong>memory-bandwidth bound</strong>.</li>
</ul>

<div class="callout derivation">
  <div class="callout-title">Memory Math · KV Cache Footprint &amp; GQA / MLA Compression</div>
  <p>For $L$ layers, $h_{kv}$ key-value heads of dim $d_h$, batch $B$, sequence length $S$, and $b$ bytes per element (BF16 $\implies b=2$):</p>
  $$
  \text{KV Cache Bytes} = 2 \times L \times h_{kv} \times d_h \times S \times B \times b.
  $$
  <p>In standard MHA ($h_{kv} = h_q = 64$, $d_h=128$, $L=80$, BF16), a single 128k-token context consumes $2 \times 80 \times 64 \times 128 \times 131072 \times 2 \approx 344\text{ GB}$—exceeding multiple GPUs! Modern remedies:</p>
  <ul>
    <li><strong>MQA / GQA (Grouped-Query Attention):</strong> Shares one $K, V$ head across groups of $g = h_q / h_{kv}$ query heads (e.g., $h_q=64, h_{kv}=8 \implies 8\times$ smaller KV cache with negligible quality loss).</li>
    <li><strong>MLA (Multi-Head Latent Attention, DeepSeek-V2/V3):</strong> Compresses $K, V$ jointly into a single low-rank latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll h_q d_h$) plus a tiny decoupled RoPE key vector, cutting KV memory by $>90\%$ while up-projection matrices $W^{UK}, W^{UV}$ absorb directly into $W^Q$ and $W^O$ during inference.</li>
    <li><strong>PagedAttention (vLLM):</strong> Allocates KV caches in non-contiguous fixed-size virtual memory blocks, eliminating fragmentation and allowing prefix sharing across requests.</li>
  </ul>
</div>

<div class="interactive-lab" data-lab="attention-kv"></div>

<h4>FlashAttention: IO-Aware Exact Attention</h4>
<p>
  Standard attention materializes the $N \times N$ score matrix $S = QK^\top$ and attention matrix $P = \operatorname{softmax}(S)$ in slow GPU HBM ($O(N^2)$ memory traffic). <strong>FlashAttention</strong> (Dao et al., 2022–2024) computes the exact same mathematical output in fast on-chip SRAM by tiling $Q, K, V$ into small blocks and maintaining a running <strong>online softmax</strong> normalizer $(m^{(j)}, \ell^{(j)})$:
  $$
  m_{\text{new}} = \max(m_{\text{old}}, \tilde{m}), \qquad
  \ell_{\text{new}} = e^{m_{\text{old}} - m_{\text{new}}} \ell_{\text{old}} + e^{\tilde{m} - m_{\text{new}}} \tilde{\ell},
  $$
  rescaling the accumulated output block $O$ on the fly without ever writing $S$ or $P$ to HBM—reducing HBM I/O from $O(N^2)$ to $O(N^2 d^2 / M_{\text{SRAM}})$ and memory from $O(N^2)$ to $O(N)$.
</p>
`
    },
    {
      id: "llm-architecture-training-qa",
      title: "5.2 Modern LLMs: Architecture, Pretraining, QA Alignment & Reasoning Inference",
      summary: "2025-2026 frontier recipe (Pre-RMSNorm, SwiGLU, GQA/MLA, Sparse MoE), Chinchilla vs. inference-optimal overtraining, SFT loss masking, RLHF vs. DPO vs. GRPO, and inference scaling.",
      html: String.raw`
<h4>Anatomy of a Frontier 2025–2026 LLM</h4>
<p>
  Today's production decoder-only LLMs converge on a remarkably consistent block architecture:
</p>
<ul>
  <li><strong>Dense Backbone:</strong> Token embedding $\to$ $L$ blocks of <code>[Pre-RMSNorm → GQA/MLA (+ QK-Norm, RoPE) → Residual]</code> followed by <code>[Pre-RMSNorm → SwiGLU FFN → Residual]</code> $\to$ final RMSNorm $\to$ untied LM head + cross-entropy loss with z-loss logit stabilization.</li>
  <li><strong>Sparse Mixture-of-Experts (MoE):</strong> Replaces the dense FFN with $E$ parallel SwiGLU experts (e.g., 64–256 fine-grained experts plus 1–2 always-active shared experts), where a linear router selects the top-$k$ (e.g., $k=2$ or $k=8$) experts per token: $y = \sum_{i \in \text{TopK}(g(x))} p_i(x) \operatorname{FFN}_i(x)$. Frontier models like DeepSeek-V3 avoid traditional auxiliary load-balancing loss interference by using <em>auxiliary-loss-free bias updates</em> on router gates. MoE decouples total parameter knowledge capacity ($P_{\text{total}}$) from per-token FLOPs ($P_{\text{active}}$).</li>
</ul>

<h4>Pretraining Scaling Laws: Chinchilla vs. Inference-Optimal Overtraining</h4>
<p>
  Kaplan / Hoffmann (Chinchilla, 2022) showed that minimizing pretraining loss for a fixed compute budget $C \approx 6 N D$ ($N$: active parameters, $D$: tokens) allocates compute roughly equally: $D \approx 20 N$ tokens per parameter. However, Chinchilla ignores <em>deployment inference cost</em>! Serving a 70B model costs $10\times$ more per query than serving a 7B/8B model. Consequently, modern open-weight families (Llama 3 8B trained on 15T tokens $\implies D/N \approx 1875\times$; Qwen 2.5/3 on 18T–36T tokens) intentionally train far beyond Chinchilla optimality using cosine or <strong>WSD (Warmup–Stable–Decay)</strong> learning-rate schedules—trading extra one-time training FLOPs for dramatically cheaper, smarter small models.
</p>

<h4>Transforming a Next-Token Predictor into a QA &amp; Reasoning Engine</h4>
<p>
  A pretrained base model predicts plausible document continuations ($\arg\max P(x_{t+1}|x_{\le t})$)—if asked a question, it may generate more questions or a simulated forum thread. Turning it into a calibrated, helpful QA/reasoning assistant requires a multi-stage post-training pipeline:
</p>
<ol>
  <li>
    <strong>Supervised Fine-Tuning (SFT):</strong> Structures multi-turn interactions with special control tokens (<code>&lt;|im_start|&gt;user ... &lt;|im_start|&gt;assistant</code>) and applies <strong>assistant-only loss masking</strong>—computing cross-entropy gradients strictly on assistant response tokens (zeroing loss on system/user tokens) over curated instruction, code, and tool-use trajectories.
  </li>
  <li>
    <strong>Preference Alignment (RLHF / PPO vs. DPO):</strong> SFT mimics demonstrations but doesn't penalize plausible hallucinations or rank nuanced quality.
    <ul>
      <li><em>RLHF (PPO):</em> Train a Reward Model $r_\phi(x, y)$ from human pairwise preferences $(y_w \succ y_l \mid x)$ via the Bradley–Terry likelihood $P(y_w \succ y_l) = \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$, then optimize policy $\pi_\theta$ to maximize $\mathbb{E}[r_\phi(x, y)] - \beta\, D_{\text{KL}}(\pi_\theta(y|x) \,\|\, \pi_{\text{ref}}(y|x))$ (the KL penalty prevents reward hacking and mode collapse).</li>
      <li><em>DPO (Direct Preference Optimization, Rafailov et al., 2023):</em> Eliminates the explicit reward model and RL loop altogether by noticing that the optimal KL-constrained RLHF policy satisfies $r(x,y) = \beta \log \frac{\pi^*(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$. Substituting this directly into Bradley–Terry cancels $Z(x)$ and yields a pure supervised classification loss:
        $$
        \mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\log \sigma\!\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right].
        $$
      </li>
    </ul>
  </li>
  <li>
    <strong>RL with Verifiable Rewards (RLVR / GRPO — Reasoning Models):</strong> For math, code, and formal tasks (OpenAI o1/o3, DeepSeek-R1, Gemini Thinking), models are trained via on-policy RL against deterministic verifiers (unit tests, symbolic checkers) rather than noisy neural reward models. This incentivizes long <strong>Chain-of-Thought (CoT)</strong> exploration, self-verification, and backtracking—shifting performance scaling from pretraining parameters alone to <strong>test-time compute</strong>.
  </li>
</ol>

<h4>Modern Inference Stack</h4>
<p>
  Production serving optimizes both latency (Time-To-First-Token &amp; Inter-Token Latency) and throughput: <strong>Continuous Batching</strong> (iteration-level scheduling instead of waiting for the longest sequence in a static batch), <strong>Speculative Decoding</strong> (a tiny draft model or Medusa/EAGLE head proposes $\gamma$ tokens verified in parallel in <em>one</em> target-model forward pass—preserving the exact target distribution losslessly), <strong>FP8 / AWQ / GPTQ quantization</strong> (reducing HBM weight-streaming traffic during memory-bound decode), and <strong>min-$p$ / top-$p$</strong> sampling.
</p>
`
    },
    {
      id: "diffusion-flow-matching",
      title: "5.3 Diffusion Models & Flow Matching: Score Matching, CFG & Rectified Flow",
      summary: "Forward variance-preserving noising, Tweedie's formula & Denoising Score Matching (epsilon, x0, v parameterizations), Classifier-Free Guidance, Rectified Flow / Flow Matching straight-line ODEs, and Latent DiT.",
      html: String.raw`
<p>
  Whereas autoregressive LLMs factorize discrete token sequences left-to-right, continuous generative modeling (images, video, audio, and AlphaFold 3's all-atom 3D coordinates) maps a tractable prior $x_0 \sim \mathcal{N}(0, I)$ to a complex data manifold $x_1 \sim p_{\text{data}}$ via learned stochastic or deterministic differential trajectories.
</p>

<h4>Forward Noising &amp; Denoising Score Matching (DDPM / SDE View)</h4>
<p>
  In DDPM (Ho et al., 2020), a forward Markov chain gradually corrupts data $x_0 \sim p_{\text{data}}$ over $t \in [0, T]$ with variance schedule $\beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^t (1 - \beta_s)$. In closed form, any noisy marginal $x_t$ is sampled directly as:
  $$
  q(x_t \mid x_0) = \mathcal{N}\!\left(\sqrt{\bar{\alpha}_t}\, x_0,\; (1 - \bar{\alpha}_t) I\right),
  \qquad
  x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \quad \epsilon \sim \mathcal{N}(0, I).
  $$
  In continuous time (Song et al., 2021), this is a Variance-Preserving SDE $dx = -\frac{1}{2}\beta(t) x\,dt + \sqrt{\beta(t)}\,dW_t$ whose reverse-time SDE and deterministic <strong>Probability Flow ODE</strong> share identical marginals $p_t(x)$ and depend solely on the <strong>Stein score</strong> $\nabla_{x_t} \log p_t(x_t)$.
</p>

<div class="callout derivation">
  <div class="callout-title">Derivation · Tweedie's Formula &amp; Equivalence of $\epsilon$, $x_0$, and Score Parameterizations</div>
  <p>By Tweedie's identity for a Gaussian convolution $p_t(x_t) = \int \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)I)\, p(x_0)\,dx_0$, the exact score of the noisy marginal is:</p>
  $$
  \nabla_{x_t} \log p_t(x_t) = \mathbb{E}_{q(x_0 \mid x_t)}\!\left[\nabla_{x_t} \log q(x_t \mid x_0)\right] = -\frac{x_t - \sqrt{\bar{\alpha}_t}\,\mathbb{E}[x_0 \mid x_t]}{1 - \bar{\alpha}_t} = -\frac{\mathbb{E}[\epsilon \mid x_t]}{\sqrt{1 - \bar{\alpha}_t}}.
  $$
  <p>Hence, training a network $\epsilon_\theta(x_t, t)$ with unweighted noise-prediction MSE $\mathbb{E}_{t, x_0, \epsilon}[\|\epsilon_\theta(x_t, t) - \epsilon\|_2^2]$ is mathematically equivalent to <strong>Denoising Score Matching</strong>: $\epsilon_\theta(x_t, t) \approx -\sqrt{1 - \bar{\alpha}_t}\,\nabla_{x_t}\log p_t(x_t)$. Converting between $\epsilon$-prediction, clean-data $\hat{x}_0$-prediction, and $v$-prediction ($v = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1-\bar{\alpha}_t}x_0$, which keeps target variance stable across both $t\to 0$ and $t\to T$) is a simple linear algebraic reparameterization.</p>
</div>

<h4>Classifier-Free Guidance (CFG)</h4>
<p>
  To steer generation toward a condition $c$ (text prompt or class label) without training an external noisy classifier, <strong>CFG</strong> (Ho &amp; Salimans, 2021) randomly drops $c \leftarrow \varnothing$ during training (e.g., $10\%$ of steps) so one network learns both conditional $\epsilon_\theta(x_t, c)$ and unconditional $\epsilon_\theta(x_t, \varnothing)$ scores. At inference, extrapolation with guidance scale $w > 1$ amplifies the implicit log-likelihood ratio $\nabla_{x_t} \log p(c \mid x_t) = \nabla_{x_t}\log p(x_t \mid c) - \nabla_{x_t}\log p(x_t)$:
  $$
  \tilde{\epsilon}_\theta(x_t, c) = \epsilon_\theta(x_t, \varnothing) + w \left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing)\right),
  $$
  sampling approximately from $p_t(x_t \mid c) \propto p_t(x_t)\, p_t(c \mid x_t)^w$—sharpening prompt adherence and fidelity at the cost of mode coverage / diversity (or oversaturation if $w$ is excessive).
</p>

<h4>Modern Shift: Flow Matching, Rectified Flow &amp; Latent DiT</h4>
<p>
  Classical DDPM paths curve sharply because the VP-SDE blends nonlinear $(\sqrt{\bar{\alpha}_t}, \sqrt{1-\bar{\alpha}_t})$ schedules toward an origin-centered Gaussian, forcing slow solvers (50–1000 steps) to avoid discretization error. <strong>Flow Matching / Rectified Flow</strong> (Lipman et al., 2022; Liu et al., 2022) replaces SDE schedules with a direct <strong>linear optimal-transport interpolant</strong> between noise $x_0 \sim \mathcal{N}(0, I)$ and data $x_1 \sim p_{\text{data}}$ for $t \in [0, 1]$:
  $$
  x_t = (1 - t)\,x_0 + t\,x_1, \qquad u_t(x_t \mid x_0, x_1) = \frac{dx_t}{dt} = x_1 - x_0.
  $$
  A velocity network $v_\theta(x_t, t)$ is trained via simple conditional regression:
  $$
  \mathcal{L}_{\text{FM}}(\theta) = \mathbb{E}_{t, x_0, x_1}\!\left[\left\|v_\theta(x_t, t) - (x_1 - x_0)\right\|_2^2\right].
  $$
  Even though conditional paths $(x_1 - x_0)$ cross at interior points, taking the conditional expectation $v^*(x_t, t) = \mathbb{E}[x_1 - x_0 \mid x_t]$ yields a deterministic ODE vector field whose trajectories are far straighter than curved DDPM paths (and can be straightened further via <em>reflow</em> or logit-normal $t$-sampling), enabling crisp Euler / midpoint sampling in just <strong>8–28 steps</strong>.
</p>
<p>
  Scale-wise, modern vision/video models (SD3, FLUX, Sora-class architectures) operate inside a compressed <strong>VAE Latent Space</strong> (e.g., $8\times$ spatial downsampling, cutting token count by $64\times$) and replace U-Nets with <strong>Diffusion Transformers (DiT / MMDiT)</strong> conditioned via adaptive LayerNorm zero-init (<code>adaLN-Zero</code>) and joint text–image attention.
</p>

<div class="interactive-lab" data-lab="diffusion-flow"></div>
`
    },
    {
      id: "distillation-quantization",
      title: "5.4 Model Compression: Knowledge Distillation & Quantization Theory",
      summary: "High-temperature KL-to-MSE logit matching proof, uniform quantization noise variance & 6.02 dB/bit SQNR, Straight-Through Estimator for QAT, and Hessian-weighted GPTQ / SmoothQuant / AWQ formulations.",
      html: String.raw`
<p>
  Deploying frontier foundation models under strict latency and memory envelopes combines two orthogonal compression axes: <strong>Knowledge Distillation</strong> transfers dark-knowledge structure from a high-capacity Teacher $f_T$ into a smaller Student $f_S$, while <strong>Quantization</strong> reduces operand bitwidth $b$ to shrink HBM bandwidth traffic and exploit low-precision tensor cores.
</p>

<h4>1. Knowledge Distillation &amp; High-Temperature Logit Matching</h4>
<p>
  Given Teacher logits $z_T \in \mathbb{R}^K$ and Student logits $z_S \in \mathbb{R}^K$, define temperature-scaled probabilities $p_i^{(T)} = \frac{\exp(z_i / T)}{\sum_{j=1}^K \exp(z_j / T)}$ for $T \ge 1$. The standard Hinton et al. (2015) objective blends hard-label Cross-Entropy with $T^2$-rescaled KL divergence:
  $$
  \mathcal{L}_{\text{KD}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}(y, p_S^{(1)}) + \alpha\, T^2\, D_{\text{KL}}\!\left(p_T^{(T)} \,\|\, p_S^{(T)}\right).
  $$
</p>

<div class="callout derivation">
  <div class="callout-title">Derivation · High-Temperature Limit Recovers Logit MSE Matching</div>
  <p>Differentiating the cross-entropy/KL term with respect to Student logit $z_{S,i}$ yields:</p>
  $$
  \frac{\partial D_{\text{KL}}(p_T^{(T)} \| p_S^{(T)})}{\partial z_{S,i}} = \frac{1}{T}\left(p_{S,i}^{(T)} - p_{T,i}^{(T)}\right) = \frac{1}{T}\left(\frac{e^{z_{S,i}/T}}{\sum_j e^{z_{S,j}/T}} - \frac{e^{z_{T,i}/T}}{\sum_j e^{z_{T,j}/T}}\right).
  $$
  <p>For $T \gg \|z\|_\infty$, first-order Taylor expansion $e^{z_i/T} \approx 1 + \frac{z_i}{T}$ gives $\sum_{j=1}^K e^{z_j/T} \approx K + \frac{1}{T}\sum_j z_j$. Under zero-centered logits ($\sum_j z_{S,j} = \sum_j z_{T,j} = 0$), the gradient simplifies asymptotically to:</p>
  $$
  \frac{\partial D_{\text{KL}}}{\partial z_{S,i}} \approx \frac{1}{T}\left(\frac{1 + z_{S,i}/T}{K} - \frac{1 + z_{T,i}/T}{K}\right) = \frac{1}{K\,T^2}\left(z_{S,i} - z_{T,i}\right).
  $$
  <p><strong>Key consequences:</strong> (1) Multiplying KL loss by $T^2$ keeps gradient magnitude invariant as $T$ increases; (2) in the high-$T$ limit, temperature-scaled KL distillation is mathematically identical to $\ell_2$ regression in logit space, explaining why soft targets pass full negative-logit similarity geometry rather than only $\arg\max$ decisions.</p>
</div>

<p>
  For modern LLMs without accessible teacher logits (or differing tokenizers), <em>sequence-level distillation</em> draws teacher completions $\tilde{y} \sim p_T(\cdot \mid x)$—minimizing $\mathbb{E}_{x,\,\tilde{y}\sim p_T}[-\log p_S(\tilde{y} \mid x)]$, which corresponds to mode-covering forward KL over the autoregressive sequence manifold.
</p>

<h4>2. Uniform Affine Quantization Error &amp; SQNR</h4>
<p>
  Uniform $b$-bit affine quantization partitions $[x_{\min}, x_{\max}]$ with step size $s = \frac{x_{\max} - x_{\min}}{2^b - 1}$ and integer zero-point $z = \operatorname{round}(-x_{\min}/s)$:
  $$
  q = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{x}{s}\right) + z,\; 0,\; 2^b - 1\right), \qquad \hat{x} = s\,(q - z).
  $$
  Within the unsaturated interior, the rounding error $e = \hat{x} - x$ is approximately distributed as $e \sim \operatorname{Unif}(-s/2,\, s/2)$, yielding quantization noise variance $\sigma_e^2 = \int_{-s/2}^{s/2} \frac{e^2}{s}\,de = \frac{s^2}{12}$. Since $s = \Delta / (2^b - 1)$ for dynamic range $\Delta = x_{\max} - x_{\min}$, the <strong>Signal-to-Quantization-Noise Ratio (SQNR)</strong> obeys the classic $6\text{ dB/bit}$ law:
  $$
  \text{SQNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\mathbb{E}[x^2]}{\sigma_e^2}\right) \approx 20\log_{10}(2^b - 1) + 10\log_{10}\!\left(\frac{12\,\mathbb{E}[x^2]}{\Delta^2}\right) \approx 6.02\, b + c\text{ dB}.
  $$
  Hence every saved bit reduces SQNR by ~6 dB, and outliers inflating $\Delta$ collapse effective bit resolution—explaining why per-channel and fine-grained group-wise ($g=64\text{ or }128$) scales are vital at 4 bits.
</p>

<h4>3. QAT Straight-Through Estimator (STE) &amp; Modern LLM PTQ</h4>
<ul>
  <li><strong>QAT via STE &amp; LSQ:</strong> Because $\frac{\partial}{\partial u}\operatorname{round}(u) = 0$ almost everywhere, Quantization-Aware Training replaces the rounding Jacobian inside backpropagation with the identity over the unclipped interval (the <strong>Straight-Through Estimator</strong>): $\frac{\partial \hat{x}}{\partial x} \approx \mathbf{1}_{x \in [x_{\min}, x_{\max}]}$, while jointly learning step size $s$ (Learned Step Size Quantization, LSQ).</li>
  <li><strong>GPTQ (Hessian-Weighted Output Reconstruction):</strong> Formulates layer-wise PTQ over calibration activations $X \in \mathbb{R}^{d_{\text{in}} \times N}$ as $\arg\min_{\hat{W}} \|W X - \hat{W} X\|_F^2$. Each row decouples with exact quadratic Hessian $H = 2XX^\top$. When quantizing column $q$, GPTQ updates unquantized weights $F$ via Cholesky inverse $H^{-1}$ to cancel rounding error:
    $$
    \delta_F = -\frac{w_q - \operatorname{quant}(w_q)}{[H^{-1}]_{qq}} \left(H^{-1}\right)_{F, q}.
    $$
  </li>
  <li><strong>SmoothQuant (Activation-to-Weight Outlier Migration):</strong> Transformer activations exhibit systematic channel-wise outliers ($100\times$ median) that break INT8 activation quantization. SmoothQuant inserts mathematically equivalent diagonal scaling $Y = (X \operatorname{diag}(s)^{-1})(\operatorname{diag}(s) W)$ with migration factor $s_j = \frac{\max(|X_j|)^\alpha}{\max(|W_j|)^{1-\alpha}}$ ($\alpha \approx 0.5$), shifting quantization difficulty into smoother weights.</li>
  <li><strong>AWQ (Activation-Aware Weight Quantization):</strong> Observes that protecting just the top $\sim 1\%$ salient weight channels (those multiplying the largest input activation magnitudes $\|X_j\|$) via per-channel scaling preserves 4-bit LLM perplexity without overfitting to small calibration sets or requiring backprop.</li>
</ul>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener noreferrer">Attention Is All You Need</a>; Dao (2023), <a href="https://arxiv.org/abs/2307.08691" target="_blank" rel="noopener noreferrer">FlashAttention-2</a></li>
    <li>Hoffmann et al. (2022), <a href="https://arxiv.org/abs/2203.15556" target="_blank" rel="noopener noreferrer">Chinchilla</a>; Rafailov et al. (2023), <a href="https://arxiv.org/abs/2305.18290" target="_blank" rel="noopener noreferrer">DPO</a>; Ho et al. (2020), <a href="https://arxiv.org/abs/2006.11239" target="_blank" rel="noopener noreferrer">DDPM</a>; Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747" target="_blank" rel="noopener noreferrer">Flow Matching</a></li>
    <li>Hinton et al. (2015), <a href="https://arxiv.org/abs/1503.02531" target="_blank" rel="noopener noreferrer">Distilling the Knowledge in a Neural Network</a>; Xiao et al. (2022), <a href="https://arxiv.org/abs/2211.10438" target="_blank" rel="noopener noreferrer">SmoothQuant</a></li>
    <li>Frantar et al. (2022), <a href="https://arxiv.org/abs/2210.17323" target="_blank" rel="noopener noreferrer">GPTQ</a>; Lin et al. (2023), <a href="https://arxiv.org/abs/2306.00978" target="_blank" rel="noopener noreferrer">AWQ</a>; Dettmers et al. (2023), <a href="https://arxiv.org/abs/2305.14314" target="_blank" rel="noopener noreferrer">QLoRA</a></li>
  </ul>
</div>
`
    }
  ]
});
