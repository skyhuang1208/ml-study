window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "transformers-llms",
  number: "05",
  title: "Transformers, Large Language Models & Diffusion Models",
  subtitle: "How Self-Attention works, Encoder vs. Decoder architectures, LLM pretraining & alignment (SFT, RLHF/DPO, LoRA, RAG), Diffusion & Flow Matching, and Knowledge Distillation & Quantization.",
  readingTime: "26 min",
  sections: [
    {
      id: "transformer-deep-dive",
      title: "5.1 How Transformers Work: Embeddings, Self-Attention & KV Cache",
      summary: "Why Transformers replaced RNNs, tokenization and positional encoding, the Q/K/V self-attention mechanism, Multi-Head Attention, Encoder vs. Decoder models, and KV Caching.",
      html: String.raw`
<h4>Why Transformers Replaced RNNs</h4>
<p>
  Before 2017, sequence models like RNNs and LSTMs read text one word at a time from left to right—slow to train on GPUs because steps couldn't run in parallel, and prone to forgetting earlier words in long paragraphs. Introduced in <em>"Attention Is All You Need"</em> (Vaswani et al., 2017), the <strong>Transformer</strong> drops recurrence completely and lets every token look directly at every other token <strong>in parallel</strong>.
</p>

<h4>Step-by-Step Through a Transformer</h4>
<ol>
  <li><strong>Tokenization &amp; Embeddings:</strong> Text is split into common subword pieces called <em>tokens</em> (using BPE or WordPiece). Each token ID is looked up in an embedding table to turn it into a dense vector of size $d_{\text{model}}$.</li>
  <li><strong>Positional Encoding:</strong> Because Self-Attention compares all tokens simultaneously, it has no built-in sense of word order ("dog bites man" vs. "man bites dog"). Positional information is injected into each token—originally via sine/cosine waves added to embeddings, and in modern LLMs via <strong>RoPE (Rotary Position Embeddings)</strong>, which rotates vectors by token position so attention naturally sees relative distance between words.</li>
  <li><strong>Self-Attention ($Q, K, V$):</strong> Think of Self-Attention like a soft database lookup inside the sentence. Each token creates three vectors by multiplying its embedding by learned matrices:
    <ul>
      <li><strong>Query ($Q$):</strong> What information this token is looking for (e.g., the pronoun <em>"it"</em> looking for the noun it refers to).</li>
      <li><strong>Key ($K$):</strong> What each token advertises it is about (<em>"animal"</em>, <em>"street"</em>).</li>
      <li><strong>Value ($V$):</strong> The actual content vector to pass forward if selected.</li>
    </ul>
    Attention scores how well every Query matches every Key, turns scores into probabilities summing to $1$ via Softmax, and takes a weighted sum of Values:
    $$
    \operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M_{\text{mask}}\right) V.
    $$
    <em>Why divide by $\sqrt{d_k}$?</em> Without scaling, dot products grow large when vector size $d_k$ is big, pushing Softmax into extreme $0/1$ values where gradients vanish.</li>
  <li><strong>Multi-Head Attention:</strong> Instead of doing attention once, Transformers split vectors across $h$ parallel <em>heads</em> (e.g., 32 heads). One head can track grammar, another resolves pronouns, and another looks at surrounding topic words—all at once.</li>
  <li><strong>Feed-Forward Network + Add &amp; Norm:</strong> After tokens exchange context via Attention, each token passes independently through a small 2-layer MLP (Feed-Forward Network) to transform features, wrapped with Residual Skip Connections and LayerNorm/RMSNorm.</li>
</ol>

<div class="prose-with-aside">
  <div class="prose-main">
    <h4>Encoder vs. Decoder vs. Encoder–Decoder</h4>
    <div class="table-wrap">
      <table>
        <thead>
          <tr><th>Family</th><th>How Attention Sees Tokens</th><th>Best For &amp; Examples</th></tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>Encoder-Only</strong></td>
            <td><strong>Bidirectional:</strong> Every token sees all tokens left &amp; right.</td>
            <td>Text classification, embeddings, search/RAG retrieval (<strong>BERT, RoBERTa</strong>).</td>
          </tr>
          <tr>
            <td><strong>Decoder-Only</strong></td>
            <td><strong>Causal (left-to-right):</strong> Each token only sees earlier tokens.</td>
            <td>Text generation, chat, coding, reasoning (<strong>GPT, Claude, Gemini, Llama</strong>).</td>
          </tr>
          <tr>
            <td><strong>Encoder–Decoder</strong></td>
            <td>Encoder reads input bidirectionally; Decoder generates output and attends back via Cross-Attention.</td>
            <td>Translation, speech-to-text, summarization (<strong>Original Transformer, T5, Whisper</strong>).</td>
          </tr>
        </tbody>
      </table>
    </div>

    <h4>Parallel Masked Training &amp; KV Cache at Inference</h4>
    <ul>
      <li><strong>Causal Masking (Training):</strong> Even though an LLM outputs one word at a time in chat, training runs all tokens of a sentence in <em>one parallel matrix multiply</em>. Setting upper-triangle scores in $M_{\text{mask}}$ to $-\infty$ ensures Softmax assigns $0$ weight to future tokens so no token can cheat by peeking ahead.</li>
      <li><strong>KV Cache (Fast Generation):</strong> When generating token 501, the Key and Value vectors for tokens $1\text{–}500$ haven't changed! Storing them in GPU memory (the <strong>KV Cache</strong>) avoids recomputing the whole prompt on every single new word. Techniques like <strong>Grouped-Query Attention (GQA)</strong> (sharing $K, V$ across groups of query heads) and <strong>FlashAttention</strong> (tiling attention in fast GPU SRAM) keep memory usage and latency low on long prompts.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Transformer Decoder Block</div>
    <svg viewBox="0 0 300 185" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Modern Transformer decoder block">
      <style>
        .tb-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .tb-a { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; rx: 6; }
        .tb-t { font-family: var(--font-mono); font-size: 10px; fill: var(--ink); }
      </style>
      <rect x="45" y="10" width="210" height="24" class="tb-b"/><text x="150" y="25" text-anchor="middle" class="tb-t">Norm → Masked Self-Attention</text>
      <rect x="45" y="44" width="210" height="22" class="tb-a"/><text x="150" y="59" text-anchor="middle" class="tb-t">+ Residual Skip</text>
      <rect x="45" y="76" width="210" height="24" class="tb-b"/><text x="150" y="91" text-anchor="middle" class="tb-t">Norm → Feed-Forward MLP</text>
      <rect x="45" y="110" width="210" height="22" class="tb-a"/><text x="150" y="125" text-anchor="middle" class="tb-t">+ Residual Skip</text>
      <rect x="45" y="144" width="210" height="24" class="tb-b"/><text x="150" y="159" text-anchor="middle" class="tb-t">Linear + Softmax → Next Token</text>
    </svg>
    <div class="diagram-caption">This block repeats $N$ times (e.g., 32–80 layers) in standard Decoder LLMs.</div>
  </aside>
</div>

<div class="interactive-lab" data-lab="attention-kv"></div>
`
    },
    {
      id: "llm-architecture-training-qa",
      title: "5.2 Large Language Models: Training, Adaptation (RAG & LoRA) & Decoding",
      summary: "The 3 LLM training stages (Pretraining, SFT, RLHF/DPO), choosing between Prompting, RAG, and LoRA fine-tuning, and decoding/serving basics (Temperature, Top-p, Quantization).",
      html: String.raw`
<h4>How an LLM Is Trained: From Raw Text to Chat Assistant</h4>
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      A raw pretrained model is just an autocomplete engine—ask it a question and it might respond with five more similar questions. Turning it into a helpful assistant takes three standard stages:
    </p>
    <ol>
      <li><strong>Pretraining (Self-Supervised Learning):</strong> Feed trillions of tokens from web text, books, and code and train the model strictly on <strong>next-token prediction</strong> (Cross-Entropy loss). This builds world knowledge, grammar, and reasoning patterns into a <em>Base Model</em>.</li>
      <li><strong>Supervised Fine-Tuning (SFT / Instruction Tuning):</strong> Train on thousands to millions of curated <code>(user prompt, ideal assistant answer)</code> examples using Cross-Entropy loss only on the assistant's words. Now the model follows instructions and answers in a helpful chat format.</li>
      <li><strong>Preference Alignment (RLHF / DPO):</strong> Have humans or judges rank pairs of model outputs (<em>better</em> vs. <em>worse</em>) for helpfulness, accuracy, and safety.
        <ul>
          <li><strong>RLHF (PPO):</strong> Trains a separate Reward Model on those rankings, then uses Reinforcement Learning to push the LLM toward higher-scoring answers while a KL-divergence check keeps it from drifting into nonsense.</li>
          <li><strong>DPO (Direct Preference Optimization):</strong> Skips the separate reward model and optimizes preference pairs directly with a simple supervised loss.</li>
        </ul>
      </li>
    </ol>
    <p class="muted">
      <strong>Reasoning models note:</strong> Newer reasoning LLMs (OpenAI o1/o3, DeepSeek-R1) add a 4th RL stage (e.g., <strong>GRPO</strong>) using automatic math/code correctness checkers so models learn to think step-by-step and self-correct.
    </p>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">LLM Training Pipeline</div>
    <svg viewBox="0 0 300 170" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Pretrain to SFT to RLHF/DPO to Reasoning RL">
      <style>
        .lp-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .lp-hi { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.4; rx: 6; }
        .lp-t { font-family: var(--font-mono); font-size: 9.8px; fill: var(--ink); }
      </style>
      <rect x="30" y="10" width="240" height="28" class="lp-b"/><text x="150" y="28" text-anchor="middle" class="lp-t">1. Pretraining (Next-token prediction)</text>
      <rect x="30" y="50" width="240" height="28" class="lp-b"/><text x="150" y="68" text-anchor="middle" class="lp-t">2. SFT (Instruction &amp; chat pairs)</text>
      <rect x="30" y="90" width="240" height="28" class="lp-b"/><text x="150" y="108" text-anchor="middle" class="lp-t">3. Alignment (RLHF / DPO rankings)</text>
      <rect x="30" y="130" width="240" height="28" class="lp-hi"/><text x="150" y="148" text-anchor="middle" class="lp-t">4. Verifiable RL (Math / Code CoT)</text>
    </svg>
    <div class="diagram-caption">Each stage shapes raw language fluency into reliable instruction-following and reasoning.</div>
  </aside>
</div>

<h4>Adapting an LLM for Real Applications: Prompting vs. RAG vs. LoRA</h4>
<p>
  In industry ML, you rarely pretrain from scratch. Instead, choose the simplest adaptation method that solves your problem:
</p>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Approach</th><th>How It Works</th><th>Best Used When…</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Prompt Engineering &amp; Few-Shot</strong></td>
        <td>Write clear system instructions and include 2–5 worked input/output examples directly in the prompt.</td>
        <td>Always start here. Zero training cost; fast iteration; solves 80% of tasks.</td>
      </tr>
      <tr>
        <td><strong>RAG (Retrieval-Augmented Generation)</strong></td>
        <td>Convert private/fresh documents into embeddings in a vector DB. At query time, retrieve top-$k$ matching chunks and paste them into the prompt as context.</td>
        <td>You need up-to-date facts, private company docs, citations, or lower hallucination—without retraining weights.</td>
      </tr>
      <tr>
        <td><strong>Fine-Tuning with LoRA (PEFT)</strong></td>
        <td>Freeze the large base weights $W$ and train tiny low-rank adapter matrices ($\Delta W = B A$, often $&lt;1\%$ of parameters).</td>
        <td>You need consistent style, strict output formatting, domain jargon, or distilling a big model into a fast small one on a single GPU.</td>
      </tr>
    </tbody>
  </table>
</div>

<h4>Decoding, Sampling &amp; Deployment Basics</h4>
<ul>
  <li><strong>Temperature ($T$):</strong> Scales logits before Softmax ($\operatorname{softmax}(z / T)$). $T = 0$ (greedy) always picks the top token (best for code/factual extraction); $T = 0.7\text{–}1.0$ adds variety for writing and brainstorming.</li>
  <li><strong>Top-$k$ &amp; Top-$p$ (Nucleus Sampling):</strong> Prevent weird low-probability words from being picked. <em>Top-$k$</em> keeps only the top $k$ words; <em>Top-$p$</em> (e.g., $p=0.9$) keeps the smallest set of top words whose probabilities add up to $90\%$.</li>
  <li><strong>Quantization &amp; MoE:</strong> Quantization shrinks weights from 16-bit floats (FP16/BF16) down to <strong>INT8 or INT4</strong> so large models fit on consumer GPUs with minimal quality loss. Many frontier models also use <strong>Mixture of Experts (MoE)</strong>—routing each token to only a fraction of sub-networks so the model has huge knowledge capacity while staying fast at inference.</li>
</ul>
`
    },
    {
      id: "diffusion-flow-matching",
      title: "5.3 Diffusion Models & Flow Matching",
      summary: "Intuitive forward noising and reverse denoising, why Stable Diffusion compresses into VAE latents, text conditioning with Classifier-Free Guidance, and Flow Matching.",
      html: String.raw`
<h4>What Are Diffusion Models?</h4>
<p>
  While LLMs generate discrete text tokens one by one, continuous media (images, audio, video) work better with iterative refinement. <strong>Diffusion Models</strong> learn to turn pure random Gaussian static into sharp, realistic images over multiple denoising steps—avoiding the unstable adversarial training ("mode collapse") of GANs while producing far sharper details than basic VAEs.
</p>

<h4>How Diffusion Works (Forward Noising → Reverse Denoising)</h4>
<ol>
  <li><strong>Forward Process (Adding Noise):</strong> Start with a clean training image $x_0$ and slowly mix in small amounts of Gaussian noise over $T$ steps (e.g., $1000$) until the image becomes pure random static $x_T$. This step needs no neural network at all.</li>
  <li><strong>Reverse Process (Learning to Denoise):</strong> Train a neural network $\epsilon_\theta(x_t, t)$ (traditionally a <strong>U-Net</strong>, or increasingly a <strong>Diffusion Transformer / DiT</strong>) to look at a noisy image $x_t$ at noise level $t$ and predict the noise $\epsilon$ that was added:
    $$
    \mathcal{L}_{\text{DM}} = \mathbb{E}\!\left[\left\|\epsilon - \epsilon_\theta(x_t, t)\right\|_2^2\right].
    $$
    At generation time, start from pure random noise and repeatedly subtract a small fraction of the predicted noise step-by-step until a crisp image emerges.</li>
</ol>

<h4>Making It Fast &amp; Controllable in Practice</h4>
<ul>
  <li><strong>Latent Diffusion (Stable Diffusion):</strong> Denoising every pixel of a $1024\times 1024$ RGB image directly is huge and slow. Instead, Latent Diffusion uses a pretrained <strong>VAE encoder</strong> to compress the image into a tiny latent grid (e.g., $8\times$ smaller per side), runs all denoising steps in that fast latent space, and runs the VAE decoder once at the end.</li>
  <li><strong>Text Conditioning &amp; Classifier-Free Guidance (CFG):</strong> Text prompts are encoded (by CLIP or T5) and fed into the denoiser via cross-attention. <strong>CFG</strong> compares the model's prediction <em>with</em> your prompt against its prediction with an <em>empty prompt</em> and pushes further in the prompt's direction:
    $$
    \tilde{\epsilon}_\theta(x_t, c) = \epsilon_\theta(x_t, \varnothing) + w\left(\epsilon_\theta(x_t, c) - \epsilon_\theta(x_t, \varnothing)\right),
    $$
    where guidance scale $w &gt; 1$ (typically $5\text{–}8$) trades a bit of variety for much stronger prompt adherence and sharpness.</li>
  <li><strong>Modern Upgrade — Flow Matching (SD3, FLUX):</strong> Standard diffusion paths curve slightly through high-dimensional space, often needing 30–50 steps. <strong>Flow Matching (Rectified Flow)</strong> interpolates straight between pure noise $x_0$ and clean data $x_1$ as $x_t = (1 - t)x_0 + t x_1$ and trains the network to predict the straight-line velocity $(x_1 - x_0)$. Straighter trajectories mean high-quality generation in just <strong>10–25 steps</strong>.</li>
</ul>

<div class="interactive-lab" data-lab="diffusion-flow"></div>
`
    },
    {
      id: "distillation-quantization",
      title: "5.4 Model Compression: Knowledge Distillation & Quantization",
      summary: "Shrinking models for fast, cheap deployment: Teacher-Student Knowledge Distillation (soft labels & synthetic data), PTQ vs. QAT quantization, and practical formats (FP8, INT8, AWQ, GPTQ, GGUF, QLoRA).",
      html: String.raw`
<h4>Why Compress Models?</h4>
<p>
  Frontier models are expensive to serve in production—burning GPU memory and slowing down per-token latency. Two complementary compression techniques solve this cleanly and stack well together: <strong>Knowledge Distillation</strong> shrinks <em>how many parameters</em> the model has (training a smaller model to mimic a large one), while <strong>Quantization</strong> shrinks <em>how many bits</em> each parameter uses (storing weights and/or activations in 8-bit or 4-bit formats instead of 16-bit floats).
</p>

<h4>1. Knowledge Distillation (Teacher → Student)</h4>
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      Instead of training a small <strong>Student</strong> network solely on hard ground-truth labels (like <code>[cat=1, dog=0, car=0]</code>), <strong>Knowledge Distillation</strong> (Hinton et al., 2015) uses a large pre-trained <strong>Teacher</strong> model's output probabilities—called <strong>soft labels</strong> (e.g., <code>[cat=0.80, dog=0.19, car=0.01]</code>). That subtle "<em>dark knowledge</em>" teaches the Student which classes look similar, giving far richer supervision per training example.
    </p>
    <p>
      To reveal those relative probabilities clearly instead of letting the top class saturate near $1.0$, logits $z_i$ are divided by a <strong>Temperature $T &gt; 1$</strong> inside Softmax, and the Student minimizes a weighted mix of ground-truth Cross-Entropy and Teacher–Student KL divergence:
      $$
      p_i^{(T)} = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}},
      \qquad
      \mathcal{L}_{\text{KD}} = (1 - \alpha)\,\mathcal{L}_{\text{CE}}(y, p_S) + \alpha\, T^2\, D_{\text{KL}}\!\left(p_T^{(T)} \,\|\, p_S^{(T)}\right).
      $$
      <em>(Multiplying by $T^2$ keeps gradient magnitudes balanced when temperature scaling shrinks logit gradients by $1/T^2$.)</em>
    </p>
    <ul>
      <li><strong>Logit / Response Distillation:</strong> Match the Teacher's softened output probabilities directly (classic approach used by <em>DistilBERT</em>).</li>
      <li><strong>Feature / Hidden-State Distillation:</strong> Align intermediate layer embeddings or attention maps when Teacher and Student have compatible shapes.</li>
      <li><strong>Synthetic-Data / Sequence Distillation (Most Common for LLMs):</strong> Often you can't access a closed Teacher's logits at all—so you prompt a huge frontier model (or reasoning model) to generate high-quality answers and Chain-of-Thought explanations, then run standard <strong>SFT</strong> on a fast 7B–8B Student model.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Teacher–Student Distillation</div>
    <svg viewBox="0 0 300 180" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Knowledge distillation teacher student soft labels flow">
      <style>
        .kd-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .kd-a { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; rx: 6; }
        .kd-hi { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.4; rx: 6; }
        .kd-t { font-family: var(--font-mono); font-size: 9.8px; fill: var(--ink); }
        .kd-l { stroke: var(--ink-muted); stroke-width: 1.4; fill: none; }
      </style>
      <rect x="20" y="14" width="118" height="34" class="kd-a"/><text x="79" y="35" text-anchor="middle" class="kd-t">Teacher (Large)</text>
      <rect x="162" y="14" width="118" height="34" class="kd-hi"/><text x="221" y="35" text-anchor="middle" class="kd-t">Student (Small)</text>
      <rect x="20" y="70" width="118" height="30" class="kd-b"/><text x="79" y="89" text-anchor="middle" class="kd-t">Soft Probs (T &gt; 1)</text>
      <rect x="162" y="70" width="118" height="30" class="kd-b"/><text x="221" y="89" text-anchor="middle" class="kd-t">Soft + Hard Probs</text>
      <rect x="42" y="124" width="216" height="36" class="kd-b"/>
      <text x="150" y="140" text-anchor="middle" class="kd-t">Distillation Loss =</text>
      <text x="150" y="153" text-anchor="middle" class="kd-t">α·KL(Teacher∥Student) + (1−α)·CE</text>
      <line x1="79" y1="48" x2="79" y2="70" class="kd-l"/>
      <line x1="221" y1="48" x2="221" y2="70" class="kd-l"/>
      <line x1="79" y1="100" x2="105" y2="124" class="kd-l"/>
      <line x1="221" y1="100" x2="195" y2="124" class="kd-l"/>
    </svg>
    <div class="diagram-caption">Soft teacher probabilities transfer class relationships that one-hot labels throw away.</div>
  </aside>
</div>

<h4>2. Quantization (Storing Weights &amp; Activations in Fewer Bits)</h4>
<p>
  Models normally train in 16-bit floats (<code>FP16</code> or <code>BF16</code>, 2 bytes per parameter). <strong>Quantization</strong> maps continuous weights onto compact integer grids (8-bit or 4-bit) using a simple linear affine rule with a <strong>scale factor $s$</strong> and optional <strong>zero-point offset $z$</strong>:
  $$
  q = \operatorname{round}\!\left(\frac{x}{s}\right) + z, \qquad \hat{x} = s\,(q - z).
  $$
  Why it helps LLMs especially: autoregressive decoding is <strong>memory-bandwidth bound</strong>—reading smaller 4-bit weights from GPU VRAM can speed up single-user token generation by $2\text{–}3\times$ while fitting a 70B model onto 1–2 GPUs!
</p>
<ul>
  <li><strong>Granularity &amp; Symmetry:</strong> <em>Symmetric</em> quantization centers at $z = 0$ (fast integer math). Rather than using one scale for an entire tensor (<em>per-tensor</em>), production quantizers compute a separate scale <em>per output channel</em> or <em>per small weight block</em> (e.g., group size 64 or 128) so one large weight doesn't crush precision for the whole matrix.</li>
  <li><strong>PTQ vs. QAT:</strong>
    <ul>
      <li><strong>PTQ (Post-Training Quantization):</strong> Compress an already-trained model using no data or a tiny ~128-sample calibration set. Fast (minutes) and standard for <strong>FP8, INT8, and 4-bit LLM serving</strong>.</li>
      <li><strong>QAT (Quantization-Aware Training):</strong> Simulate rounding noise inside the forward pass during training/fine-tuning so weights adapt to low precision. Extra training cost, essential when pushing down to ultra-low 2–3 bit weights or small edge CNNs.</li>
    </ul>
  </li>
</ul>

<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Precision / Format</th><th>Memory per Param</th><th>How It Works &amp; Where to Use It</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>FP16 / BF16</strong></td>
        <td>2.0 bytes (16-bit)</td>
        <td>Baseline training and lossless serving (a 7B model takes ~14 GB VRAM before KV cache).</td>
      </tr>
      <tr>
        <td><strong>FP8</strong> (E4M3 / E5M2)</td>
        <td>1.0 byte (8-bit)</td>
        <td>Native hardware Tensor Core speedup on H100/Ada/Blackwell GPUs; nearly indistinguishable from BF16 accuracy for LLM serving.</td>
      </tr>
      <tr>
        <td><strong>INT8</strong><br><span class="mono-dim">SmoothQuant / LLM.int8()</span></td>
        <td>1.0 byte (8-bit)</td>
        <td>Cuts weight memory $2\times$. Handles rare huge LLM activation outliers by either keeping outlier channels in FP16 (<code>LLM.int8()</code>) or smoothly rescaling outlier variance into weights (<code>SmoothQuant</code>).</td>
      </tr>
      <tr>
        <td><strong>INT4</strong><br><span class="mono-dim">AWQ / GPTQ / GGUF</span></td>
        <td>~0.5 bytes (4-bit)</td>
        <td>Cuts VRAM ~$3.5\text{–}4\times$ (7B fits in ~4.5 GB). <strong>GPTQ</strong> sequentially quantizes weights and compensates rounding errors on remaining weights; <strong>AWQ</strong> protects the ~1% most important weight channels driven by large activations; <strong>GGUF</strong> (<code>Q4_K_M</code>) is the popular format for <code>llama.cpp</code> / CPU / Apple Silicon.</td>
      </tr>
      <tr>
        <td><strong>QLoRA (NF4 + LoRA)</strong></td>
        <td>~0.5 bytes base + 16-bit adapters</td>
        <td>Freezes the base model in 4-bit NormalFloat (<strong>NF4</strong>, spaced for bell-curve weights) and trains tiny 16-bit LoRA adapters on top—letting you fine-tune a 65B/70B model on one 48 GB GPU.</td>
      </tr>
    </tbody>
  </table>
</div>

<p class="muted">
  <strong>Rule of thumb:</strong> Quantize first (<strong>FP8</strong> or <strong>4-bit AWQ/GGUF</strong>) when you want fast VRAM/throughput savings with zero retraining. Use <strong>Distillation</strong> when even a quantized large model has too many sequential layers or latency for your budget—or stack both (distill a 70B teacher into an 8B student, then serve the 8B student in FP8 or INT4!).
</p>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Vaswani et al. (2017), <a href="https://arxiv.org/abs/1706.03762" target="_blank" rel="noopener noreferrer">Attention Is All You Need</a> · Hu et al. (2021), <a href="https://arxiv.org/abs/2106.09685" target="_blank" rel="noopener noreferrer">LoRA</a> · Lewis et al. (2020), <a href="https://arxiv.org/abs/2005.11401" target="_blank" rel="noopener noreferrer">RAG</a></li>
    <li>Ouyang et al. (2022), <a href="https://arxiv.org/abs/2203.02155" target="_blank" rel="noopener noreferrer">InstructGPT</a> · Rafailov et al. (2023), <a href="https://arxiv.org/abs/2305.18290" target="_blank" rel="noopener noreferrer">DPO</a> · Ho et al. (2020), <a href="https://arxiv.org/abs/2006.11239" target="_blank" rel="noopener noreferrer">DDPM</a> · Lipman et al. (2022), <a href="https://arxiv.org/abs/2210.02747" target="_blank" rel="noopener noreferrer">Flow Matching</a></li>
    <li>Hinton et al. (2015), <a href="https://arxiv.org/abs/1503.02531" target="_blank" rel="noopener noreferrer">Distilling the Knowledge in a Neural Network</a> · Xiao et al. (2022), <a href="https://arxiv.org/abs/2211.10438" target="_blank" rel="noopener noreferrer">SmoothQuant</a></li>
    <li>Frantar et al. (2022), <a href="https://arxiv.org/abs/2210.17323" target="_blank" rel="noopener noreferrer">GPTQ</a> · Lin et al. (2023), <a href="https://arxiv.org/abs/2306.00978" target="_blank" rel="noopener noreferrer">AWQ</a> · Dettmers et al. (2023), <a href="https://arxiv.org/abs/2305.14314" target="_blank" rel="noopener noreferrer">QLoRA</a></li>
    <li><em>Full high-temperature KL-to-MSE proof, SQNR math &amp; Hessian GPTQ update:</em> <a href="advanced.html#distillation-quantization">Advanced Math &amp; Theory → Module 05</a></li>
  </ul>
</div>
`
    }
  ]
});