window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "reinforcement-learning",
  number: "06",
  title: "Reinforcement Learning: MDPs to Deep RL & LLM Post-Training",
  subtitle: "Value/Q/Advantage intuition, why neural RL diverges, DQN & Policy Gradients, PPO & SAC in practice, and how GRPO trains reasoning LLMs.",
  readingTime: "18 min",
  sections: [
    {
      id: "mdp-bellman-foundations",
      title: "6.1 MDP & Bellman Foundations",
      summary: "States, actions, discounted returns, Value vs. Q vs. Advantage intuition, Bellman backups, and the main families of RL algorithms.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      Reinforcement Learning models sequential decision-making as a Markov Decision Process $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$: at state $s_t \in \mathcal{S}$, an agent picks action $a_t \in \mathcal{A}$ from policy $\pi(a_t \mid s_t)$, transitions to $s_{t+1}$ via dynamics $P$, and receives reward $r_t$. Discount factor $\gamma \in [0, 1)$ keeps infinite-horizon returns finite and prioritizes near-term rewards.
    </p>
    <ul>
      <li><strong>State Value $V^\pi(s)$:</strong> Expected discounted future return starting from state $s$ and following policy $\pi$.</li>
      <li><strong>Action Value $Q^\pi(s, a)$:</strong> Expected return if we take action $a$ in state $s$ first, then follow $\pi$ afterward.</li>
      <li><strong>Advantage $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$:</strong> Measures how much <em>better or worse</em> action $a$ is compared to the policy's average behavior in state $s$ (so $\mathbb{E}_{a\sim\pi}[A^\pi(s,a)] = 0$). Using Advantage instead of raw return is one of the biggest variance-reduction wins in Deep RL.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Agent–Environment Loop</div>
    <svg viewBox="0 0 300 140" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="RL Agent Environment MDP loop">
      <style>
        .rl-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.4; rx: 7; }
        .rl-a { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; rx: 7; }
        .rl-t { font-family: var(--font-mono); font-size: 10.5px; fill: var(--ink); }
      </style>
      <rect x="85" y="12" width="130" height="34" class="rl-a"/><text x="150" y="33" text-anchor="middle" class="rl-t">Agent (Policy π_θ)</text>
      <rect x="85" y="92" width="130" height="34" class="rl-b"/><text x="150" y="113" text-anchor="middle" class="rl-t">Environment (P, R)</text>
      <path d="M 215 29 L 260 29 L 260 109 L 215 109" stroke="var(--accent)" stroke-width="1.6" fill="none"/>
      <path d="M 85 109 L 40 109 L 40 29 L 85 29" stroke="var(--teal)" stroke-width="1.6" fill="none"/>
      <text x="268" y="72" class="rl-t" fill="var(--accent)">a_t</text>
      <text x="12" y="72" class="rl-t" fill="var(--teal)">s_t, r_t</text>
    </svg>
    <div class="diagram-caption">Unlike supervised learning, actions $a_t$ change future states $s_{t+1}$, creating non-i.i.d. feedback loops.</div>
  </aside>
</div>
<p>
  <strong>Bellman Equations (Recursive Consistency):</strong> Today's value equals the immediate reward plus the discounted value of the next state:
  $$
  V^\pi(s) = \mathbb{E}_{a \sim \pi,\, s' \sim P}\!\left[r(s,a,s') + \gamma V^\pi(s')\right].
  $$
  Dynamic programming and Temporal-Difference (TD) learning iteratively bootstrap this one-step consistency toward the optimal value $V^*$.
</p>
<p>
  <strong>Main RL Families:</strong> (1) <em>Value-based</em> (learn $Q$, act greedily: DQN); (2) <em>Policy-based</em> (optimize $\pi_\theta$ directly: REINFORCE); (3) <em>Actor–Critic</em> (combine a learned actor $\pi_\theta$ with a learned critic $V_\phi$ or $Q_\phi$: PPO, SAC); (4) <em>Model-based</em> (learn a world simulator to plan inside: DreamerV3, MuZero); and (5) <em>Offline RL</em> (learn from static logs without environment interaction: IQL, CQL).
</p>
<p>
  <em>For the Banach contraction proof of Bellman optimality, see <a href="advanced.html#mdp-bellman-foundations">Advanced Math &amp; Theory → 6.1</a>.</em>
</p>
`
    },
    {
      id: "deep-rl-stability",
      title: "6.2 Applying RL to Neural Networks: Stability, DQN & Policy Gradients",
      summary: "Why neural TD diverges (Deadly Triad), how Replay Buffers + Target Networks + Double Q fix DQN, and Policy Gradient + GAE intuition.",
      html: String.raw`
<h4>Why Naive Neural RL Breaks (The Deadly Triad)</h4>
<p>
  Tabular Q-learning is guaranteed to converge, yet plugging a neural network straight into Q-learning often explodes. Instability happens when three ingredients collide: (1) <strong>Function approximation</strong> (updating weights for one state alters predictions for all states), (2) <strong>Bootstrapping</strong> (TD targets depend on the network's own changing predictions), and (3) <strong>Off-policy updates</strong> (training on transitions different from the current policy's distribution). Furthermore, sequential video/trajectory frames are strongly correlated—breaking SGD's i.i.d. mini-batch assumption.
</p>

<h4>How Deep RL Makes Neural Training Stable</h4>
<ul>
  <li><strong>DQN Fixes (Value-Based):</strong> (1) <strong>Experience Replay</strong> stores transitions in a shuffled buffer to break temporal correlation; (2) a slowly updated <strong>Target Network $Q_{\theta^-}$</strong> freezes the bootstrap target so we aren't chasing a moving target every step; (3) <strong>Double DQN</strong> picks the best next action with the online net $Q_\theta$ and evaluates it with $Q_{\theta^-}$ to cure overestimation bias.</li>
  <li><strong>Policy Gradient Theorem &amp; Baselines:</strong> Because sampling $a_t \sim \pi_\theta$ isn't directly differentiable (and environment transitions are black-box), the <em>log-derivative trick</em> gives an unbiased gradient:
    $$
    \nabla_\theta J(\theta) = \mathbb{E}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right].
    $$
    Intuitively: increase the log-probability of actions that achieved positive advantage ($\hat{A}_t &gt; 0$), decrease it when $\hat{A}_t &lt; 0$.</li>
  <li><strong>GAE (Generalized Advantage Estimation):</strong> Smoothly blends low-variance 1-step TD critic errors ($\lambda=0$) with unbiased full-episode Monte Carlo returns ($\lambda=1$) via an exponential factor $\gamma\lambda$, giving stable credit assignment across long horizons.</li>
</ul>
<p>
  <em>For the log-derivative derivation and exact GAE summation, see <a href="advanced.html#deep-rl-stability">Advanced Math &amp; Theory → 6.2</a>.</em>
</p>
`
    },
    {
      id: "ppo-sac-grpo-llms",
      title: "6.3 Modern RL in Practice: PPO, SAC & GRPO for LLMs",
      summary: "PPO clipped trust-region updates, SAC maximum-entropy continuous control, framing LLM generation as an MDP, and PPO-RLHF vs. DeepSeek GRPO.",
      html: String.raw`
<h4>Most Popular Deep RL Algorithms Today</h4>
<ul>
  <li><strong>PPO (Proximal Policy Optimization):</strong> The go-to on-policy actor–critic algorithm across games, robotics simulation, and RLHF. Rather than letting a lucky rollout batch push the policy too far off-distribution, PPO clips the probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ inside $[1-\epsilon, 1+\epsilon]$—acting as a cheap, reliable trust region.</li>
  <li><strong>SAC (Soft Actor–Critic):</strong> The standard off-policy workhorse for continuous control (real-world robotics). SAC maximizes expected return <em>plus</em> policy entropy (keeping exploration alive) using twin Q-networks to prevent value overestimation.</li>
  <li><strong>Model-Based &amp; Offline RL:</strong> <strong>DreamerV3</strong> learns a compact latent world model and trains its actor–critic purely inside imagined latent rollouts; <strong>IQL / CQL</strong> prevent querying $Q_\theta$ on unseen actions when training strictly from logged offline datasets.</li>
</ul>

<h4>How RL Is Applied to Large Language Models (PPO-RLHF vs. GRPO)</h4>
<p>
  In LLM post-training, token generation maps cleanly to an MDP: the <strong>state</strong> is the prompt + tokens generated so far; the <strong>action</strong> is picking the next vocabulary token; the <strong>reward</strong> arrives at the end (from a human-preference Reward Model or a deterministic math/code verifier), minus a per-token KL penalty keeping the policy close to the base SFT model so it doesn't collapse into gibberish to hack the reward.
</p>

<div class="diagram-box">
  <svg viewBox="0 0 760 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="PPO-RLHF vs GRPO comparison for LLM post-training">
    <style>
      .r-hd { font-family: var(--font-sans); font-size: 12.5px; font-weight: 700; fill: var(--ink); }
      .r-sub { font-family: var(--font-mono); font-size: 10.5px; fill: var(--ink-muted); }
      .r-box { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.5; rx: 7; }
      .r-blue { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.5; rx: 7; }
      .r-teal { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.5; rx: 7; }
      .r-warn { fill: var(--rose-soft); stroke: var(--rose); stroke-width: 1.5; rx: 7; }
      .r-line { stroke: var(--ink-muted); stroke-width: 1.6; fill: none; }
    </style>
    <text x="180" y="22" text-anchor="middle" class="r-hd">PPO-RLHF (4 Models in Memory)</text>
    <rect x="24" y="42" width="110" height="34" class="r-blue"/><text x="79" y="63" text-anchor="middle" class="r-sub">Policy π_θ</text>
    <rect x="24" y="92" width="110" height="34" class="r-box"/><text x="79" y="113" text-anchor="middle" class="r-sub">Ref π_ref (KL)</text>
    <rect x="225" y="42" width="120" height="34" class="r-warn"/><text x="285" y="63" text-anchor="middle" class="r-sub">Critic V_φ (GAE)</text>
    <rect x="225" y="92" width="120" height="34" class="r-box"/><text x="285" y="113" text-anchor="middle" class="r-sub">Reward Model r_ψ</text>
    <rect x="70" y="150" width="220" height="44" class="r-box"/>
    <text x="180" y="168" text-anchor="middle" class="r-sub">Token-level GAE Advantage</text>
    <text x="180" y="184" text-anchor="middle" class="r-sub">Heavy VRAM (Critic = Policy size)</text>
    <line x1="134" y1="59" x2="225" y2="59" class="r-line"/>
    <line x1="285" y1="126" x2="285" y2="150" class="r-line"/>
    <line x1="79" y1="126" x2="79" y2="150" class="r-line"/>

    <line x1="380" y1="15" x2="380" y2="205" stroke="var(--border)" stroke-dasharray="4 4"/>

    <text x="575" y="22" text-anchor="middle" class="r-hd">GRPO (DeepSeek-R1 — No Critic!)</text>
    <rect x="415" y="42" width="120" height="34" class="r-blue"/><text x="475" y="63" text-anchor="middle" class="r-sub">Policy π_θ</text>
    <rect x="415" y="92" width="120" height="34" class="r-box"/><text x="475" y="113" text-anchor="middle" class="r-sub">Ref π_ref (KL)</text>
    <rect x="575" y="42" width="160" height="84" class="r-teal"/>
    <text x="655" y="64" text-anchor="middle" class="r-sub">Sample G outputs</text>
    <text x="655" y="81" text-anchor="middle" class="r-sub">{o_1, ..., o_G} | q</text>
    <text x="655" y="98" text-anchor="middle" class="r-sub">Score via Verifier r_i</text>
    <text x="655" y="115" text-anchor="middle" class="r-sub">Â_i = (r_i - μ)/σ</text>
    <rect x="435" y="150" width="280" height="44" class="r-teal"/>
    <text x="575" y="168" text-anchor="middle" class="r-sub">Group-Normalized Clipped PPO Objective</text>
    <text x="575" y="184" text-anchor="middle" class="r-sub">~50% less training memory; ideal for CoT</text>
    <line x1="535" y1="59" x2="575" y2="59" class="r-line"/>
    <line x1="655" y1="126" x2="655" y2="150" class="r-line"/>
  </svg>
  <div class="diagram-caption">GRPO removes the memory-heavy Critic network by scoring a group of $G$ rollouts on the same prompt and normalizing advantages relative to the group mean.</div>
</div>

<p>
  <strong>Why GRPO Dominates Reasoning Post-Training:</strong> Standard PPO-RLHF has to keep an extra LLM-sized Critic $V_\phi$ in GPU memory, and value critics struggle to score intermediate tokens inside 10,000-token reasoning traces. <strong>GRPO</strong> simply samples $G$ candidate answers $\{o_1, \dots, o_G\}$ per prompt, grades them with a verifier, and sets advantage $\hat{A}_i = \frac{r_i - \bar{r}}{\text{std}(r)}$—cutting memory nearly in half while cleanly rewarding reasoning trajectories that beat the prompt's own average.
</p>
`
    }
  ]
});
