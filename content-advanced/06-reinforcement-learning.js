window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "reinforcement-learning",
  number: "06",
  title: "Reinforcement Learning: MDPs to Deep RL & LLM Post-Training",
  subtitle: "Bellman contractions, the Deadly Triad, DQN stability tricks, Policy Gradient & GAE derivations, PPO, SAC, and GRPO for reasoning LLMs.",
  readingTime: "30 min",
  sections: [
    {
      id: "mdp-bellman-foundations",
      title: "6.1 MDP & Bellman Foundations",
      summary: "MDP tuple, value/Q/advantage functions, Bellman expectation & optimality equations, gamma-contraction fixed-point proof, and RL algorithm taxonomy.",
      html: String.raw`
<p>
  A discounted Markov Decision Process (MDP) is defined by $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ with transition kernel $P(s' \mid s, a)$, reward $R(s, a, s')$, and discount $\gamma \in [0, 1)$. Under a stochastic policy $\pi(a \mid s)$, the state-value, action-value, and advantage functions are:
  $$
  V^\pi(s) = \mathbb{E}_\pi\!\left[\sum_{t=0}^\infty \gamma^t r_t \;\middle|\; s_0 = s\right], \qquad
  Q^\pi(s,a) = \mathbb{E}_\pi\!\left[\sum_{t=0}^\infty \gamma^t r_t \;\middle|\; s_0 = s, a_0 = a\right], \qquad
  A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s).
  $$
  Notice $\mathbb{E}_{a \sim \pi(\cdot|s)}[A^\pi(s,a)] = 0$: the advantage isolates how much better action $a$ is than the policy's average behavior in state $s$.
</p>

<div class="callout theorem">
  <div class="callout-title">Bellman Expectation &amp; Optimality Operators (Contraction Mapping)</div>
  <p>Define the Bellman expectation operator $\mathcal{T}^\pi$ and optimality operator $\mathcal{T}^*$ on bounded value vectors $V \in \mathbb{R}^{|\mathcal{S}|}$:</p>
  $$
  (\mathcal{T}^\pi V)(s) = \sum_{a} \pi(a|s) \sum_{s'} P(s'|s,a)\left[r(s,a,s') + \gamma V(s')\right],
  $$
  $$
  (\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s'|s,a)\left[r(s,a,s') + \gamma V(s')\right].
  $$
  <p><strong>Contraction Proof Sketch:</strong> For any $U, V$, $|(\mathcal{T}^* U)(s) - (\mathcal{T}^* V)(s)| \le \max_a \sum_{s'} P(s'|s,a)\,\gamma |U(s') - V(s')| \le \gamma \|U - V\|_\infty$. Taking $\sup_s$ gives $\|\mathcal{T}^* U - \mathcal{T}^* V\|_\infty \le \gamma \|U - V\|_\infty$. By Banach's Fixed-Point Theorem ($\gamma < 1$), $V^*$ is unique and value iteration $V_{k+1} = \mathcal{T}^* V_k$ converges geometrically at rate $\gamma^k$.</p>
</div>

<p>
  <strong>Taxonomy of RL Methods:</strong> (1) <em>Value-based</em> (learn $Q_\theta$, act greedily: Q-learning, DQN); (2) <em>Policy-based</em> (parameterize $\pi_\theta$ directly: REINFORCE); (3) <em>Actor–Critic</em> (actor $\pi_\theta$ guided by learned critic $V_\phi$ or $Q_\phi$: A2C, PPO, SAC, TD3); (4) <em>Model-based</em> (learn transition/reward dynamics $\hat{P}_\psi, \hat{R}_\psi$ for planning/imagination: MuZero, DreamerV3); and (5) <em>Offline RL</em> (learn strictly from static datasets without environment interaction, avoiding OOD action extrapolation: CQL, IQL).
</p>
`
    },
    {
      id: "deep-rl-stability",
      title: "6.2 Deep RL Mechanics: Deadly Triad, DQN, Policy Gradient & GAE",
      summary: "Why neural TD diverges (Deadly Triad), DQN replay/target/Double-Q fixes, Policy Gradient Theorem log-derivative proof, and Generalized Advantage Estimation (GAE).",
      html: String.raw`
<h4>Why Tabular RL Breaks with Neural Networks: The Deadly Triad</h4>
<p>
  Combining three ingredients—(1) <strong>Function approximation</strong> (shared neural weights $\theta$), (2) <strong>Bootstrapping</strong> (TD targets depend on $\theta$ itself rather than complete Monte Carlo returns), and (3) <strong>Off-policy training</strong> (target distribution differs from data-collecting behavior distribution)—can cause $Q_\theta$ weights to diverge to $\pm\infty$ even on linear approximations (Baird's counterexample). Semi-gradient TD updates $\Delta\theta \propto (r + \gamma \max_{a'} Q_\theta(s',a') - Q_\theta(s,a))\nabla_\theta Q_\theta(s,a)$ are <em>not</em> true gradient descent on any fixed objective, because the target moves simultaneously with $\theta$.
</p>

<h4>DQN &amp; Value-Based Stabilization</h4>
<ul>
  <li><strong>Experience Replay Buffer:</strong> Breaks temporal correlation between consecutive transitions $(s_t, a_t, r_t, s_{t+1})$ by sampling i.i.d. mini-batches (Prioritized Experience Replay samples proportionally to $|\delta_t|^\alpha$ with importance-sampling weights).</li>
  <li><strong>Target Network ($\theta^-$):</strong> Freezes the bootstrap target $y_t = r_t + \gamma \max_{a'} Q_{\theta^-}(s_{t+1}, a')$ via periodic hard copy or Polyak EMA $\theta^- \leftarrow \tau\theta + (1-\tau)\theta^-$, turning semi-gradient TD into stable supervised regression against a slowly moving target.</li>
  <li><strong>Double DQN:</strong> Standard $\max_{a'} Q(s', a')$ suffers positive maximization bias ($\mathbb{E}[\max_a \hat{Q}_a] \ge \max_a \mathbb{E}[\hat{Q}_a]$). Double DQN decouples selection from evaluation: $y_t = r_t + \gamma Q_{\theta^-}(s_{t+1}, \arg\max_{a'} Q_\theta(s_{t+1}, a'))$.</li>
</ul>

<div class="callout derivation">
  <div class="callout-title">Derivation · The Policy Gradient Theorem &amp; GAE</div>
  <p>Let $J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$. Differentiating w.r.t. $\theta$ cannot pass directly through $P(\tau;\theta) = \rho_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t|s_t)P(s_{t+1}|s_t,a_t)$ without knowing $P$. Using the <strong>log-derivative trick</strong> $\nabla_\theta P(\tau;\theta) = P(\tau;\theta)\nabla_\theta \log P(\tau;\theta)$:</p>
  $$
  \nabla_\theta J(\theta)
  = \int R(\tau)\,\nabla_\theta P(\tau;\theta)\,d\tau
  = \mathbb{E}_{\tau\sim\pi_\theta}\!\left[R(\tau) \nabla_\theta \log P(\tau;\theta)\right].
  $$
  <p>Notice $\rho_0$ and environment transitions $P(s_{t+1}|s_t,a_t)$ do not depend on $\theta$, so their gradients vanish! Canceling future causality and subtracting any state-dependent baseline $b(s_t)$ (which leaves expectation unchanged since $\mathbb{E}_{a_t\sim\pi_\theta}[b(s_t)\nabla_\theta\log\pi_\theta(a_t|s_t)] = b(s_t)\nabla_\theta 1 = 0$) yields:</p>
  $$
  \nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right].
  $$
  <p><strong>GAE (Generalized Advantage Estimation, Schulman et al., 2016)</strong> trades bias vs. variance via an exponentially weighted average of $k$-step TD residuals $\delta_t^V = r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$:</p>
  $$
  \hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}^V.
  $$
  <p>Setting $\lambda=0$ recovers low-variance, critic-biased 1-step TD ($\delta_t^V$); setting $\lambda=1$ recovers unbiased, high-variance Monte Carlo returns.</p>
</div>
`
    },
    {
      id: "ppo-sac-grpo-llms",
      title: "6.3 Modern Deep RL: PPO, SAC, Model-Based & GRPO for LLMs",
      summary: "PPO clipped surrogate objective, SAC maximum-entropy actor-critic, DreamerV3/MuZero, exact MDP formulation of LLM generation, and PPO-RLHF vs. DeepSeek GRPO.",
      html: String.raw`
<h4>Currently Dominant Deep RL Algorithms</h4>
<ul>
  <li><strong>PPO (Proximal Policy Optimization, Schulman et al., 2017):</strong> Vanilla policy gradients take destructive oversized steps when reusing rollout batches for multiple epochs. PPO bounds the importance ratio $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ inside $[1-\epsilon, 1+\epsilon]$ via a clipped surrogate objective:
    $$
    \mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t\!\left[\min\!\left(r_t(\theta)\hat{A}_t,\; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right)\right].
    $$
    When $\hat{A}_t > 0$, increasing $\pi_\theta$ beyond $(1+\epsilon)\pi_{\text{old}}$ stops receiving gradient (pessimistic lower bound); when $\hat{A}_t < 0$, decreasing $\pi_\theta$ below $(1-\epsilon)\pi_{\text{old}}$ is clipped.</li>
  <li><strong>SAC (Soft Actor–Critic, Haarnoja et al., 2018):</strong> Standard off-policy continuous-control workhorse (robotics/locomotion). Maximizes expected return <em>plus</em> policy entropy $\mathbb{E}[\sum_t \gamma^t(r_t + \alpha\mathcal{H}(\pi(\cdot|s_t)))]$, using twin clipped Q-networks (avoiding overestimation) and an automatically tuned temperature $\alpha$ to maintain exploration.</li>
  <li><strong>Model-Based &amp; Offline RL:</strong> <strong>MuZero</strong> plans in a learned latent value-equivalent MDP with MCTS; <strong>DreamerV3</strong> trains an actor–critic completely inside latent Recurrent State-Space Model (RSSM) rollouts across diverse domains with fixed hyperparameters. In <strong>Offline RL</strong> (CQL, IQL), conservative penalties prevent querying $Q_\phi(s', a')$ on unsupported out-of-distribution actions.</li>
</ul>

<h4>Applying RL to Neural Language Models: PPO-RLHF vs. GRPO</h4>
<p>
  In LLM post-training, autoregressive text generation is an exact deterministic-transition MDP:
</p>
<ul>
  <li><strong>State $s_t$:</strong> Prompt $x$ concatenated with generated prefix $y_{&lt;t}$.</li>
  <li><strong>Action $a_t$:</strong> Next token $y_t \in \mathcal{V}$ sampled from policy $\pi_\theta(\cdot \mid x, y_{&lt;t})$.</li>
  <li><strong>Transition $P$:</strong> Deterministic concatenation $s_{t+1} = (s_t, y_t)$.</li>
  <li><strong>Reward $R$:</strong> Sparse terminal reward at <code>&lt;EOS&gt;</code> ($r_T = r(x, y)$ from a Reward Model or verifiable code/math checker), plus per-token KL penalty $-\beta \log \frac{\pi_\theta(y_t|s_t)}{\pi_{\text{ref}}(y_t|s_t)}$ to anchor linguistic fluency and prevent reward hacking.</li>
</ul>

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
    <!-- PPO-RLHF -->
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

    <!-- GRPO -->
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
  <div class="diagram-caption">PPO-RLHF requires training a full-sized Critic $V_\phi$ alongside the Policy, Reference, and Reward models. GRPO removes the Critic completely by estimating the baseline empirically across $G$ rollouts of the same prompt.</div>
</div>

<p>
  <strong>GRPO (Group Relative Policy Optimization):</strong> For each prompt $q$, sample a group of $G$ completions $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ and score each completion with a verifiable reward $r_i$. Instead of training a learned value critic $V_\phi$ (which struggles to attribute credit accurately across 10k-token reasoning chains), GRPO defines the advantage identically for all tokens in $o_i$ via intra-group standardization:
  $$
  \hat{A}_{i,t} = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \epsilon},
  $$
  and optimizes a PPO-clipped surrogate minus an unbiased k3 KL divergence estimator directly against $\pi_{\text{ref}}$. Note: later refinements (DAPO / Dr. GRPO) remove standard-deviation division and length normalization biases to prevent excessively long CoT drift on unsolvable prompts.
</p>
`
    }
  ]
});
