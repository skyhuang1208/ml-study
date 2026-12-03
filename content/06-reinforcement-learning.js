window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "reinforcement-learning",
  number: "06",
  title: "Reinforcement Learning: Core Concepts, Deep RL & LLM Alignment",
  subtitle: "How RL differs from supervised learning, MDP & Bellman intuition, exploration vs. exploitation, Q-Learning & DQN, Policy Gradients, Actor–Critic (PPO/SAC), and RLHF/GRPO.",
  readingTime: "18 min",
  sections: [
    {
      id: "mdp-bellman-foundations",
      title: "6.1 RL Basics: Agent–Environment Loop, MDPs & Bellman Equations",
      summary: "Supervised vs. Unsupervised vs. RL, Agent/State/Action/Reward/Policy/Discount definitions, exploration vs. exploitation, Value vs. Q vs. Advantage, and Bellman intuition.",
      html: String.raw`
<h4>What Is Reinforcement Learning?</h4>
<p>
  Unlike supervised learning (where a dataset gives the exact right label for every input), <strong>Reinforcement Learning (RL)</strong> learns through <strong>trial and error</strong> from scalar rewards—like teaching a dog with treats or learning a video game by looking at your score. Because actions today affect which situations you see tomorrow, data is sequential rather than independent.
</p>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Paradigm</th><th>Training Signal</th><th>Goal &amp; Examples</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Supervised Learning</strong></td>
        <td>Input $x$ + ground-truth label $y$</td>
        <td>Predict known targets (image classification, churn prediction)</td>
      </tr>
      <tr>
        <td><strong>Unsupervised Learning</strong></td>
        <td>Unlabeled input $x$ only</td>
        <td>Find structure, clusters, or compression ($k$-means, PCA, autoencoders)</td>
      </tr>
      <tr>
        <td><strong>Reinforcement Learning</strong></td>
        <td>States $s_t$, actions $a_t$, delayed rewards $r_t$</td>
        <td>Learn a strategy maximizing cumulative future reward (games, robotics, LLM alignment)</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="prose-with-aside">
  <div class="prose-main">
    <h4>MDP Building Blocks (Plain English)</h4>
    <p>
      RL tasks are mathematically framed as a <strong>Markov Decision Process (MDP)</strong>—assuming the current state contains enough information to decide what comes next:
    </p>
    <ul>
      <li><strong>Agent &amp; Environment:</strong> The <em>Agent</em> is your model making decisions; the <em>Environment</em> is the world (a game engine, robot physics, or LLM verifier) returning the next state and reward.</li>
      <li><strong>State ($s_t$), Action ($a_t$), Reward ($r_t$):</strong> At step $t$, the agent observes state $s_t$, picks action $a_t$, transitions to $s_{t+1}$, and receives scalar feedback $r_t$.</li>
      <li><strong>Policy ($\pi(a \mid s)$):</strong> The agent's strategy mapping states to actions (or probabilities over actions).</li>
      <li><strong>Discount Factor ($\gamma \in [0, 1)$):</strong> Weights immediate vs. future rewards ($G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \dots$). $\gamma \approx 0$ is short-sighted; $\gamma = 0.99$ plans far ahead.</li>
    </ul>
    <p>
      <strong>Exploration vs. Exploitation:</strong> Should the agent <em>exploit</em> the best action it already knows, or <em>explore</em> unfamiliar moves that might score even higher later? A classic simple rule is <strong>$\epsilon$-greedy</strong>: pick a random exploratory action with small probability $\epsilon$, and pick the highest-scoring action otherwise.
    </p>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Agent–Environment Loop</div>
    <svg viewBox="0 0 300 140" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="RL Agent Environment MDP loop">
      <style>
        .rl-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.4; rx: 7; }
        .rl-a { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.4; rx: 7; }
        .rl-t { font-family: var(--font-mono); font-size: 10.5px; fill: var(--ink); }
      </style>
      <rect x="85" y="12" width="130" height="34" class="rl-a"/><text x="150" y="33" text-anchor="middle" class="rl-t">Agent (Policy π)</text>
      <rect x="85" y="92" width="130" height="34" class="rl-b"/><text x="150" y="113" text-anchor="middle" class="rl-t">Environment (World)</text>
      <path d="M 215 29 L 260 29 L 260 109 L 215 109" stroke="var(--accent)" stroke-width="1.6" fill="none"/>
      <path d="M 85 109 L 40 109 L 40 29 L 85 29" stroke="var(--teal)" stroke-width="1.6" fill="none"/>
      <text x="268" y="72" class="rl-t" fill="var(--accent)">a_t</text>
      <text x="12" y="72" class="rl-t" fill="var(--teal)">s_t, r_t</text>
    </svg>
    <div class="diagram-caption">Actions change future states, creating a closed feedback loop.</div>
  </aside>
</div>

<h4>Value, Q-Value, Advantage &amp; the Bellman Equation</h4>
<ul>
  <li><strong>State Value $V^\pi(s)$:</strong> Expected total discounted reward starting from state $s$ if you follow policy $\pi$.</li>
  <li><strong>Action Value $Q^\pi(s, a)$:</strong> Expected total reward if you take action $a$ right now in state $s$, then follow $\pi$ afterward.</li>
  <li><strong>Advantage $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$:</strong> Tells you whether action $a$ is <em>better or worse than average</em> in state $s$—making learning signals far less noisy.</li>
  <li><strong>Bellman Equation (Recursive Intuition):</strong> The value of where you are today equals the reward you get right now plus the discounted value of where you land next:
    $$
    V^\pi(s) = \mathbb{E}\!\left[r_t + \gamma V^\pi(s_{t+1})\right].
    $$
    Almost all RL algorithms use this equation to update estimates step-by-step instead of waiting for every episode to end.</li>
</ul>
<p>
  <em>For the formal Bellman optimality proof, see <a href="advanced.html#mdp-bellman-foundations">Advanced Math &amp; Theory → 6.1</a>.</em>
</p>
`
    },
    {
      id: "deep-rl-stability",
      title: "6.2 Core Deep RL: Q-Learning, DQN, Policy Gradients & Actor–Critic",
      summary: "Value-based vs. Policy-based vs. Actor-Critic methods, how Q-learning and DQN's Replay Buffer + Target Network work, REINFORCE policy gradients, and Actor-Critic.",
      html: String.raw`
<h4>Three Main Families of RL Algorithms</h4>
<div class="table-wrap">
  <table>
    <thead>
      <tr><th>Family</th><th>What It Learns</th><th>Strengths &amp; Common Algorithms</th></tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Value-Based</strong></td>
        <td>Action values $Q(s, a)$; acts by picking $\arg\max_a Q(s, a)$.</td>
        <td>Sample-efficient (reuses old transitions); best for <strong>discrete actions</strong> (<strong>Q-Learning, DQN</strong>).</td>
      </tr>
      <tr>
        <td><strong>Policy-Based</strong></td>
        <td>Directly learns the policy probabilities $\pi_\theta(a \mid s)$.</td>
        <td>Handles <strong>continuous actions</strong> and stochastic strategies cleanly (<strong>REINFORCE</strong>).</td>
      </tr>
      <tr>
        <td><strong>Actor–Critic</strong></td>
        <td>Combines both: an <strong>Actor</strong> ($\pi_\theta$) chooses actions, a <strong>Critic</strong> ($V_\phi$ or $Q_\phi$) scores them.</td>
        <td>Best balance of stability and generality; powers modern RL (<strong>A2C, PPO, SAC</strong>).</td>
      </tr>
    </tbody>
  </table>
</div>

<h4>1. Q-Learning &amp; Deep Q-Networks (DQN)</h4>
<p>
  Classic <strong>Q-Learning</strong> maintains a lookup table of $Q(s, a)$ scores and nudges each entry toward the observed reward plus best future value: $r_t + \gamma \max_{a'} Q(s_{t+1}, a')$. When states are images (like Atari pixels), a table is too big, so <strong>DQN</strong> replaces the table with a neural network $Q_\theta(s, a)$.
</p>
<p>
  However, training a neural net on live gameplay transitions quickly diverges without two essential engineering tricks:
</p>
<ul>
  <li><strong>Experience Replay Buffer:</strong> Consecutive frames are nearly identical, which breaks SGD's assumption of independent mini-batches. DQN saves past transitions $(s, a, r, s')$ into a large buffer and samples random mini-batches from it—smoothing training and letting each experience be reused multiple times.</li>
  <li><strong>Target Network ($Q_{\theta^-}$):</strong> If the same network generates both the prediction and the target $r + \gamma \max Q$, the target moves every step like chasing your own shadow. Keeping a frozen/slowly updated copy $Q_{\theta^-}$ for the target makes updates behave like stable supervised regression.</li>
</ul>

<h4>2. Policy Gradients (REINFORCE) &amp; Actor–Critic</h4>
<ul>
  <li><strong>Policy Gradient Intuition:</strong> Because picking an action is discrete/random, we update policy weights using the <em>log-derivative trick</em>:
    $$
    \nabla_\theta J(\theta) = \mathbb{E}\!\left[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\,\hat{A}_t\right].
    $$
    In plain English: if an episode or action scored better than expected ($\hat{A}_t &gt; 0$), raise $\log \pi_\theta(a_t \mid s_t)$ so the model picks it more often; if worse ($\hat{A}_t &lt; 0$), lower its probability.</li>
  <li><strong>Why Actor–Critic Fixes High Variance:</strong> Plain REINFORCE uses total end-of-episode return, which is super noisy. An <strong>Actor–Critic</strong> setup trains a learned Critic $V_\phi(s)$ alongside the Actor $\pi_\theta(a \mid s)$ to estimate Advantage ($\hat{A}_t \approx r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$), giving steady, step-by-step feedback.</li>
</ul>
<p>
  <em>For the log-derivative proof and Generalized Advantage Estimation (GAE), see <a href="advanced.html#deep-rl-stability">Advanced Math &amp; Theory → 6.2</a>.</em>
</p>
`
    },
    {
      id: "ppo-sac-grpo-llms",
      title: "6.3 Practical Modern RL: PPO, SAC & RL for LLMs",
      summary: "On-policy vs. Off-policy RL, why PPO and SAC are today's top defaults, and how RLHF (PPO), DPO, and GRPO align Large Language Models.",
      html: String.raw`
<h4>On-Policy vs. Off-Policy &amp; Top Algorithms Today</h4>
<ul>
  <li><strong>On-Policy vs. Off-Policy:</strong> <em>On-policy</em> algorithms (like PPO) must throw away old experience after updating weights and collect fresh rollouts from the new policy (very stable, needs lots of fast simulator steps). <em>Off-policy</em> algorithms (like DQN and SAC) reuse transitions stored by older policies in a Replay Buffer (much better when real-world trials are slow or expensive).</li>
  <li><strong>PPO (Proximal Policy Optimization):</strong> The #1 workhorse for games, simulation, and RLHF. Big policy updates can destroy an RL agent overnight; PPO prevents this by clipping the probability ratio $\frac{\pi_\theta(a|s)}{\pi_{\theta_{\text{old}}}(a|s)}$ within $[1-\epsilon, 1+\epsilon]$ (typically $\epsilon=0.2$) so each batch only nudges the policy safely.</li>
  <li><strong>SAC (Soft Actor–Critic):</strong> The go-to off-policy algorithm for <strong>robotics &amp; continuous control</strong>. It maximizes expected reward <em>plus</em> policy entropy—encouraging smooth exploration and avoiding brittle deterministic policies.</li>
</ul>

<h4>How RL Is Used to Train Large Language Models</h4>
<p>
  Generating text maps directly onto RL: the <strong>State</strong> is the prompt + words written so far, the <strong>Action</strong> is picking the next token, and the <strong>Reward</strong> arrives when the answer finishes (from a human-preference Reward Model or an automated math/code unit test), minus a small <strong>KL penalty</strong> keeping the LLM close to its SFT model so it stays fluent instead of gaming the reward with gibberish.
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
    <text x="180" y="22" text-anchor="middle" class="r-hd">Standard RLHF (PPO · Uses 4 Models)</text>
    <rect x="24" y="42" width="110" height="34" class="r-blue"/><text x="79" y="63" text-anchor="middle" class="r-sub">Policy π_θ</text>
    <rect x="24" y="92" width="110" height="34" class="r-box"/><text x="79" y="113" text-anchor="middle" class="r-sub">Ref Model (KL)</text>
    <rect x="225" y="42" width="120" height="34" class="r-warn"/><text x="285" y="63" text-anchor="middle" class="r-sub">Critic V_φ</text>
    <rect x="225" y="92" width="120" height="34" class="r-box"/><text x="285" y="113" text-anchor="middle" class="r-sub">Reward Model</text>
    <rect x="70" y="150" width="220" height="44" class="r-box"/>
    <text x="180" y="168" text-anchor="middle" class="r-sub">Token-level Critic Advantage</text>
    <text x="180" y="184" text-anchor="middle" class="r-sub">Heavy VRAM (needs separate Critic)</text>
    <line x1="134" y1="59" x2="225" y2="59" class="r-line"/>
    <line x1="285" y1="126" x2="285" y2="150" class="r-line"/>
    <line x1="79" y1="126" x2="79" y2="150" class="r-line"/>

    <line x1="380" y1="15" x2="380" y2="205" stroke="var(--border)" stroke-dasharray="4 4"/>

    <text x="575" y="22" text-anchor="middle" class="r-hd">GRPO (DeepSeek-R1 · No Critic Needed)</text>
    <rect x="415" y="42" width="120" height="34" class="r-blue"/><text x="475" y="63" text-anchor="middle" class="r-sub">Policy π_θ</text>
    <rect x="415" y="92" width="120" height="34" class="r-box"/><text x="475" y="113" text-anchor="middle" class="r-sub">Ref Model (KL)</text>
    <rect x="575" y="42" width="160" height="84" class="r-teal"/>
    <text x="655" y="64" text-anchor="middle" class="r-sub">Generate G answers</text>
    <text x="655" y="81" text-anchor="middle" class="r-sub">{o_1, ..., o_G} | q</text>
    <text x="655" y="98" text-anchor="middle" class="r-sub">Grade via Verifier r_i</text>
    <text x="655" y="115" text-anchor="middle" class="r-sub">Â_i = (r_i - μ)/σ</text>
    <rect x="435" y="150" width="280" height="44" class="r-teal"/>
    <text x="575" y="168" text-anchor="middle" class="r-sub">Reward above-average answers in group</text>
    <text x="575" y="184" text-anchor="middle" class="r-sub">~50% less GPU memory; ideal for math/code</text>
    <line x1="535" y1="59" x2="575" y2="59" class="r-line"/>
    <line x1="655" y1="126" x2="655" y2="150" class="r-line"/>
  </svg>
  <div class="diagram-caption">GRPO drops the memory-heavy Critic model by generating a group of $G$ candidate answers per prompt and reinforcing the ones that beat the group's own average score.</div>
</div>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Sutton &amp; Barto, <a href="http://incompleteideas.net/book/the-book-2nd.html" target="_blank" rel="noopener noreferrer">Reinforcement Learning: An Introduction</a> · Mnih et al. (2015), <a href="https://arxiv.org/abs/1312.5602" target="_blank" rel="noopener noreferrer">DQN</a></li>
    <li>Schulman et al. (2017), <a href="https://arxiv.org/abs/1707.06347" target="_blank" rel="noopener noreferrer">PPO</a> · Haarnoja et al. (2018), <a href="https://arxiv.org/abs/1801.01290" target="_blank" rel="noopener noreferrer">SAC</a> · Shao et al. (2024), <a href="https://arxiv.org/abs/2402.03300" target="_blank" rel="noopener noreferrer">GRPO</a></li>
    <li><em>Full contraction proofs &amp; PPO/GRPO objectives:</em> <a href="advanced.html#mdp-bellman-foundations">Advanced Math &amp; Theory → Module 06</a></li>
  </ul>
</div>
`
    }
  ]
});