window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "ai-for-biology",
  number: "07",
  title: "AI for Biology & Scientific Discovery",
  subtitle: "Biology essentials for ML engineers, how AlphaFold 2 & 3 work, AlphaEvolve's LLM-guided evolutionary loop, and metagenomic pathogen surveillance.",
  readingTime: "18 min",
  sections: [
    {
      id: "bio-preliminaries",
      title: "7.1 Biology Essentials for ML Engineers",
      summary: "DNA/RNA/proteins as discrete token sequences, why 1D sequence determines 3D folding, and how evolutionary alignments (MSAs) reveal 3D residue contacts.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <p>
      If you understand how ML handles text tokens and graphs, you already have the right intuition for modern computational biology:
    </p>
    <ul>
      <li><strong>DNA → Proteins as Sequences:</strong> Think of <strong>DNA</strong> as source code written in a 4-letter alphabet ($\text{A, C, G, T}$). Cells transcribe DNA into RNA and translate it into <strong>proteins</strong>—chains built from a <strong>20-letter amino acid alphabet</strong>.</li>
      <li><strong>Why 3D Shape Is Everything:</strong> A protein starts as a 1D string of amino acids, then folds into a tight 3D shape (like origami). Hydrophobic ("water-fearing") amino acids tuck inside while charged ones face outward. That 3D shape determines what the protein actually does—like a key fitting a lock to digest food, carry oxygen, or block a virus.</li>
      <li><strong>Multiple Sequence Alignments (MSAs):</strong> Looking up the same gene across hundreds of species builds a 2D table ($N_{\text{species}} \times \text{length}$). If two positions $i$ and $j$ always mutate together across evolution, they are almost certainly touching in 3D space! Evolution therefore gives ML models a huge, free pairwise contact signal.</li>
      <li><strong>How ML Represents Biology:</strong> 1D DNA and protein sequences are modeled like language tokens using Transformers (e.g., <em>Protein Language Models</em> like ESM-2), while 3D folded molecules are modeled as graphs or 3D atomic point clouds.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">From 1D Text to 3D Machine</div>
    <svg viewBox="0 0 300 145" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="1D amino acid sequence to 2D motifs to 3D fold">
      <style>
        .bh-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .bh-hi { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.4; rx: 6; }
        .bh-t { font-family: var(--font-mono); font-size: 9.8px; fill: var(--ink); }
      </style>
      <rect x="20" y="10" width="260" height="32" class="bh-b"/><text x="150" y="30" text-anchor="middle" class="bh-t">1° Sequence: M-K-T-L-V-A... (20 AAs)</text>
      <rect x="20" y="54" width="260" height="32" class="bh-b"/><text x="150" y="74" text-anchor="middle" class="bh-t">2° Local Motifs: Helices &amp; Sheets</text>
      <rect x="20" y="98" width="260" height="34" class="bh-hi"/><text x="150" y="119" text-anchor="middle" class="bh-t">3° Fold: Functional 3D Structure</text>
    </svg>
    <div class="diagram-caption">AlphaFold learns the mapping from 1D sequence + evolutionary alignments straight to 3D structure.</div>
  </aside>
</div>
`
    },
    {
      id: "alphafold-deep-dive",
      title: "7.2 AlphaFold 2 & 3 Explained Simply",
      summary: "Why structure prediction matters, rotation/translation symmetry, how AlphaFold 2's Evoformer + Structure Module work, how AlphaFold 3 switches to all-atom Diffusion, and current limits.",
      html: String.raw`
<h4>The ML Problem: Predicting 3D Shape from 1D Sequence</h4>
<p>
  Measuring a protein's 3D shape in a lab (via X-ray crystallography or cryo-EM) can take months or years. <strong>AlphaFold</strong> treats protein folding as a deep learning problem: take a 1D amino-acid sequence as input and predict the 3D $(x, y, z)$ position of every atom in minutes. A key rule in 3D ML is <strong>symmetry</strong>: rotating a molecule in space doesn't change the molecule, so the model must predict internal distances or orient cleanly regardless of rotation.
</p>

<div class="diagram-box">
  <svg viewBox="0 0 760 225" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AlphaFold 2 vs AlphaFold 3 architecture comparison">
    <style>
      .a-hd { font-family: var(--font-sans); font-size: 12.5px; font-weight: 700; fill: var(--ink); }
      .a-sub { font-family: var(--font-mono); font-size: 10.2px; fill: var(--ink-muted); }
      .a-box { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.4; rx: 7; }
      .a-blue { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.5; rx: 7; }
      .a-teal { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.5; rx: 7; }
      .a-line { stroke: var(--ink-muted); stroke-width: 1.5; fill: none; }
    </style>
    <text x="180" y="20" text-anchor="middle" class="a-hd">AlphaFold 2 (Single Proteins)</text>
    <rect x="25" y="38" width="135" height="36" class="a-box"/><text x="92" y="54" text-anchor="middle" class="a-sub">MSA (Evolution)</text><text x="92" y="67" text-anchor="middle" class="a-sub">Related species</text>
    <rect x="195" y="38" width="145" height="36" class="a-box"/><text x="267" y="54" text-anchor="middle" class="a-sub">Pair Matrix (L × L)</text><text x="267" y="67" text-anchor="middle" class="a-sub">Residue distances</text>
    <rect x="25" y="94" width="315" height="50" class="a-blue"/>
    <text x="182" y="114" text-anchor="middle" class="a-sub">Evoformer (48 Transformer-like Blocks)</text>
    <text x="182" y="131" text-anchor="middle" class="a-sub">Mixes MSA + Pairwise distance features</text>
    <rect x="25" y="162" width="315" height="44" class="a-teal"/>
    <text x="182" y="180" text-anchor="middle" class="a-sub">Structure Module (Places 3D Backbone)</text>
    <text x="182" y="196" text-anchor="middle" class="a-sub">Outputs 3D coordinates + confidence scores</text>
    <line x1="92" y1="74" x2="92" y2="94" class="a-line"/><line x1="267" y1="74" x2="267" y2="94" class="a-line"/><line x1="182" y1="144" x2="182" y2="162" class="a-line"/>

    <line x1="380" y1="12" x2="380" y2="215" stroke="var(--border)" stroke-dasharray="4 4"/>

    <text x="575" y="20" text-anchor="middle" class="a-hd">AlphaFold 3 (Proteins + DNA + Drugs)</text>
    <rect x="415" y="38" width="320" height="36" class="a-box"/>
    <text x="575" y="54" text-anchor="middle" class="a-sub">All Molecules Together</text>
    <text x="575" y="67" text-anchor="middle" class="a-sub">Proteins + DNA/RNA + small-molecule drugs + ions</text>
    <rect x="415" y="94" width="320" height="48" class="a-blue"/>
    <text x="575" y="114" text-anchor="middle" class="a-sub">Pairformer (Simpler Backbone)</text>
    <text x="575" y="131" text-anchor="middle" class="a-sub">Focuses on pairwise token relationships</text>
    <rect x="415" y="160" width="320" height="48" class="a-teal"/>
    <text x="575" y="179" text-anchor="middle" class="a-sub">Diffusion Module (Like Image Generation)</text>
    <text x="575" y="196" text-anchor="middle" class="a-sub">Denoises raw 3D atom positions step-by-step</text>
    <line x1="575" y1="74" x2="575" y2="94" class="a-line"/><line x1="575" y1="142" x2="575" y2="160" class="a-line"/>
  </svg>
  <div class="diagram-caption">AF2 specialized on protein backbones; AF3 generalizes to all molecules using a simpler Pairformer trunk + a 3D Diffusion generator.</div>
</div>

<ul>
  <li><strong>How AlphaFold 2 Works:</strong> (1) Collects evolutionary relatives into an <strong>MSA</strong>; (2) Feeds the MSA and an $L\times L$ pairwise distance grid through 48 <strong>Evoformer</strong> blocks (attention layers tailored so predicted pairwise distances obey 3D geometry); (3) Uses a <strong>Structure Module</strong> to place each amino acid in 3D space, outputting both atom coordinates and a 0–100 confidence score (<strong>pLDDT</strong>) so scientists know which regions are reliable.</li>
  <li><strong>What Changed in AlphaFold 3:</strong> Cells work via interactions between proteins, DNA, RNA, and small-molecule drugs—which don't share protein backbone rules. AF3 simplifies the main trunk (<strong>Pairformer</strong>) and switches the 3D generator to a <strong>Diffusion Model</strong> (just like Stable Diffusion, except denoising a cloud of 3D atoms instead of pixels!).</li>
  <li><strong>Current Limitations:</strong> AlphaFold predicts a single static snapshot rather than how proteins flex and move in water; accuracy drops when evolutionary history (MSA) is missing; and knowing a 3D pose doesn't automatically tell you exact drug binding strength.</li>
</ul>
`
    },
    {
      id: "alphaevolve-evolutionary-ml",
      title: "7.3 AlphaEvolve: LLM-Guided Evolutionary Search",
      summary: "Why discrete optimization needs evolutionary search instead of gradients, how AlphaEvolve uses LLMs as code mutators with automated evaluators, and real-world limits.",
      html: String.raw`
<h4>Why Evolutionary Search Instead of Gradient Descent?</h4>
<p>
  Normal neural network training relies on gradient descent, which requires smooth, differentiable loss functions. You can't take gradients through discrete objects like <strong>source code, algorithms, or DNA edits</strong>. <strong>AlphaEvolve</strong> (Google DeepMind, 2025) solves this by pairing a frozen LLM (Gemini) with a classic <strong>Evolutionary Algorithm</strong> to automatically discover faster algorithms, mathematical bounds, and systems code.
</p>

<div class="diagram-box">
  <svg viewBox="0 0 760 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AlphaEvolve evolutionary coding loop">
    <style>
      .e-box { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.5; rx: 8; }
      .e-blue { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.5; rx: 8; }
      .e-teal { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.5; rx: 8; }
      .e-txt { font-family: var(--font-sans); font-size: 11.5px; font-weight: 700; fill: var(--ink); }
      .e-sub { font-family: var(--font-mono); font-size: 10px; fill: var(--ink-muted); }
      .e-arr { stroke: var(--ink-muted); stroke-width: 1.8; fill: none; marker-end: url(#arrow); }
    </style>
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ink-muted)"/>
      </marker>
    </defs>
    <rect x="20" y="55" width="155" height="72" class="e-box"/>
    <text x="97" y="79" text-anchor="middle" class="e-txt">1. Program Archive</text>
    <text x="97" y="96" text-anchor="middle" class="e-sub">Stores diverse</text>
    <text x="97" y="111" text-anchor="middle" class="e-sub">top-scoring solutions</text>

    <rect x="215" y="55" width="150" height="72" class="e-box"/>
    <text x="290" y="79" text-anchor="middle" class="e-txt">2. Prompt Sampler</text>
    <text x="290" y="96" text-anchor="middle" class="e-sub">Shows best past code</text>
    <text x="290" y="111" text-anchor="middle" class="e-sub">+ benchmark scores</text>

    <rect x="405" y="55" width="160" height="72" class="e-blue"/>
    <text x="485" y="79" text-anchor="middle" class="e-txt">3. LLM Code Diffs</text>
    <text x="485" y="96" text-anchor="middle" class="e-sub">Proposes smart edits</text>
    <text x="485" y="111" text-anchor="middle" class="e-sub">(instead of random noise)</text>

    <rect x="605" y="55" width="135" height="72" class="e-teal"/>
    <text x="672" y="79" text-anchor="middle" class="e-txt">4. Automated Test</text>
    <text x="672" y="96" text-anchor="middle" class="e-sub">Runs &amp; scores code</text>
    <text x="672" y="111" text-anchor="middle" class="e-sub">(drops broken runs)</text>

    <line x1="175" y1="91" x2="215" y2="91" class="e-arr"/>
    <line x1="365" y1="91" x2="405" y2="91" class="e-arr"/>
    <line x1="565" y1="91" x2="605" y2="91" class="e-arr"/>
    <path d="M 672 127 L 672 162 L 97 162 L 97 127" class="e-arr"/>
    <text x="385" y="154" text-anchor="middle" class="e-sub">Verified winners join the archive for the next generation</text>
  </svg>
  <div class="diagram-caption">Unlike RL, AlphaEvolve doesn't retrain LLM weights—it evolves code artifacts using an LLM as a smart mutator plus an exact verifier.</div>
</div>

<ul>
  <li><strong>Why It Works:</strong> Traditional genetic algorithms mutate characters blindly. Using an LLM means every "mutation" is a semantically meaningful algorithmic idea, while the automated test harness immediately rejects LLM hallucinations or bugs—only verified improvements survive.</li>
  <li><strong>Where It Applies (and Limits in Biology):</strong> In math, compilers, or data-center scheduling, you have fast, exact, un-gameable test suites. In wet-lab biology (evolving proteins or enzymes), testing takes days in a lab; if you substitute a predicted ML fitness score instead, evolution can exploit ("reward-hack") inaccuracies in the ML scorer unless paired with real experiments.</li>
</ul>
`
    },
    {
      id: "metagenomic-surveillance",
      title: "7.4 Metagenomic Sequencing & ML for Pathogen Detection",
      summary: "Shotgun sequencing all DNA/RNA in a sample, classic ML challenges (99% background imbalance and unseen pathogens), and the 4-stage detection pipeline.",
      html: String.raw`
<h4>What Is Metagenomic Sequencing?</h4>
<p>
  Traditional clinical tests (like a COVID PCR swab) only look for one specific pathogen you already know about. <strong>Metagenomic sequencing</strong> takes a sample of wastewater, soil, or clinical fluid, extracts <em>every</em> piece of DNA and RNA present, chops it into millions of short sequence snippets ("reads"), and sequences everything at once—enabling early detection of novel viruses, outbreaks, and antibiotic resistance.
</p>

<h4>Why ML Engineers Care (Classic Data Challenges)</h4>
<ul>
  <li><strong>Extreme Class Imbalance:</strong> Over $99\%$ of sequencing reads come from harmless human cells, food, or normal gut bacteria—a rare new pathogen might be $0.001\%$ of the data.</li>
  <li><strong>Out-of-Distribution (OOD) Novelty:</strong> Fast string-matching tools (like <code>BLAST</code> or <code>Kraken2</code>) compare reads against known reference databases. A brand-new mutated virus may have too little sequence overlap to match cleanly.</li>
  <li><strong>Lab Noise &amp; Assembly:</strong> Stitching millions of overlapping short reads back into longer genomes is a large graph/clustering problem, and trace reagent contamination can look like false positives.</li>
</ul>

<div class="diagram-box">
  <svg viewBox="0 0 760 175" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Metagenomic surveillance ML pipeline">
    <style>
      .m-box { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.4; rx: 7; }
      .m-blue { fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.5; rx: 7; }
      .m-teal { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.5; rx: 7; }
      .m-txt { font-family: var(--font-sans); font-size: 11px; font-weight: 700; fill: var(--ink); }
      .m-sub { font-family: var(--font-mono); font-size: 9.5px; fill: var(--ink-muted); }
      .m-arr { stroke: var(--ink-muted); stroke-width: 1.6; fill: none; marker-end: url(#arrow2); }
    </style>
    <defs>
      <marker id="arrow2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--ink-muted)"/>
      </marker>
    </defs>
    <rect x="12" y="45" width="128" height="72" class="m-box"/>
    <text x="76" y="68" text-anchor="middle" class="m-txt">1. Host Filtering</text>
    <text x="76" y="84" text-anchor="middle" class="m-sub">Fast hashing drops</text>
    <text x="76" y="99" text-anchor="middle" class="m-sub">99% human/bg DNA</text>

    <rect x="165" y="45" width="145" height="72" class="m-box"/>
    <text x="237" y="68" text-anchor="middle" class="m-txt">2. Known Matching</text>
    <text x="237" y="84" text-anchor="middle" class="m-sub">Database lookup</text>
    <text x="237" y="99" text-anchor="middle" class="m-sub">for known microbes</text>

    <rect x="335" y="45" width="190" height="72" class="m-blue"/>
    <text x="430" y="68" text-anchor="middle" class="m-txt">3. Unknown ("Dark Matter")</text>
    <text x="430" y="84" text-anchor="middle" class="m-sub">DNA / Protein AI models</text>
    <text x="430" y="99" text-anchor="middle" class="m-sub">spot unseen viral folds</text>

    <rect x="550" y="45" width="198" height="72" class="m-teal"/>
    <text x="649" y="68" text-anchor="middle" class="m-txt">4. Growth Monitoring</text>
    <text x="649" y="84" text-anchor="middle" class="m-sub">Time-series anomaly alerts</text>
    <text x="649" y="99" text-anchor="middle" class="m-sub">on exponential spread</text>

    <line x1="140" y1="81" x2="165" y2="81" class="m-arr"/>
    <line x1="310" y1="81" x2="335" y2="81" class="m-arr"/>
    <line x1="525" y1="81" x2="550" y2="81" class="m-arr"/>
  </svg>
  <div class="diagram-caption">Standard surveillance workflow: drop known background noise, match known microbes, classify unknown reads with bio foundation models, and track growth trends over time.</div>
</div>

<ul>
  <li><strong>How Modern AI Helps:</strong> Long-context DNA models (like <em>Evo 2</em>) and protein structure predictors (like <em>ESMFold + Foldseek</em>) can recognize viral or antibiotic-resistance patterns even when raw DNA letters don't match anything in a reference database—and unsupervised clustering ("binning") groups fragmented reads back into distinct species.</li>
  <li><strong>Catching Outbreaks Early:</strong> Because harmless unknown microbes appear in soil and wastewater every day, surveillance systems use time-series anomaly detection to flag specifically when an unknown cluster starts growing exponentially across multiple weeks or cities.</li>
</ul>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Jumper et al. (2021), <a href="https://www.nature.com/articles/s41586-021-03819-2" target="_blank" rel="noopener noreferrer">AlphaFold 2</a> · Abramson et al. (2024), <a href="https://www.nature.com/articles/s41586-024-07487-w" target="_blank" rel="noopener noreferrer">AlphaFold 3</a></li>
    <li>Google DeepMind (2025), <a href="https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/" target="_blank" rel="noopener noreferrer">AlphaEvolve</a> · Brixi et al. (2025), <a href="https://arcinstitute.org/tools/evo2" target="_blank" rel="noopener noreferrer">Evo 2</a> · <a href="https://www.nature.com/articles/s41587-023-01773-0" target="_blank" rel="noopener noreferrer">Foldseek</a></li>
    <li><em>Full biophysical dihedral/SE(3) framing &amp; FAPE/GLM equations:</em> <a href="advanced.html#bio-preliminaries">Advanced Math &amp; Theory → Module 07</a></li>
  </ul>
</div>
`
    }
  ]
});