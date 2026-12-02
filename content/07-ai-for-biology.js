window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "ai-for-biology",
  number: "07",
  title: "ML for Biology: AlphaFold, AlphaEvolve & Metagenomic Surveillance",
  subtitle: "Essential bio concepts for ML engineers, AlphaFold 2 vs. 3 framing & open challenges, AlphaEvolve's evolutionary coding loop, and metagenomic OOD surveillance.",
  readingTime: "24 min",
  sections: [
    {
      id: "bio-preliminaries",
      title: "7.1 Biology Essentials for ML Engineers",
      summary: "DNA/RNA/proteins as discrete sequences, why 1D sequence dictates 3D fold, backbone dihedral angles, and how MSAs reveal 3D residue contacts.",
      html: String.raw`
<div class="prose-with-aside">
  <div class="prose-main">
    <ul>
      <li><strong>Sequences as Discrete Alphabets:</strong> DNA is a 4-letter sequence ($\{A,C,G,T\}$), translated into proteins over a <strong>20-letter amino acid alphabet</strong>. Every amino acid shares the same backbone atoms ($\text{N}-\text{C}_\alpha-\text{C}$) and differs by its chemical sidechain (hydrophobic, charged, bulky, etc.).</li>
      <li><strong>Why 1D Sequence Predicts 3D Shape (Anfinsen's Principle):</strong> In water, hydrophobic sidechains tuck inside and charged sidechains face outward, folding the chain into a low-energy 3D structure ($\alpha$-helices, $\beta$-sheets, tertiary folds) whose shape determines what the protein binds or catalyzes.</li>
      <li><strong>Multiple Sequence Alignments (MSAs) &amp; Co-Evolution:</strong> Aligning the same gene across hundreds of related species creates an MSA matrix ($N_{\text{species}} \times L$). If residue $i$ and residue $j$ physically touch in 3D, a mutation at $i$ often forces a compensatory mutation at $j$ across evolution—giving ML models strong pairwise 3D contact signals straight from raw sequences.</li>
    </ul>
  </div>
  <aside class="margin-aside">
    <div class="margin-aside-title">Protein Folding Hierarchy</div>
    <svg viewBox="0 0 300 145" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="1D amino acid sequence to 2D motifs to 3D fold">
      <style>
        .bh-b { fill: var(--surface); stroke: var(--border-strong); stroke-width: 1.3; rx: 6; }
        .bh-hi { fill: var(--teal-soft); stroke: var(--teal); stroke-width: 1.4; rx: 6; }
        .bh-t { font-family: var(--font-mono); font-size: 9.8px; fill: var(--ink); }
      </style>
      <rect x="20" y="10" width="260" height="32" class="bh-b"/><text x="150" y="30" text-anchor="middle" class="bh-t">1° Sequence: M-K-T-L-V-A... (20 AAs)</text>
      <rect x="20" y="54" width="260" height="32" class="bh-b"/><text x="150" y="74" text-anchor="middle" class="bh-t">2° Motifs: α-helices &amp; β-sheets</text>
      <rect x="20" y="98" width="260" height="34" class="bh-hi"/><text x="150" y="119" text-anchor="middle" class="bh-t">3°/4° Fold: 3D Coords &amp; Complexes</text>
    </svg>
    <div class="diagram-caption">MSA co-evolution bridges 1D sequences directly to 3D distance constraints.</div>
  </aside>
</div>
`
    },
    {
      id: "alphafold-deep-dive",
      title: "7.2 AlphaFold 2 & 3: Problem Framing, Architecture & What to Improve",
      summary: "SE(3) symmetry framing, AF2 Evoformer + IPA rigid frames vs. AF3 Pairformer + all-atom diffusion, and unsolved frontiers (dynamics, mutations, orphan proteins).",
      html: String.raw`
<h4>Framing Protein Folding as an ML Problem</h4>
<p>
  Rotating or translating a molecule in 3D space doesn't change the molecule. If a model predicted raw $(x, y, z)$ coordinates with a naive Transformer, rotating the input frame would scramble predictions. Structure models must therefore be either <strong>rotation/translation-invariant</strong> (predicting internal distances/angles) or <strong>equivariant</strong> (rotating the input rotates the output identically).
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
    <text x="180" y="20" text-anchor="middle" class="a-hd">AlphaFold 2 (Proteins · Rigid Frames)</text>
    <rect x="25" y="38" width="135" height="36" class="a-box"/><text x="92" y="54" text-anchor="middle" class="a-sub">MSA (N_seq × L)</text><text x="92" y="67" text-anchor="middle" class="a-sub">Primary input</text>
    <rect x="195" y="38" width="145" height="36" class="a-box"/><text x="267" y="54" text-anchor="middle" class="a-sub">Pair Repr (L × L)</text><text x="267" y="67" text-anchor="middle" class="a-sub">Residue couplings</text>
    <rect x="25" y="94" width="315" height="50" class="a-blue"/>
    <text x="182" y="114" text-anchor="middle" class="a-sub">48× Evoformer Blocks (Heavy MSA + Pair)</text>
    <text x="182" y="131" text-anchor="middle" class="a-sub">Row/Col Attn · Outer Prod Mean · Triangle Updates</text>
    <rect x="25" y="162" width="315" height="44" class="a-teal"/>
    <text x="182" y="180" text-anchor="middle" class="a-sub">Structure Module: IPA (SE(3)-Equivariant)</text>
    <text x="182" y="196" text-anchor="middle" class="a-sub">Backbone rigid frames T_i + χ angles + FAPE loss</text>
    <line x1="92" y1="74" x2="92" y2="94" class="a-line"/><line x1="267" y1="74" x2="267" y2="94" class="a-line"/><line x1="182" y1="144" x2="182" y2="162" class="a-line"/>

    <line x1="380" y1="12" x2="380" y2="215" stroke="var(--border)" stroke-dasharray="4 4"/>

    <text x="575" y="20" text-anchor="middle" class="a-hd">AlphaFold 3 (All Biomolecules · Diffusion)</text>
    <rect x="415" y="38" width="320" height="36" class="a-box"/>
    <text x="575" y="54" text-anchor="middle" class="a-sub">Proteins + DNA/RNA + Ligands + Ions + PTMs</text>
    <text x="575" y="67" text-anchor="middle" class="a-sub">4× MSA Module (subordinate; feeds Pair Repr)</text>
    <rect x="415" y="94" width="320" height="48" class="a-blue"/>
    <text x="575" y="114" text-anchor="middle" class="a-sub">48× Pairformer (Operates only on Pair + Single)</text>
    <text x="575" y="131" text-anchor="middle" class="a-sub">No MSA track · Triangle Updates + Pair-biased Attn</text>
    <rect x="415" y="160" width="320" height="48" class="a-teal"/>
    <text x="575" y="179" text-anchor="middle" class="a-sub">All-Atom Diffusion Module (No IPA / No Frames!)</text>
    <text x="575" y="196" text-anchor="middle" class="a-sub">Denoises raw 3D coords directly (EDMs + RMSD alignment)</text>
    <line x1="575" y1="74" x2="575" y2="94" class="a-line"/><line x1="575" y1="142" x2="575" y2="160" class="a-line"/>
  </svg>
  <div class="diagram-caption">AF2 used heavy MSA co-attention and amino-acid rigid frames; AF3 simplifies the trunk (Pairformer) and replaces frames with general all-atom diffusion so ligands, DNA, RNA, and ions work in one model.</div>
</div>

<ul>
  <li><strong>AlphaFold 2 (Single Proteins):</strong> Runs 48 <em>Evoformer</em> blocks exchanging information between the MSA track and an $L \times L$ pairwise distance/coupling track (using <strong>Triangular Updates</strong> so distances obey the 3D triangle inequality). The Structure Module uses <strong>Invariant Point Attention (IPA)</strong> to iteratively place rigid amino-acid frames in 3D, trained with <strong>FAPE loss</strong> (measuring atom errors in every residue's local frame) and 3× recycling. Outputs per-residue confidence (<strong>pLDDT</strong>) and domain-alignment confidence (<strong>PAE</strong>).</li>
  <li><strong>AlphaFold 3 (Unified Biomolecular Complexes):</strong> Because small-molecule drugs, DNA/RNA, and ions don't share amino-acid rigid frames, AF3 (plus open models like Boltz-1/2 and Chai-1) shrinks the MSA block, runs 48 <strong>Pairformer</strong> blocks on the pair representation, and uses an <strong>all-atom Diffusion module</strong> that denoises raw 3D atomic coordinates directly (trained with random rotation/translation data augmentation).</li>
  <li><strong>What Still Needs Improvement:</strong>
    <ul>
      <li><em>Dynamics &amp; Ensembles:</em> Predicts single static crystal-like snapshots rather than physical conformational ensembles or disordered proteins (IDPs).</li>
      <li><em>Mutational Effects ($\Delta\Delta G$):</em> Often folds destabilizing single-point mutants into the native shape anyway—not a calibrated binding-affinity or stability predictor.</li>
      <li><em>Orphan Proteins &amp; Antibody Loops:</em> Accuracy drops when MSAs are shallow (antibodies, fast-mutating viruses); Diffusion can also hallucinate steric clashes or wrong chirality without physical checks.</li>
    </ul>
  </li>
</ul>
`
    },
    {
      id: "alphaevolve-evolutionary-ml",
      title: "7.3 AlphaEvolve & Evolutionary ML Discovery",
      summary: "How DeepMind's AlphaEvolve pairs LLMs with evolutionary MAP-Elites search and automated verifiers for algorithms and biological design.",
      html: String.raw`
<p>
  <strong>AlphaEvolve</strong> (Google DeepMind, 2025) is an autonomous evolutionary coding agent built to discover better algorithms, mathematical bounds, and systems kernels (e.g., improving Strassen's matrix-multiplication bound, TPU circuit layouts, and Borg cluster scheduling). In biology, the same evolutionary search pattern powers <em>in silico</em> directed evolution of proteins, enzymes, and genetic circuits.
</p>
<p>
  <strong>ML Problem Framing:</strong> Searching discrete code or DNA/protein sequences for a hard-to-reach optimum cannot use gradient descent. Instead, AlphaEvolve treats LLMs as smart, semantically informed <strong>mutation and crossover operators</strong> inside an evolutionary archive grounded by automated evaluators.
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
    <text x="97" y="79" text-anchor="middle" class="e-txt">Program Database</text>
    <text x="97" y="96" text-anchor="middle" class="e-sub">MAP-Elites + Islands</text>
    <text x="97" y="111" text-anchor="middle" class="e-sub">Diverse high-fitness elites</text>

    <rect x="215" y="55" width="150" height="72" class="e-box"/>
    <text x="290" y="79" text-anchor="middle" class="e-txt">Prompt Sampler</text>
    <text x="290" y="96" text-anchor="middle" class="e-sub">Parent + Inspiration code</text>
    <text x="290" y="111" text-anchor="middle" class="e-sub">+ evaluator feedback</text>

    <rect x="405" y="55" width="160" height="72" class="e-blue"/>
    <text x="485" y="79" text-anchor="middle" class="e-txt">LLM Diff Ensemble</text>
    <text x="485" y="96" text-anchor="middle" class="e-sub">Flash (high throughput)</text>
    <text x="485" y="111" text-anchor="middle" class="e-sub">+ Pro (deep breakthroughs)</text>

    <rect x="605" y="55" width="135" height="72" class="e-teal"/>
    <text x="672" y="79" text-anchor="middle" class="e-txt">Evaluator Cascade</text>
    <text x="672" y="96" text-anchor="middle" class="e-sub">Fast sanity tests →</text>
    <text x="672" y="111" text-anchor="middle" class="e-sub">Exact verifier / sim</text>

    <line x1="175" y1="91" x2="215" y2="91" class="e-arr"/>
    <line x1="365" y1="91" x2="405" y2="91" class="e-arr"/>
    <line x1="565" y1="91" x2="605" y2="91" class="e-arr"/>
    <path d="M 672 127 L 672 162 L 97 162 L 97 127" class="e-arr"/>
    <text x="385" y="154" text-anchor="middle" class="e-sub">Verified score + diversity niche insertion (zero hallucination survival)</text>
  </svg>
  <div class="diagram-caption">AlphaEvolve's loop: LLMs generate targeted code diffs while an automated evaluator cascade filters hallucinations and keeps diverse high-scoring solutions alive via MAP-Elites.</div>
</div>

<ul>
  <li><strong>Key Design Tricks:</strong> Uses structured whole-file diffs (not tiny single-function rewrites), mixes fast Gemini Flash throughput with deeper Pro reasoning leaps, maintains diverse <em>MAP-Elites / island</em> niches so promising stepping stones aren't wiped out early, and runs cheap fast unit checks before expensive full benchmarks.</li>
  <li><strong>Biggest Bottleneck in Biology:</strong> Code/math has fast, exact, un-gameable verifiers; wet-lab biology does not. When replacing exact verifiers with learned ML fitness surrogates, evolution can <strong>reward-hack</strong> blind spots in the surrogate—so biological applications rely on uncertainty-aware Bayesian active learning paired with robotic lab assays.</li>
</ul>
`
    },
    {
      id: "metagenomic-surveillance",
      title: "7.4 Metagenomic Surveillance: OOD Pathogen Detection & Growth ML",
      summary: "Hypothesis-free wastewater/clinical sequencing, extreme host-background imbalance, detecting novel pathogens with Genomic FMs + Foldseek, and Negative-Binomial outbreak tracking.",
      html: String.raw`
<p>
  Standard PCR tests only catch pathogens you already know to look for. <strong>Metagenomic surveillance</strong> sequences <em>all</em> DNA/RNA in wastewater, air filters, or clinical swabs to catch emerging pandemics, unknown variants, and antimicrobial resistance (AMR) early.
</p>
<p>
  <strong>Why It Is a Hard ML Problem:</strong> (1) <strong>Extreme imbalance</strong>—$99\%\text{–}99.999\%$ of reads are human, food, or harmless gut bacteria; (2) <strong>Open-set / OOD novelty</strong>—traditional reference tools (<code>Kraken2</code>, <code>BLAST</code>) miss novel pathogens that share little sequence identity with known genomes; and (3) <strong>Lab contamination ("kitome")</strong> creates false positives at ultra-low viral abundance.
</p>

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
    <rect x="12" y="45" width="118" height="72" class="m-box"/>
    <text x="71" y="68" text-anchor="middle" class="m-txt">1. Host Depletion</text>
    <text x="71" y="84" text-anchor="middle" class="m-sub">k-mer / MinHash</text>
    <text x="71" y="99" text-anchor="middle" class="m-sub">Sketching (99% drop)</text>

    <rect x="155" y="45" width="135" height="72" class="m-box"/>
    <text x="222" y="68" text-anchor="middle" class="m-txt">2. Known Taxa</text>
    <text x="222" y="84" text-anchor="middle" class="m-sub">Kraken2 / Alignment</text>
    <text x="222" y="99" text-anchor="middle" class="m-sub">+ Kitome Decontam</text>

    <rect x="315" y="45" width="195" height="72" class="m-blue"/>
    <text x="412" y="68" text-anchor="middle" class="m-txt">3. "Dark Matter" OOD ML</text>
    <text x="412" y="84" text-anchor="middle" class="m-sub">Genomic FMs (Evo 2 / HyenaDNA)</text>
    <text x="412" y="99" text-anchor="middle" class="m-sub">+ ESM-2 / Foldseek Structural AMR</text>

    <rect x="535" y="45" width="212" height="72" class="m-teal"/>
    <text x="641" y="68" text-anchor="middle" class="m-txt">4. Longitudinal Anomaly</text>
    <text x="641" y="84" text-anchor="middle" class="m-sub">Negative-Binomial / Hawkes GLM</text>
    <text x="641" y="99" text-anchor="middle" class="m-sub">Exponential growth r(t) detection</text>

    <line x1="130" y1="81" x2="155" y2="81" class="m-arr"/>
    <line x1="290" y1="81" x2="315" y2="81" class="m-arr"/>
    <line x1="510" y1="81" x2="535" y2="81" class="m-arr"/>
  </svg>
  <div class="diagram-caption">Surveillance pipeline: fast $k$-mer sketches filter host noise, Genomic Foundation Models &amp; Foldseek catch novel "dark matter" threats, and longitudinal time-series models flag exponential spread.</div>
</div>

<ul>
  <li><strong>Fast Filtering &amp; Decontamination:</strong> Locality-sensitive $k$-mer sketches (<code>MinHash / Sourmash</code>) drop known host/commensal background cheaply before heavy models run, while negative-control models (<code>decontam</code>) filter reagent contamination.</li>
  <li><strong>Genomic Foundation Models &amp; Structural Homology:</strong> Long-context DNA models (<strong>Evo 2</strong>, <strong>HyenaDNA</strong>) detect novel viral grammar and synthetic/divergent contigs with zero BLAST hits; translating unknown reads into proteins and running <strong>ESMFold / Foldseek</strong> catches distant viral polymerases and novel AMR enzymes whose 3D fold stayed conserved even after sequence identity dropped below $20\%$.</li>
  <li><strong>Pathogen-Agnostic Exponential-Growth Detection:</strong> Because harmless novel phages appear constantly, modern surveillance tracks anonymous $k$-mer or embedding-cluster counts over time with overdispersed <strong>Negative-Binomial GLMs</strong>—alerting specifically when an unknown cluster exhibits sustained exponential growth ($r_c &gt; 0$) across locations rather than flat background noise.</li>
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
