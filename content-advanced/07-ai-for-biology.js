window.ML_MODULES = window.ML_MODULES || [];

window.ML_MODULES.push({
  id: "ai-for-biology",
  number: "07",
  title: "ML for Biology: AlphaFold, AlphaEvolve & Metagenomic Surveillance",
  subtitle: "Biophysical problem framing, SE(3) protein geometry, Evoformer vs. AF3 Diffusion, evolutionary LLM program synthesis, and open-set pathogen genomics.",
  readingTime: "38 min",
  sections: [
    {
      id: "bio-preliminaries",
      title: "7.1 Biological Preliminaries for ML Practitioners",
      summary: "Central dogma, amino acid rotamers & backbone dihedral angles (phi, psi, omega), folding hierarchy, Anfinsen's thermodynamic hypothesis, and MSA co-evolutionary couplings.",
      html: String.raw`
<p>
  To frame molecular biology cleanly as ML problems, start with the physical representation of macromolecules:
</p>
<ul>
  <li><strong>Central Dogma &amp; Sequence Alphabet:</strong> Genomic DNA ($4$ bases: A, C, G, T) is transcribed into mRNA and translated in triplets (codons) into proteins over the $20$-letter canonical amino acid alphabet $\mathcal{A}^{20}$. Each amino acid shares an identical backbone ($\text{N}-\text{C}_\alpha-\text{C}(=\text{O})$) and differs only by its sidechain $R$ (encoding hydrophobicity, charge, steric bulk, and H-bonding).</li>
  <li><strong>Backbone Geometry &amp; Degrees of Freedom:</strong> Peptide bonds ($\text{C}-\text{N}$) are planar ($\omega \approx 180^\circ$ trans). Consequently, the 3D backbone conformation of an $L$-residue protein is compactly parameterized by $L$ pairs of internal <strong>Ramachandran dihedral angles</strong> $(\phi_i, \psi_i) \in [-\pi, \pi]^2$ (or equivalently $L$ rigid local residue frames $T_i = (R_i, t_i) \in SE(3)$) plus up to 4 sidechain torsion angles $\chi_1, \dots, \chi_4$.</li>
  <li><strong>Folding Hierarchy &amp; Anfinsen's Hypothesis:</strong> Primary sequence $\to$ Secondary structure ($\alpha$-helices, $\beta$-sheets) $\to$ Tertiary 3D fold (driven largely by hydrophobic core burial) $\to$ Quaternary multi-chain complexes. Under physiological conditions, <em>Anfinsen's thermodynamic hypothesis</em> posits that the native structure is the unique global minimum of Gibbs free energy $G(x)$ determined solely by the amino acid sequence—making sequence $\to$ structure a well-posed (though rugged) energy-minimization problem.</li>
  <li><strong>MSAs &amp; Co-Evolutionary Couplings:</strong> Homologous sequences mined across species form a <strong>Multiple Sequence Alignment (MSA)</strong> $M \in \mathcal{A}^{N_{\text{seq}}\times L}$. If residue $i$ and $j$ physically touch in 3D, a destabilizing mutation at $i$ is compensated evolutionarily by a paired mutation at $j$. Classical Potts models (DCA / GREMLIN) inferred 3D contacts from direct couplings $J_{ij}(a,b)$ after disentangling transitive chains ($i\leftrightarrow k\leftrightarrow j$); deep models learn these higher-order constraints end-to-end.</li>
</ul>
`
    },
    {
      id: "alphafold-deep-dive",
      title: "7.2 AlphaFold 2 & 3: Framing, Evoformer, IPA, Diffusion & Open Limits",
      summary: "SE(3) symmetry framing, AF2 Evoformer triangular updates & IPA rigid frames + FAPE loss, AF3 unified biomolecular Pairformer + all-atom Diffusion, and unsolved challenges.",
      html: String.raw`
<h4>Problem Framing: $SE(3)$ Symmetry &amp; Geometric Representations</h4>
<p>
  A protein's 3D structure has no canonical coordinate origin or orientation: rotating and translating all atoms by $g = (R, t) \in SE(3)$ leaves the physical molecule unchanged. Predicting raw Cartesian coordinates $(x_1, \dots, x_N) \in \mathbb{R}^{N\times 3}$ directly with a standard MLP/Transformer violates symmetry. Thus structure prediction must either be:
</p>
<ul>
  <li><strong>$SE(3)$-Invariant</strong> when predicting internal features (pairwise distances $d_{ij} = \|x_i - x_j\|_2$, angles, or confidence metrics pLDDT/PAE), OR</li>
  <li><strong>$SE(3)$-Equivariant</strong> when predicting 3D coordinates/frames: $f(g \cdot x) = g \cdot f(x)$.</li>
</ul>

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
    <!-- AF2 -->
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

    <!-- AF3 -->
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
  <div class="diagram-caption">Architectural shift from AF2 to AF3: replacing heavy MSA-track co-attention with the Pairformer, and replacing amino-acid-specific IPA rigid frames with a general all-atom coordinate Diffusion module.</div>
</div>

<h4>AlphaFold 2 (Jumper et al., 2021) — Core Mechanisms</h4>
<ul>
  <li><strong>Evoformer (48 Blocks):</strong> Jointly refines an MSA tensor $(N_{\text{seq}}\times L\times c_m)$ and Pair tensor $(L\times L\times c_z)$. <em>Row-wise gated self-attention</em> over $L$ is biased by the pair matrix $z_{ij}$; <em>Column-wise attention</em> mixes evolutionary homologs; the <em>Outer Product Mean</em> projects MSA correlations into $z_{ij}$; and crucially, <strong>Triangular Multiplicative Updates &amp; Triangular Self-Attention</strong> update edge $(i,j)$ using third-party nodes $k$ ($(i,k), (k,j)$)—directly teaching the pair track the 3D Euclidean triangle inequality ($d_{ij} \le d_{ik} + d_{kj}$).</li>
  <li><strong>Structure Module &amp; Invariant Point Attention (IPA):</strong> Initializes all $L$ residue frames at the origin ($T_i = (I, 0)$) and iteratively updates them over 8 weight-shared layers. IPA places learned query/key/value 3D points inside each residue's <em>local frame</em> $T_i$, transforms them into the global frame, computes Euclidean distances $\|T_i(q_i) - T_j(k_j)\|_2$, and weights value vectors—achieving exact $SE(3)$-equivariance without expensive spherical harmonics (used in SE(3)-Transformers).</li>
  <li><strong>Recycling &amp; FAPE Loss:</strong> Feeds the predicted structure and representations back through Evoformer 3 times (increasing effective depth to $\sim 192$ blocks at zero parameter cost). Trained primarily with <strong>FAPE (Frame Aligned Point Error)</strong>:
    $$
    \mathcal{L}_{\text{FAPE}} = \frac{1}{L^2}\sum_{i,j} \min\!\left(d_{\text{clamp}}, \left\| T_i^{-1} x_j - (T_i^{\text{true}})^{-1} x_j^{\text{true}} \right\|_2\right),
    $$
    which compares every atom $x_j$ inside every residue's local frame $T_i$, making the loss strictly $SE(3)$-invariant and cleanly preserving local domain folds even when relative inter-domain orientations are uncertain. Confidence is reported per-residue via <strong>pLDDT</strong> ($0\text{–}100$ predicted lDDT-C$\alpha$) and pairwise via <strong>PAE</strong> (Predicted Aligned Error).</li>
</ul>

<h4>AlphaFold 3 (Abramson et al., 2024) — Unifying Complexes via Diffusion</h4>
<p>
  AF2's rigid amino-acid frames cannot natively represent arbitrary small-molecule ligands, nucleic acid sugar-phosphate backbones, covalent modifications, or metal ions. AF3 (and open-weights successors like <strong>Boltz-1/2</strong> and <strong>Chai-1</strong>) introduced three architectural breaks:
</p>
<ol>
  <li><strong>MSA Reduction $\to$ Pairformer:</strong> Replaces the heavy MSA track with a tiny 4-block MSA embedder and runs 48 <strong>Pairformer</strong> blocks solely on the $(L \times L)$ pair and $(L)$ single representations, cutting memory and emphasizing geometric consistency.</li>
  <li><strong>All-Atom Coordinate Diffusion (No $SE(3)$ Equivariant Architecture):</strong> Instead of IPA rigid frames, AF3 trains an EDM-style diffusion denoiser directly on noisy all-atom 3D coordinates $x_\sigma = x_{\text{true}} + \sigma \epsilon$ (using random global rotation/translation augmentation during training + weighted rigid-body Kabsch alignment in the MSE loss rather than hard-coded $SE(3)$ equivariance).</li>
  <li><strong>Cross-Distillation:</strong> Distills AF2.3 predictions on disordered regions to teach the diffusion model not to hallucinate fake helices in unstructured loops.</li>
</ol>

<h4>Open Limitations &amp; Things to Improve</h4>
<div class="callout pitfall">
  <div class="callout-title">Active Research Frontiers Beyond AF3</div>
  <ul>
    <li><strong>Dynamics &amp; Conformational Ensembles:</strong> AF2/AF3 predict single low-energy crystal-like states rather than Boltzmann-weighted ensembles ($p(x) \propto e^{-E(x)/k_BT}$), missing allosteric switches, cryptic ligand pockets, and Intrinsically Disordered Proteins (IDPs).</li>
    <li><strong>Point Mutations ($\Delta\Delta G$) &amp; Affinity Scoring:</strong> Folding models predict stable mutant backbones accurately even when a single mutation unfolds the protein physically; they are not calibrated energy functions for binding free energy ($\Delta G_{\text{bind}}$).</li>
    <li><strong>Orphan / De Novo Proteins &amp; Antibody CDR-H3 Loops:</strong> Without deep MSAs (e.g., hypervariable antibody loops or viral proteins), accuracy drops sharply; Protein Language Models (ESM-3, ESMFold) partially compensate via learned sequence priors.</li>
    <li><strong>Diffusion Hallucinations &amp; Physical Chirality:</strong> All-atom diffusion can generate steric clashes, wrong ligand stereochemistry (D vs. L), or spurious secondary structure in disordered regions without classifier-free/physical guidance.</li>
  </ul>
</div>
`
    },
    {
      id: "alphaevolve-evolutionary-ml",
      title: "7.3 AlphaEvolve & Evolutionary LLM Discovery",
      summary: "DeepMind's AlphaEvolve coding-agent loop (MAP-Elites program DB, Gemini Flash+Pro diff mutations, automated evaluator cascades), biological directed evolution parallels, and open bottlenecks.",
      html: String.raw`
<p>
  <strong>AlphaEvolve</strong> (Google DeepMind, May 2025) generalizes the AlphaTensor/FunSearch lineage into an autonomous evolutionary coding agent capable of discovering verifiable algorithms, mathematical constructions, and production systems optimizations (notably beating Strassen's 1969 bound by finding a $4\times 4$ complex matrix multiplication in 48 multiplications, optimizing Borg cluster scheduling, and improving TPU matrix-multiply arithmetic circuits). Crucially, the exact same evolutionary loop maps directly onto <em>in silico</em> biological sequence/protocol design whenever an objective can be evaluated programmatically.
</p>

<h4>Framing as an ML Problem</h4>
<p>
  Given a space of executable programs (or biological sequence/design scripts) $\mathcal{P}$ and an automated deterministic or learned evaluator $h: \mathcal{P} \to \mathbb{R}^k$ returning multi-dimensional fitness and behavioral descriptors $b(p)$:
  $$
  \max_{p \in \mathcal{P}} \; h_1(p) \quad \text{subject to verification constraints } c(p) = \text{pass}.
  $$
  Because $\mathcal{P}$ is discrete, combinatorial, and non-differentiable, gradient descent cannot traverse it. AlphaEvolve treats an ensemble of LLMs as an <strong>informed, semantically aware mutation and crossover operator</strong> inside a Quality-Diversity evolutionary search.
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
  <div class="diagram-caption">AlphaEvolve's asynchronous evolutionary pipeline: LLMs propose structured code diffs rather than full rewrites, grounded strictly by automated evaluators.</div>
</div>

<h4>Architectural Details &amp; Biological Parallels</h4>
<ul>
  <li><strong>Diff-Based Whole-File Evolution:</strong> Unlike FunSearch (which evolved single small functions), AlphaEvolve edits full multi-function codebases via structured <code>SEARCH / REPLACE</code> diffs, allowing coordinated refactoring of complex algorithms and helper subroutines.</li>
  <li><strong>LLM Speed–Quality Ensemble:</strong> Combines a fast model (Gemini Flash) for rapid local hill-climbing and high mutation throughput with a frontier reasoning model (Gemini Pro) for rare conceptual leaps.</li>
  <li><strong>MAP-Elites &amp; Island Model:</strong> Maintains isolated subpopulations ("islands") and partitions the archive into behavioral niches so suboptimal stepping-stone ideas aren't prematurely wiped out by a single greedy optimum.</li>
  <li><strong>Cascaded Evaluation:</strong> Runs cheap fast checks (syntax, small $n$ unit tests) before expensive full-scale verification—filtering invalid mutations in milliseconds.</li>
  <li><strong>Connection to Biological Directed Evolution:</strong> In protein/RNA engineering, evolutionary search loops over sequences rather than Python code, pairing generative Protein Language Models (ESM-3, Evo 2) or diffusion backbones (RFdiffusion) with surrogate fitness predictors (active learning / Bayesian Optimization) and closed-loop wet-lab robotic assays.</li>
</ul>

<h4>What Remains to Improve</h4>
<p>
  <strong>The Verifiability Bottleneck:</strong> AlphaEvolve excels only when a fast, exact, un-gameable evaluator $h(p)$ exists (math proofs, compiler latency, simulator scores). Applying it to biology hits two walls: (1) <em>Reward hacking against learned surrogates</em>—if $h$ is an ML fitness predictor rather than wet-lab reality, evolution exploits OOD blind spots in the surrogate; (2) <em>Evaluation latency</em>—wet-lab synthesis and assays take days rather than milliseconds, requiring sample-efficient Bayesian active learning and uncertainty-aware ensembles (e.g., Epistemic Neural Networks) rather than millions of cheap mutations.
</p>
`
    },
    {
      id: "metagenomic-surveillance",
      title: "7.4 Metagenomic Surveillance: OOD Pathogen Detection & Epidemiological ML",
      summary: "Hypothesis-free wastewater/clinical sequencing, 99%+ host-background imbalance, open-set novel pathogen detection with Genomic FMs, Negative-Binomial growth models, and kitome decontamination.",
      html: String.raw`
<p>
  Traditional clinical diagnostics (PCR, targeted panels) require knowing the pathogen's genome <em>a priori</em>. <strong>Metagenomic Next-Generation Sequencing (mNGS)</strong> sequences <em>all</em> nucleic acids in an environmental (wastewater, air filters, livestock) or clinical sample without target bias—enabling hypothesis-free early warning of novel zoonotic spillovers, cryptic variants, and antimicrobial resistance (AMR) spread (e.g., the Nucleic Acid Observatory).
</p>

<h4>Core Statistical &amp; ML Challenges</h4>
<ol>
  <li><strong>Extreme Needle-in-a-Haystack Imbalance:</strong> A wastewater or clinical swab contains $99\%\text{–}99.999\%$ host (human), dietary, bacterial commensal, and harmless bacteriophage reads; an emerging virus may appear at $10^{-6}$ relative abundance.</li>
  <li><strong>Open-Set / Out-of-Distribution (OOD) Novelty:</strong> Standard taxonomic classifiers (<code>Kraken2</code> exact $k$-mer hashing, <code>BLAST</code>/<code>Minimap2</code> alignment) only detect pathogens close to known reference databases. A novel coronavirus or arena-virus sharing only $40\text{–}60\%$ nucleotide identity ("viral dark matter") drops into the unclassified bin unless detected via distant protein-structure homology or foundation-model sequence priors.</li>
  <li><strong>Short, Noisy, Fragmented Reads:</strong> Illumina ($150\text{ bp}$) reads lose long-range genomic context; Nanopore long reads carry higher indel error rates unless basecalled by modern CTC/Transformer models.</li>
  <li><strong>Reagent &amp; Cross-Sample Contamination ("Kitome" &amp; Index Hopping):</strong> Ultra-low biomass samples amplify trace microbial DNA from extraction kits and sequencing flowcells, creating false-positive outbreak alarms if not modeled statistically.</li>
</ol>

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
  <div class="diagram-caption">End-to-end metagenomic biosurveillance stack combining fast $k$-mer filtering, foundation-model OOD detection on unaligned reads, and longitudinal epidemiological growth inference.</div>
</div>

<h4>ML Methods Across the Surveillance Stack</h4>
<ul>
  <li><strong>Probabilistic Sketching &amp; Host Filtering:</strong> Locality-sensitive hashing (<code>MinHash</code> / FracMinHash via <code>Sourmash</code>) compresses terabytes of reads into $O(10^3)$ hash sketches for rapid Jaccard similarity and containment queries before neural models ever run.</li>
  <li><strong>Genomic Foundation Models for Unclassified Reads:</strong> Long-context DNA models (<strong>Evo 2</strong>, <strong>HyenaDNA</strong>, <strong>Nucleotide Transformer</strong>) trained autoregressively or via masked language modeling across all domains of life learn codon periodicity, viral promoter syntax, and open-reading-frame grammar—detecting novel viral contigs or engineered synthetic constructs even with zero BLAST hits via likelihood anomaly scores and embedding clustering.</li>
  <li><strong>Structure-Aware Remote Homology &amp; AMR Prediction:</strong> Translating contigs in 6 reading frames, predicting structures with ESMFold / ESM-2, and searching structural databases with <strong>Foldseek</strong> discovers divergent viral RNA polymerases ($RdRp$) or novel $\beta$-lactamase antibiotic-resistance enzymes whose amino acid sequences diverged past $20\%$ identity while preserving active-site 3D folds.</li>
  <li><strong>Longitudinal Exponential-Growth Detection (Pathogen-Agnostic Early Warning):</strong> Rather than flagging any weird sequence (too many harmless novel phages!), surveillance tracks anonymous $k$-mer or embedding-cluster counts $Y_{c,t}$ across time $t$ and geography using overdispersed <strong>Negative-Binomial / Poisson-LogNormal GLMs</strong>:
    $$
    \log \mathbb{E}[Y_{c,t}] = \log D_t + \alpha_c + r_c \, t,
    $$
    where $D_t$ is total sequencing depth offset and $r_c > 0$ tests for sustained exponential growth (doubling time $\ln 2 / r_c$) while filtering zero-slope environmental noise and inverse-abundance negative-control contaminants (e.g., <code>decontam</code>).</li>
</ul>

<div class="callout insight">
  <div class="callout-title">Key Papers &amp; References</div>
  <ul>
    <li>Jumper et al. (2021), <a href="https://www.nature.com/articles/s41586-021-03819-2" target="_blank" rel="noopener noreferrer">Highly accurate protein structure prediction with AlphaFold (AF2)</a></li>
    <li>Abramson et al. (2024), <a href="https://www.nature.com/articles/s41586-024-07487-w" target="_blank" rel="noopener noreferrer">Accurate structure prediction of biomolecular interactions with AlphaFold 3</a></li>
    <li>Google DeepMind (2025), <a href="https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/" target="_blank" rel="noopener noreferrer">AlphaEvolve: A Gemini-powered coding agent for designing advanced algorithms</a></li>
    <li>Brixi et al. (2025), <a href="https://arcinstitute.org/tools/evo2" target="_blank" rel="noopener noreferrer">Evo 2 Genome Modeling</a>; van Kempen et al. (2023), <a href="https://www.nature.com/articles/s41587-023-01773-0" target="_blank" rel="noopener noreferrer">Foldseek Structural Search</a></li>
  </ul>
</div>
`
    }
  ]
});
