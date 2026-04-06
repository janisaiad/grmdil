## Feedback on the AMP solo project proposal

### Why this is a strong direction

- **Clear narrative**: You have a natural ladder (standard AMP fails → non-symmetric AMP → robust/fast variants) with synthetic data where ground truth and assumptions are explicit. That is exactly what makes a solo project defensible: you can show *when* and *why* each method works.
- **Theory–experiment loop**: Matching empirical MSE to a 1D state evolution (SE) curve is the right “signature” result for AMP-style work, provided the model matches the assumptions under which SE was proved.
- **Interview alignment**: Implementing AMP in JAX (or PyTorch) forces you to think about vectorization, autodiff-adjacent numerics, and scaling — all relevant for research engineering interviews. Numba is fine for a CPU baseline but JAX/Torch will scale cleaner to benchmarks and optional GPU.

### Scope and risk management (so it stays incremental)

- **Non-symmetric AMP** is a real step up from symmetric Bayes-optimal AMP: denoisers, state variables, and SE can be more involved. Treat **symmetric GOE + standard AMP + SE** as Milestone 0 even if you later “demote” it to appendix material — it validates your pipeline (metrics, plotting, SE solver).
- **“Fast” robust methods** (spectral init, clipping, robust iterations) should be scoped as *one* coherent story: e.g. “we stabilize iteration and reduce cost per step under structured corruption,” not every variant in the literature at once.
- **Principal minor / structured corruption**: Excellent for breaking naive assumptions; document precisely *which* assumption fails (e.g. independence structure, rotation invariance, entrywise model) so professors see you are not mixing apples and oranges.

### References (what to align on paper)

- Keep **arXiv:2411.02764v1** and the **“Approximate Message Passing for general non-symmetric random matrices”** line as the backbone; add **one** canonical textbook or review chapter on AMP/SE if your course expects classical citations.
- Before locking SE plots, verify for each algorithm **which SE** you are plotting (symmetric vs non-symmetric recursion, real vs complex, Bayes-optimal vs mismatched denoiser). A short “SE assumptions” subsection in the write-up prevents easy criticism.

### Metrics — sharpen the claims

- **Stability**: Define convergence operationally (fixed point residual, MSE plateau, divergence criterion). Show side-by-side trajectories on identical seeds; that is more convincing than a single success rate number.
- **Speed**: Be careful with **\(O(n^3)\)** language: many AMP variants are **\(O(n^2)\) per iteration** with **\(T\)** iterations; “fast” often means **fewer iterations** or **cheaper spectral preprocessing**, not always a different asymptotic per-step cost. Report **time vs \(n\)** on a log–log scale and state **per-iteration** vs **total** cost separately.
- **Theory vs practice**: For overlays, fix **one** clean setting first (e.g. Gaussian design, known priors/denoiser) where SE is known to hold; then stress-test corruption and comment honestly where SE is heuristic or unknown.

### Suggested implementation order (practical)

1. Data generators: GOE, non-symmetric Gaussian with controlled correlation/sparsity, corruption modules (minor, outliers, clipping).
2. Standard AMP + diagnostics + SE for the symmetric baseline.
3. Non-symmetric AMP from your main reference, reusing the same plotting and benchmarking harness.
4. Robust / spectral / clipped pipeline only after (2–3) reproduce published qualitative behavior on clean data.

### Libraries — short recommendation

- **JAX** if you want a single stack for fast numerics, vmap/pmap-style experiments, and habits that transfer to ML research codebases.
- **PyTorch** if you already optimize interview prep around torch-style workflows and want minimal context switching.
- **Numba** as an optional **sanity-check** reference implementation for small \(n\), not as the primary scaling story.

### One paragraph you could send back to professors (optional)

You might add that you will **phase-gate** the project: symmetric baseline + SE validation first, then non-symmetric AMP, then robust/fast variants under corruption, with reproducible seeds and open metrics (MSE trajectory, wall-clock, iteration counts). That signals ambition without hiding dependency risk.

### arXiv:2411.02764v1 (principal minor robust AMP) — honest take

- **Reproducibility**: The authors describe a Python implementation (Section 1.3) but, as of a public search, there is no linked repository. That is a real gap: runtime claims, baseline implementations, and hyperparameter choices cannot be audited independently. Your project can **close that gap** by shipping a documented JAX reference (see `grmdil.amp` in this repo).
- **Complexity**: The main theorem states total time **\(O(\varepsilon n^3 \log n)\)** for spectral cleaning (Lemma on efficient spectral cleaning), not a blanket **\(O(n^3)\)** “fast” claim. The while-loop is inherently **sequential** (each removal changes the matrix); JAX helps with **per-step** matvecs and eigensolvers, not with parallelizing the loop itself.
- **Threshold \(K\)**: The theory sets **\(K = 5\,\mathbb{E}\|X\|_{\mathrm{op}}\)** for the clean model. In synthetic GOE experiments you can use the standard edge scale (implemented as `expected_op_norm_goe()` \(\approx 2\) for their variance \(1/n\) scaling). Outside that model, **\(K\) is unknown** unless you estimate or cross-validate — state that explicitly in the report.
- **Clipping constant \(C_T\)**: Definition gives **\(\mathrm{cutoff}(\varepsilon)=\sqrt{C_T\log(1/\varepsilon)}\)** with “appropriately large” \(C_T\) depending on \(T\); the footnote suggests **\(C_T=16\)** in practice. Treat **\(C_T\)** as a **logged hyperparameter** (grid search or sensitivity curves), not as magic from the proof — the theory only needs existence of *some* large enough constant.
- **Baselines**: If “naive spectral cleaning” matches their method on their single reported point, that is scientifically interesting: it motivates **more regimes** (\(n\), \(\varepsilon\), corruption geometry) rather than dismissing either method. Your synthetic suite is the right tool.
- **Difficulty**: Implementing Algorithms (Robust AMP) and (Spectral cleaning) from `principal.tex` is **moderate**: the math is explicit, but numerical stability and hyperparameters need small-\(n\) tests first. JAX is a good fit; use **exact `eigh` on small \(n\)** for debugging, then swap in power iteration for scaling if you need it.

---

*Assistant notes (not for email): This file captures technical scoping ideas; trim or paste sections into your actual email as needed.*
