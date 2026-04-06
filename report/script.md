# Script de presentation

This file follows the new deck in `report/beamer.tex`. It is intentionally short, readable aloud, and aligned with the current codebase.

## Title

The title is *Fast, Robust and General AMP*. Fast, because the project is implemented in a single JAX stack with vectorized matrix--vector operations and reusable experiment scripts. Robust, because part of the work studies structured corruption and how to stabilize AMP through spectral cleaning and clipping. General, because the project goes beyond the homogeneous Wigner model and implements AMP with variance profile $S$ and correlation profile $T$.

The big picture is not “AMP solves everything”. The real question is: when does AMP remain stable, and how must the Onsager correction change when the matrix model changes?

## Slide 1 — Why this project

I summarize the project in three directions. First, the symmetric baseline: standard AMP on GOE, where the role of Onsager is very clear. Second, robust AMP under structured corruption, where naive AMP can fail badly unless the matrix is cleaned first. Third, non-symmetric AMP, where rows and columns are no longer interchangeable and the Onsager correction becomes vector-valued.

All of these algorithms still share the same shape: matrix times denoiser minus Onsager. What changes is how the Onsager term is computed, and which asymptotic law is supposed to describe the iteration.

## Slide 2 — Three AMP updates

This slide places the three main recursions side by side.

The first row is the classical symmetric Wigner case, with the scalar Onsager coefficient given by the average derivative.

The second row is the general non-symmetric setting. The matrix is written as $W = S^{\odot 1/2}\odot X$, where $S$ controls variances and $T$ controls transpose-pair correlations. The Onsager correction is no longer one scalar; it becomes a per-index quantity built from $V$.

The third row is the robust setting. We start from a corrupted matrix, clean it spectrally, and then run a clipped AMP iteration on the cleaned matrix.

If I need to shorten this slide, I only say: scalar Onsager, vector Onsager, then cleaning plus clipping.

## Slide 3 — Baseline: why Onsager matters

This is the simplest sanity check in the whole project. On a GOE matrix with identity denoiser, standard AMP should keep the empirical variance stable, exactly as state evolution predicts. If I remove Onsager, I get an iteration that behaves like a power method and the variance blows up.

So this slide is not just a toy example. It explains why the Onsager term is the core object in the rest of the talk.

## Slide 4 — General AMP: sanity check on Wigner

Now I use the non-symmetric code on a matrix that is actually homogeneous and symmetric. In that case, the general Onsager formula should collapse back to the usual scalar Onsager from standard AMP.

That is what the figure shows: the variance trajectories coincide, and the pointwise difference between the two implementations is essentially machine precision. This is an important coding check, because it shows that the general implementation really contains the standard one as a special case.

## Slide 5 — Robust AMP

This slide has two messages.

On the left, relative MSE versus corruption fraction epsilon. The robust pipeline — spectral cleaning first, clipped AMP second — degrades much more gently than naive AMP on the corrupted matrix.

On the right, the spectral picture. Corruption creates outliers and distorts the useful bulk. After cleaning, the bulk looks much closer to the semicircle-type reference. So the cleaning step is not cosmetic: it directly changes the matrix seen by the iteration.

## Slide 6 — Density evolution versus empirical AMP

Here I return to theory in the non-symmetric setting. The code implements a homogeneous density evolution recursion, and I compare it with empirical AMP on structured matrices.

The main point is that the match is already quite good in a block-correlated model, both for the identity denoiser and for a nonlinear denoiser like tanh. This is one of the strongest “theory meets code” parts of the project.

## Slide 7 — Imaging application

This is compressed sensing, not pixel-wise denoising. I build a synthetic image from sparse DCT coefficients, take Gaussian measurements, then reconstruct with CS-AMP and compare against ISTA.

The point is not to claim that AMP always beats ISTA in every imaging task. The point is narrower: with the same measurement model and the same sparse-coefficient prior, AMP can reach a good reconstruction in fewer iterations when the model lines up with AMP assumptions.

## Slide 8 — Same robust pipeline, different attacks

The theorem-driven robust setting is principal-minor corruption. Here I deliberately step outside that model and reuse the same spectral-cleaning plus clipped-AMP pipeline on other corruptions: sparse scattered perturbations and dense additive GOE noise.

So this slide is a methodological stress test, not a theorem extension. The message is that the same robust recipe can still help outside its cleanest theoretical setting, but that must be presented honestly as empirical evidence.

## Slide 9 — Takeaway

I summarize the talk in four lines.

First, Onsager is essential: it is what separates stable AMP from a diverging power-like iteration.

Second, the project goes beyond Wigner: the same code handles variance and correlation profiles and recovers the standard symmetric case exactly.

Third, robustness is implemented concretely: spectral cleaning plus clipping stabilizes AMP under structured corruption.

Fourth, the repository is not only abstract random-matrix code: it also contains a compressed-sensing application example.

The final point is honesty. Everything here is synthetic and model-controlled. That is a strength for interpretation, but also a limit.

## Slide 10 — Validated predictions

This slide is just the checklist version of the story.

In the first block, I group the baseline and non-symmetric results: standard AMP on GOE, the symmetric reduction, density evolution overlays, and the comparison between AMP, AMP-W, and AMP-Z.

In the robust block, I group the spectral cleaning effect, the MSE improvement under principal-minor corruption, and the alternative-corruption stress test.

In the implementation block, I point out that all of this sits in one JAX codebase and already includes a CS-AMP application and an off-model heavy-tailed warning benchmark.

So the slide is not new science. It is the grading-friendly summary of what was actually checked.

## Thank you

The repository is shown directly on the slide: `github.com/janisaiad/grmdil`.

## Backup — Gaussianity

If someone asks why state evolution is believable at all, I use the histogram slide. The empirical coordinates already look quite Gaussian at finite size, which supports the state-evolution heuristic visually.

## Backup — Three Onsager variants

If someone asks what AMP-W or AMP-Z buy us, I say that they are three ways of estimating the Onsager correction in the same general framework. They are not identical at finite $n$, but they follow the same broad limiting picture.

## Backup — Heavy-tailed warning

If someone asks about limitations, this is the cleanest answer. On Laplace Wigner-like matrices, the Gaussian state-evolution curve is no longer the right guide in the same way. So the project explicitly shows where the Gaussian theory should stop being trusted blindly.
