The goal is to implement and analyze a robust and fast AMP algorithm for general non-symmetric matrices 


Refs : 2411.02764v1 and  Approximate Message Passing for general non-Symmetric random matrices 



Libs - Numba or JAX or Torch and depending on what I need to brush up for my upcoming DeepMind interviews).

Algorithms - 1. Standard AMP (as a failing baseline).

2. General Non-Symmetric AMP 

3. Fast Robust AMP, Spectral Cleaning and Clipped AMP iterations 



Data : Generative synthetic matrices to strictly control the theory:

Clean matrices (Symmetric GOE, and Non-Symmetric correlated/Sparse matrices).

Adversarially corrupted matrices (e.g., Principal Minor Corruptions) to break the standard assumptions.



Metric : 1. Stability:  convergence of the Robust/Non-Symmetric AMP on corrupted/correlated data, exactly where Standard AMP diverges.

2. Speed: Benchmarking the execution time to prove the $O(n^3)$ efficiency of the "Fast" robust approach.

3. Theory vs Practice: The exact visual overlay of the empirical MSE trajectory with the deterministic 1D State Evolution theoretical curve.



This feels ambitious but it's incremental and I've not worked on this before;



Please let me know if this proposal is validated.

Best regards,