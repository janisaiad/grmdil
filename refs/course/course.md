Belief Propagation
• Remember, some MAP problems are easy
• Belief Propagation gives exact MAP for chains
• Exact MAP for trees
• Clever Reparameterization
Two Variables
2
1
5 2
0
Va
Vb
2
0
4
1
5
Va
Vb
Add a constant to one θb;k 
Subtract that constant from θab;ik for all ‘i’ 
θ’b;k  =  qb;k
Choose the right constant
Two Variables
2
1
5 2
0
Va
Vb
Mab;0 = 
min
2
0
4
1
5
Va
Vb
θa;0 + θab;00 =  5 + 0
θa;1 + θab;10 =  2 + 1
Choose the right constant
θ’b;k  =  qb;k
Two Variables
2-2
5 5-3
Va
Vb
2
0
4
1
5
Va
Vb
Choose the right constant
θ’b;k  =  qb;k
Two Variables
2
f(a) = 1-2
5 5-3
Va
Vb
θ’b;0  =  qb;0
2
0
4
1
5
Va
Vb
Potentials along the red path add up to 0
Choose the right constant
θ’b;k  =  qb;k
Two Variables
2-2
5 5-3
Va
Vb
Mab;1 = 
min
2
0
1
4
5
Va
Vb
θa;0 + θab;01 =  5 + 1
θa;1 + θab;11 =  2 + 0
Choose the right constant
θ’b;k  =  qb;k
Two Variables
2
f(a) = 1-2
5 5-3
Va
Vb
θ’b;0  =  qb;0
f(a) = 1
2-2
6-1
5
Va
Vb
θ’b;1  =  qb;1
Minimum of min-marginals = MAP estimate
Choose the right constant
θ’b;k  =  qb;k
Two Variables
2
f(a) = 1-2
5 5-3
Va
Vb
θ’b;0  =  qb;0
f*(b) = 0
f*(a) = 1
f(a) = 1
2-2
6-1
5
Va
Vb
θ’b;1  =  qb;1
Choose the right constant
θ’b;k  =  qb;k
Two Variables
2
f(a) = 1-2
5 5-3
Va
Vb
θ’b;0  =  qb;0
f(a) = 1
2-2
6-1
5
Va
Vb
θ’b;1  =  qb;1
We get all the min-marginals of Vb
Choose the right constant
θ’b;k  =  qb;k
Recap
We only need to know two sets of equations
General form of Reparameterization
θ’a;i = θa;i
+ Mba;i
θ’ab;ik = θab;ik- Mab;k
θ’b;k = θb;k- Mba;i
+ Mab;k
Reparameterization of (a,b) in Belief Propagation
Mab;k =  mini { θa;i + θab;ik } 
Mba;i =  0
Three Variables
l1
l0
2
0
4 6
0
1
1
2
3
5 2
0
Va
Vb
1
3
Vc
Reparameterize the edge (a,b) as before
Three Variables
f(a) = 1
l1
2-2
6 6
0-2
l0-1
2
3
5 5-3
Va
Vb
f(a) = 1
1
3
Vc
Reparameterize the edge (a,b) as before
Three Variables
f(a) = 1
l1
2-2
6 6
0-2
l0-1
2
3
5 5-3
Va
Vb
f(a) = 1
1
3
Vc
Reparameterize the edge (a,b) as before
Potentials along the red path add up to 0
Three Variables
f(a) = 1
l1
2-2
6 6
0-2
l0-1
2
3
5 5-3
Va
Vb
f(a) = 1
1
3
Vc
Reparameterize the edge (b,c) as before
Potentials along the red path add up to 0
Three Variables
f(a) = 1
l1
2-2
f(b) = 1
6 12-6-2
l0-1-4-3
5 5-3
Va
Vb
f(a) = 1-5
9
Vc
f(b) = 0
Reparameterize the edge (b,c) as before
Potentials along the red path add up to 0
Three Variables
f(a) = 1
l1
2-2
f(b) = 1
6 12-6-2
l0-1-4-3
5 5-3
Va
Vb-5
9
Vc
f(a) = 1
qc;1
qc;0
f(b) = 0
Reparameterize the edge (b,c) as before
Potentials along the red path add up to 0
Three Variables
f(a) = 1
l1
2-2
f(b) = 1
6 12-6-2
l0-1-4-3
5 5-3
Va
Vb-5
9
f(a) = 1
Vc
qc;1
qc;0
f(b) = 0
f*(c) = 0
f*(b) = 0
f*(a) = 1
Generalizes to any length chain
Three Variables
f(a) = 1
l1
2-2
f(b) = 1
6 12-6-2
l0-1-4-3
5 5-3
Va
Vb-5
9
f(a) = 1
Vc
qc;1
qc;0
f(b) = 0
f*(c) = 0
f*(b) = 0
f*(a) = 1
Only Dynamic Programming
Why Dynamic Programming?
3 variables ≡ 2 variables + book-keeping
n variables ≡ (n-1) variables + book-keeping
Start from left, go to right
Reparameterize current edge (a,b)
Mab;k =  mini { θa;i + θab;ik } 
θ’ab;ik = θab;ik
θ’b;k = θb;k
+ Mab;k- Mab;k
Repeat
Why Dynamic Programming?
Messages
Message Passing
Why stop at dynamic programming?
Start from left, go to right
Reparameterize current edge (a,b)
Mab;k =  mini { θa;i + θab;ik } 
θ’ab;ik = θab;ik
θ’b;k = θb;k
+ Mab;k- Mab;k
Repeat
Three Variables
l1
l0
2-2
6 12-6-2-1-4-3
5 5-3
Va
Vb-5
9
Vc
Reparameterize the edge (c,b) as before
Three Variables
l1
l0
2-2
11 12-11-2-1-9-7
5 9-3
Va
Vb-9
9
Vc
Reparameterize the edge (c,b) as before
θ’b;i = qb;i
Three Variables
l1
l0
2-2
11 12-11-2-1-9-7
5 9-3
Va
Vb-9
9
Vc
Reparameterize the edge (b,a) as before
Three Variables
l1
l0
9-9
11 12-11-9-7-9-7
11 9-9
Va
Vb-9
9
Vc
Reparameterize the edge (b,a) as before
θ’a;i = qa;i
Three Variables
l1
l0
9-9
11 12-11-9-7-9-7
11 9-9
Va
Vb-9
9
Vc
Forward Pass ➔       
Backward Pass
 
All min-marginals are computed
Image Denoising Example
4 neighbors (cross)
8 neighbors (star)
Chains
X1
X2
X3
……..
Reparameterize the edge (1,2)
Xn
Chains
X1
X2
X3
……..
Reparameterize the edge (1,2)
Xn
Chains
X1
X2
X3
……..
Reparameterize the edge (2,3)
Xn
Chains
X1
X2
X3
……..
Reparameterize the edge (3,4)
Xn
Chains
X1
X2
X3
……..
Xn
Reparameterize the edge (n-1,n)
Min-marginals en(i) for all labels
Belief Propagation on Chains
Start from left, go to right
Reparameterize current edge (a,b)
Mab;k =  mini { θa;i + θab;ik } 
θ’ab;ik = θab;ik
θ’b;k = θb;k
+ Mab;k
Repeat till the end of the chain
Start from right, go to left- Mab;k
Repeat till the end of the chain
Belief Propagation on Chains
• Generalizes to chains of any length
• A way of computing reparam constants
• Forward Pass - Start to End 
• MAP estimate 
• Min-marginals of final variable
• Backward Pass - End to start 
• All other min-marginals
Computational Complexity
Number of reparameterization constants = (n-1)h
Complexity for each constant = O(h)
Total complexity
Total complexity = O(nh2)
Better than brute-force O(hn)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (4,2)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (4,2)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (5,2)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (6,3)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (7,3)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (2,1)
Trees
X1
X2
X4
X5
X3
X6
X7
Reparameterize the edge (3,1)
Min-marginals e1(i) for all labels
Trees
X1
X2
X4
X5
X3
X6
X7
Start from leaves and move towards root
Pick the minimum of min-marginals
Backtrack to find the best labeling x
Extras
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Where do we start?
Vb
Vc
θc;1
θc;0
θb;1
θb;0
Arbitrarily
Reparameterize (a,b)
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Vb
Vc
θc;1
θc;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Vb
Vc
θ’c;1
θ’c;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
θa;1
θa;0
Va
θ’d;1
θ’d;0
Vd
Vb
Vc
θ’c;1
θ’c;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
θ’a;1
θ’a;0
Va
θ’d;1
θ’d;0
Vd
Vb
Vc
θ’c;1
θ’c;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’b;0
θ’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Potentials along the red path add up to 0- θa;0  - θa;1 
θ’a;0 - θa;0 = qa;0 θ’a;1 - θa;1 = qa;1
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’b;0
θ’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Pick minimum min-marginal. Follow red path.- θa;0  - θa;1 
θ’a;0 - θa;0 = qa;0 θ’a;1 - θa;1 = qa;1
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Vb
Vc
θc;1
θc;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Vb
Vc
θ’c;1
θ’c;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
θa;1
θa;0
Va
θ’d;1
θ’d;0
Vd
Vb
Vc
θ’c;1
θ’c;0
θ’b;1
θ’b;0
Potentials along the red path add up to 0
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’b;0
θ’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Potentials along the red path add up to 0- θa;0  - θa;1 
θ’a;1 - θa;1 = qa;1 θ’a;0 - θa;0 = qa;0
≤
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’b;0
θ’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Problem Solved- θa;0  - θa;1 
θ’a;1 - θa;1 = qa;1 θ’a;0 - θa;0 = qa;0
≤
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’b;0
θ’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Problem Not Solved- θa;0  - θa;1 
θ’a;1 - θa;1 = qa;1 θ’a;0 - θa;0 = qa;0
≥
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’b;0
θ’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1- θa;0  - θa;1 
Reparameterize (a,b) again
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’’b;0
θ’’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Reparameterize (a,b) again
But doesn’t this overcount some potentials?
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’’b;0
θ’’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Reparameterize (a,b) again
Yes. But we will do it anyway
Belief Propagation on Cycles
Va Vb
Vd Vc
θ’a;0
θ’a;1
θ’’b;0
θ’’b;1
θ’d;0
θ’d;1
θ’c;0
θ’c;1
Keep reparameterizing edges in some order
Hope for convergence and a good solution
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Vb
Vc
θc;1
θc;0
θb;1
θb;0
Any suggestions? Fix Va to label l0
Belief Propagation on Cycles
θb;1
θa;0
θb;0
Va
θd;1
θd;0
Vd
Vb
Vc
θc;1
θc;0
Any suggestions? Fix Va to label l0
Equivalent to a tree-structured problem
Belief Propagation on Cycles
θa;1
Va
θd;1
θd;0
Vd
Vb
Vc
θc;1
θc;0
θb;1
θb;0
Any suggestions? Fix Va to label l1
Equivalent to a tree-structured problem
Belief Propagation on Cycles
θa;1
θa;0
Va
θd;1
θd;0
Vd
Vb
Vc
θc;1
θc;0
θb;1
θb;0
This approach quickly becomes infeasible
Choose the minimum energy solution
Loopy Belief Propagation
V
1
V
4
V
7
V
2
V
5
V
8
V
3
V
6
V
9
Keep reparameterizing edges in some order
Hope for convergence and a good solution
Belief Propagation
• Generalizes to any arbitrary random field
• Complexity per iteration ?
O(|E||L|2)
• Memory required ?
O(|E||L|)
Computational Issues of BP
Complexity per iteration 
Special Pairwise Potentials 
d
d
i - k
Potts
O(|E||L|2)
θab;ik = wabd(|i-k|)
d
i - k
Truncated Linear
i - k
Truncated Quadratic
O(|E||L|) Felzenszwalb & Huttenlocher, 2004
Computational Issues of BP
Memory requirements 
Half of original BP 
Some approximations exist
Yu, Lin, Super and Tan, 2007
O(|E||L|)
Kolmogorov, 2006
Lasserre, Kannan and Winn, 2007
But memory still remains an issue
Computational Issues of BP
Order of reparameterization
Randomly
In some fixed order
The one that results in maximum change
Residual Belief Propagation
Elidan et al., 2006
Summary of BP
Exact for chains
Exact for trees
Approximate MAP for general cases
Not even convergence guaranteed
So can we do something better?
Other alternatives
• Integer linear programming and relaxation
• TRW, Dual decomposition methods
• Extensively studied 
Schlesinger, 1976 ----
Koster et al., 1998, Chekuri et al., ’01, Archer et al., ’04 
Wainwright et al., 2001, Kolmogorov, 2006 
Globerson and Jaakkola, 2007, Komodakis et al., 2007 
Kumar et al., 2007, Sontag et al., 2008, Werner, 2008 
Batra et al., 2011, Werner, 2011, Zivny et al., 2014
Where do we stand ?
Chain/Tree, 2-label:         
Use BP
Chain/Tree, multi-label:    Use BP
Grid graph:   Use TRW, 
dual decomposition, 
relaxation
Recap
MAP Estimation
f* = arg min Q(f; θ)
Q(f; θ) = ∑a θa;f(a) + ∑(a,b) θab;f(a)f(b)
Min-marginals
qa;i =  min Q(f; θ) s.t. f(a) = i
Reparameterization
θ’  ≡  θ
Q(f; θ’)  = Q(f; θ), for all f
The Problem
E(x) =  ∑ fi (xi) + ∑ gij (xi,xj) + ∑ hc(xc) 
i
Unary
ij
Pairwise
c
Higher Order
Problems worthy of attack 
Prove their worth by fighting back
Minimize E(x) ….. Done !!!
Energy Minimization Problems
NP-Hard
CSP
MAXCUT
NP-hard
Space of Problems
The Issues
• Which functions are exactly solvable? 
Boros Hammer [1965], Kolmogorov Zabih [ECCV 2002, PAMI 2004] , Ishikawa [PAMI 
2003], Schlesinger [EMMCVPR 2007], Kohli Kumar Torr  [CVPR2007, PAMI 2008] , 
Ramalingam Kohli Alahari  Torr [CVPR 2008] , Kohli Ladicky Torr [CVPR 2008, IJCV 
2009] , Zivny Jeavons [CP 2008] 
• Approximate solutions of NP-hard problems 
Schlesinger [76 ], Kleinberg and Tardos [FOCS 99], Chekuri et al. [01], Boykov et al. 
[PAMI 01], Wainwright et al. [NIPS01], Werner [PAMI 2007], Komodakis et al. [PAMI, 05 
07], Lempitsky et al. [ICCV 2007], Kumar et al. [NIPS 2007], Kumar et al. [ICML 2008], 
Sontag and Jakkola [NIPS 2007],  Kohli et al. [ICML 2008], Kohli et al. [CVPR 2008, 
IJCV 2009], Rother et al. [2009] 
• Scalability and Efficiency  
Kohli Torr [ICCV 2005, PAMI 2007],  Juan and Boykov [CVPR 2006], Alahari Kohli Torr 
[CVPR 2008] , Delong and Boykov  [CVPR 2008]
The Issues
• Which functions are exactly solvable? 
Boros Hammer [1965], Kolmogorov Zabih [ECCV 2002, PAMI 2004] , Ishikawa [PAMI 
2003], Schlesinger [EMMCVPR 2007], Kohli Kumar Torr  [CVPR2007, PAMI 2008] , 
Ramalingam Kohli Alahari  Torr [CVPR 2008] , Kohli Ladicky Torr [CVPR 2008, IJCV 
2009] , Zivny Jeavons [CP 2008] 
• Approximate solutions of NP-hard problems 
Schlesinger [76 ], Kleinberg and Tardos [FOCS 99], Chekuri et al. [01], Boykov et al. 
[PAMI 01], Wainwright et al. [NIPS01], Werner [PAMI 2007], Komodakis et al. [PAMI, 05 
07], Lempitsky et al. [ICCV 2007], Kumar et al. [NIPS 2007], Kumar et al. [ICML 2008], 
Sontag and Jakkola [NIPS 2007],  Kohli et al. [ICML 2008], Kohli et al. [CVPR 2008, 
IJCV 2009], Rother et al. [2009] 
• Scalability and Efficiency  
Kohli Torr [ICCV 2005, PAMI 2007],  Juan and Boykov [CVPR 2006], Alahari Kohli Torr 
[CVPR 2008] , Delong and Boykov  [CVPR 2008]
