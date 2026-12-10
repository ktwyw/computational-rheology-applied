"""Captions of the figures drawn in the lectures and in the solutions, and extra figure cells.

``CAPTIONS[num][key]`` is the caption of the figure drawn by the cell ``key``: ``demo1`` to ``demo4`` and
``inside`` in a lecture (captioned **Figure N.k.**), ``ex1`` to ``ex3`` in its solutions (**Figure SN.k.**).
"""

CAPTIONS = {
    "00": {
        "demo1": '(a) Frobenius norm of the difference between a rate operator evaluated in a spinning frame and the rotated operator of the fixed frame. The four convected derivatives agree to rounding error; the partial time derivative does not. (b) Norm of the Gordon–Schowalter derivative of one test tensor as $\\xi$ goes from 0 (upper convected) through 1 (corotational) to 2 (lower convected).',
        "demo2": 'Steady shear of the Johnson–Segalman model. (a) The ratio $N_2/N_1$ computed with the convected-derivative operator at two Weissenberg numbers, against $-\\xi/2$. (b) Dimensionless polymer shear stress against $\\mathrm{Wi}$: for $\\xi > 0$ it passes through a maximum.',
        "demo3": '(a) First and second invariants of the Finger tensor in simple shear, where $I_1 = I_2 = 3 + \\gamma^2$, and in uniaxial elongation, where $I_1$ grows as $e^{2\\varepsilon}$. (b) Angle between the principal stretch direction and the flow direction in simple shear, from the eigenvectors of $\\mathbf{B}$ and from $\\tfrac{1}{2}\\arctan(2/\\gamma)$.',
        "demo4": "Start-up of shear for the polymer contribution of the fluid `BOGER_PIB` (assumed parameters). (a) Shear stress from the upper-convected Maxwell equation and from the Lodge integral. (b) First normal stress difference; the integral restricted to $t' \\in [0, t]$ (dashed) omits the fluid elements that were at rest before the flow started and is too low.",
    },
    "01": {
        "demo1": '(a) Free energy $\\psi/G_0$ on the plane $(C _ {12}, C _ {22})$ at $C _ {11} = 2$. The shaded region below the curve $\\det\\mathbf{C} = 0$ contains no positive-definite tensor. (b) Contribution $\\tfrac{1}{2}(\\lambda_i - \\ln\\lambda_i - 1)$ of one eigenvalue: zero at equilibrium and unbounded as $\\lambda_i \\to 0^+$.',
        "demo2": 'Start-up of shear until $t = 1.6$ s, then cessation. (a) Stress power, rate of change of the free energy and dissipation; the dissipation is never negative. (b) Free energy density, which rises during the flow and decays after it stops.',
        "demo3": 'Polymer Trouton ratio against the extensional Weissenberg number. The Oldroyd-B value diverges at $\\mathrm{Wi} = 1/2$; the FENE-P model ($b = 50$ and 120) and the Giesekus model ($\\alpha = 0.2$) stay finite beyond it.',
        "demo4": 'Steady shear of the FENE-P model ($b = 40$) and the Giesekus model ($\\alpha = 0.25$). (a) Polymer viscosity divided by its zero-shear value. (b) The ratio $N_2/N_1$: zero for FENE-P, negative for Giesekus with the low-rate limit $-\\alpha/2$ (dashed).',
    },
    "02": {
        "demo1": '(a) In a stretching flow $C _ {xx}$ grows exponentially while $\\Psi _ {xx} = \\ln C _ {xx}$ grows linearly. (b) A flow that reverses at $t = 1$ s, integrated with the step $\\Delta t = 0.5$ s for $\\lambda = 0.22$ s: the smallest eigenvalue of $\\mathbf{C}$ from the direct Euler update becomes negative, that of the log-conformation update stays positive (symmetric logarithmic axis).',
        "demo2": 'The decomposition as the two eigenvalues of $\\mathbf{C}$ approach each other. (a) The formula for $\\tilde\\Omega _ {12}$ diverges as $1/(\\lambda_1 - \\lambda_2)$; the package switches to the limiting form below a gap of about $10^{-7}$. (b) The kinematic part of $\\dot{\\boldsymbol{\\Psi}}$ tends to $2\\mathbf{D}$ in proportion to the gap.',
        "demo3": '(a) Map over the Weissenberg number and the time step: the direct Euler update keeps $\\mathbf{C}$ positive definite in the blue cells only (10 of 100); the log-conformation update does so in all 100. (b) Error of $N_1$ for the second-order log-conformation scheme against the time step; the fitted order is 1.94.',
        "demo4": 'FENE-P model ($b = 60$) in a pulse of mixed shear and planar extension with a peak rate of $24/\\lambda$. (a) The trace of $\\mathbf{C}$ stays below $b = 60$. (b) Principal stress difference (left axis) and extinction angle (right axis).',
    },
    "03": {
        "demo1": '(a) Magnitude of the Hookean, FENE and wormlike-chain spring forces against the fractional extension. (b) The root $R$ of the cubic equation of the semi-implicit step against the norm of its right-hand side: it stays below $\\sqrt{b} = 7$ for every input.',
        "demo2": 'FENE dumbbells ($b = 25$) in start-up of shear. (a) Mean-square extension with the explicit Euler step, which exceeds $b$, with the semi-implicit step at the same $\\Delta t$, and with a fine reference step. (b) Shear stress of the semi-implicit run against the fine reference.',
        "demo3": 'Steady shear of FENE dumbbells from Brownian dynamics. (a) Polymer viscosity for $b = 20$ and 60. (b) First normal stress coefficient for $b = 20$. The dotted lines are the Hookean values.',
        "demo4": '(a) Uniaxial extension above the coil–stretch transition: the Hookean dumbbells extend without bound, the FENE and wormlike-chain dumbbells ($b = 30$) reach a plateau below $b$. (b) Error of $\\langle Q^2\\rangle$ at $t = 1.2$ against the time step; with this ensemble the statistical error hides the first-order trend (dashed).',
    },
    "04": {
        "demo1": 'FENE dumbbells ($b = 40$, 1500 trajectories) at a low shear rate. (a) The raw estimate of the shear stress with its 95 % interval, and the estimate with the Hookean control variate. (b) Standard error of the two estimates.',
        "demo2": '(a) For Hookean dumbbells the control variate removes the noise and the estimate follows the exact start-up curve. (b) Standard error of the raw and control-variate estimates for FENE dumbbells against the number of trajectories; both fall as $N _ {\\mathrm{tr}}^{-1/2}$.',
        "demo3": 'Variance reduction factor of the Hookean control variate against the Weissenberg number for two FENE models and one wormlike-chain model. It is largest at low rates and stays above 1 (dotted).',
        "demo4": '(a) Polymer viscosity from 650 dumbbells with the control variate, for FENE and wormlike-chain springs ($b = 30$), with 95 % intervals for FENE. (b) Standard error of the viscosity with and without the control variate.',
    },
    "05": {
        "demo1": '(a) Relaxation times of the modes of an 8-bead chain: Rouse, and Zimm with pre-averaged hydrodynamic interaction ($h^{\\ast} = 0.25$). (b) Longest relaxation time against the number of beads; the exponents fitted over $N = 16$ to 36 are 2.00 and 1.50.',
        "demo2": 'Two beads at separation $r$. (a) Longitudinal pair mobility: the Oseen form exceeds the self-mobility for $r < 1.5a$ (clipped at 3 in the plot), the Rotne–Prager–Yamakawa form is continuous at $r = 2a$ and bounded. (b) Smallest eigenvalue of the mobility matrix: negative for the Oseen form below $r = 1.5a$, positive for Rotne–Prager–Yamakawa.',
        "demo3": 'Brownian dynamics of 60 six-bead chains, averaged over the second half of runs of 8 time units. (a) Shear stress without and with hydrodynamic interaction; the dotted line is the exact steady value for the Rouse chain. (b) Mean-square radius of gyration; the dotted line is the equilibrium value 2.92.',
        "demo4": 'Storage and loss moduli from the relaxation times of 100-bead chains. (a) Rouse. (b) Zimm with $h^{\\ast} = 0.25$. The dotted segments have the limiting slopes 1/2 and 2/3; the fitted slopes of $|G^{\\ast}|$ are 0.52 and 0.63.',
    },
    "06": {
        "demo1": 'Steady shear. (a) Polymer viscosity: constant for FENE-CR, shear thinning for FENE-P, where the integration agrees with the root of the cubic $f^3 - f^2 = 2\\mathrm{Wi}^2/b$. (b) First normal stress difference of the two models.',
        "demo2": 'Start-up of shear: the FENE-P closure against Brownian dynamics of FENE dumbbells (1800 trajectories, with control variate and 95 % interval). (a) The closure overshoots the peak stress by 9.1 % and agrees at steady state. (b) Mean-square extension.',
        "demo3": 'Steady planar extension of the FENE-P model ($b = 120$) swept up and down in rate. (a) With the drag $\\zeta/\\zeta_0 = 1 + \\kappa x^2$ the two sweeps differ over a range of rates (shaded). (b) With constant drag the two sweeps coincide.',
        "demo4": 'Start-up of uniaxial extension of the FENE-P model for three values of $b$. (a) Transient extensional viscosity divided by $\\eta _ {p,0}$; the dotted line is the Newtonian value 3. (b) $\\mathrm{tr}\\,\\mathbf{C}/b$, which stays below 1.',
    },
    "07": {
        "demo1": 'Rolie-Poly model with the parameters of `PS_MELT_RP` (assumed) in start-up of shear at three rates. (a) Transient viscosity with the linear viscoelastic envelope (dashed). (b) Stretch ratio against strain: it exceeds 1.1 only when $\\dot\\gamma\\tau_R > 1$.',
        "demo2": 'Steady shear stress of the Rolie-Poly model against $\\dot\\gamma\\tau_d$ for three values of the constraint-release parameter. With $\\beta _ {\\mathrm{CCR}} = 0$ the stress decreases over part of the range (shaded window $1 < \\mathrm{Wi} _ d < \\tau_d/\\tau_R$); with 0.5 and 1 it increases throughout.',
        "demo3": 'Pom-Pom model with the parameters of `LDPE_IUPAC_A` (assumed) at a rate of $2\\,\\mathrm{s^{-1}}$. (a) Uniaxial extensional viscosity, which rises above the linear extensional envelope $3\\eta_0(1 - e^{-t/\\tau_b})$, and shear viscosity, which thins below its linear shear envelope $\\eta_0(1 - e^{-t/\\tau_b})$. (b) Backbone stretch: it reaches the limit $q = 5$ in extension and stays near 1 in shear.',
        "demo4": 'Pom-Pom model for $q = 1, 3, 5, 8$ arms. (a) Peak extensional viscosity divided by $3\\eta_0$ against $\\dot\\varepsilon\\tau_s$. (b) Steady shear viscosity divided by $\\eta_0$, which hardly depends on $q$.',
    },
    "08": {
        "demo1": 'Total shear stress against shear rate for four solvent viscosity ratios. For $\\beta_s < 1/8$ the curve has a maximum and a minimum (circles); for $\\beta_s \\ge 1/8$ it is monotonic.',
        "demo2": 'Diffusive Johnson–Segalman model in plane Couette flow at an average rate $\\mathrm{Wi} = 3$ ($\\beta_s = 0.05$, $\\ell_d = 0.025$, 36 cells). (a) Velocity, with the linear profile. (b) Shear rate: about 1.0 in one band and 11.2 in the other. (c) Polymer, solvent and total shear stress; the total is uniform. (d) The two bands on the flow curve of homogeneous flow, at the selected stress.',
        "demo3": '(a) The total stress selected at four applied rates lies on a plateau across the non-monotonic part of the flow curve of homogeneous flow (dashed). (b) Fraction of the gap occupied by the high-rate band, with a linear fit.',
        "demo4": 'Two-species model of wormlike micelles in plane Couette flow. (a) Number densities of long chains $n_A$ and short chains $n_B$, and $n_A + n_B/2$, which is conserved. (b) Shear rate (lower axis) and velocity (upper axis).',
    },
    "09": {
        "demo1": 'Exact Bingham solutions. (a) Velocity profile for a wall stress above the yield stress, with its plug (shaded), and zero velocity for a wall stress below it. (b) Flow rate divided by the Newtonian value against the ratio of yield stress to wall stress, for a plane channel and a pipe; both are zero for a ratio of 1 or more.',
        "demo2": 'Papanastasiou regularization in a plane channel for four values of $m$, against the exact Bingham solution. (a) Velocity. (b) Shear rate: the regularized model shears inside the plug (shaded).',
        "demo3": 'Wall shear rate and centreline velocity of the Papanastasiou model at a wall stress below the yield stress, against $m$. Both decrease as $1/m$; the exact Bingham values are zero.',
        "demo4": 'Relative error of the flow rate of the Papanastasiou model against the ratio of its largest to its smallest viscosity, $1 + m\\tau_y/\\eta_p$; the colour is $\\log _ {10} m$. The error falls only as fast as the ratio grows.',
    },
    "10": {
        "demo1": '(a) Newtonian velocity from the discrete sine transform solver. (b) Relative error of the flow rate against the series solution for a square duct; the fitted order is 2.00.',
        "demo2": 'Bingham flow in a square duct from the augmented Lagrangian method. (a) Axial velocity. (b) Magnitude of the rate of strain $\\mathbf{d}$; the white contour bounds the central plug, and the corners are also unyielded.',
        "demo3": '(a) Flow rate against the Bingham number; it vanishes near the limit $2/(2+\\sqrt{\\pi}) \\approx 0.530$ (dashed). (b) Fraction of the cross-section that is unyielded.',
        "demo4": '(a) Larger of the primal and dual residuals against the iteration number for four values of the penalty $r$. The flow rate is the same for all four to within $10^{-5}$. (b) Number of iterations needed to bring the residual below $10^{-5}$: about twenty-five times fewer for the largest penalty than for the smallest.',
    },
    "11": {
        "demo1": 'Saramito model with the parameters of `CARBOPOL_EVP` (assumed) under a constant stress. (a) At 30 Pa, below the yield stress, the strain stops at $\\sigma_0/G_0$; at 75 Pa it grows steadily. (b) Shear rate in the two cases.',
        "demo2": 'Start-up at three shear rates. (a) Total shear stress against strain, with the elastic line $G_0\\gamma$. (b) Polymer shear stress; the peak exceeds the steady value by 7.7 to 10.1 %.',
        "demo3": 'Oscillatory shear at three strain amplitudes. (a) Stress against strain divided by its amplitude; the dotted lines are $\\pm\\tau_y$. (b) Energy dissipated per cycle divided by that of the solvent alone; the dashed line is 1.',
        "demo4": 'A stress of 80 Pa removed at $t = 0.35$ s, for three elastic moduli. (a) Strain: part of it is recovered, more for a lower modulus. (b) Shear rate, which is negative just after the stress is removed.',
    },
    "12": {
        "demo1": 'Exact start-up of plane Poiseuille flow of an Oldroyd-B fluid. (a) Centreline velocity divided by its steady value for four elasticity numbers. (b) Velocity profiles at five times for $\\mathrm{El} = 1.2$, with the steady parabola.',
        "demo2": 'The finite-volume solver against the exact solution. (a) Centreline velocity; the relative error is 0.08 %. (b) Polymer shear stress and first normal stress difference across the channel against the steady values.',
        "demo3": 'Micro–macro start-up with 450 Hookean dumbbells per cell. (a) Centreline velocity with configuration fields and with independent ensembles, against the Oldroyd-B solver. (b) Polymer shear stress at the end: smooth with configuration fields, noisy with independent ensembles.',
        "demo4": 'Configuration fields with FENE dumbbells for three values of $b$, and with Hookean dumbbells. (a) Centreline velocity. (b) Velocity profiles at the end of the run.',
    },
    "13": {
        "demo1": '(a) Pressure from the cosine-transform solver for a manufactured right-hand side. (b) Maximum error against the number of cells per side; the fitted order is 2.00.',
        "demo2": 'The two-dimensional log-conformation step in plane Poiseuille flow. (a) Shear stress and first normal stress difference across the channel against the Oldroyd-B values. (b) Determinant of $\\mathbf{C}$ against $1 + (\\mathrm{Wi}\\,\\dot\\gamma)^2$.',
        "demo3": 'Cavity flow at a low solvent viscosity ratio for three values of the DEVSS-G parameter $\\alpha$. (a) Change of the velocity per step: it grows for $\\alpha = 0$ and decays for $\\alpha = 0.35$ and 0.8. (b) Horizontal velocity on the vertical midline at the end of the runs.',
        "demo4": 'Cavity flow at $\\mathrm{Wi} = 0.9$ on a $25 \\times 25$ grid with a regularized lid. (a) Stream function, with the vortex centre at (0.46, 0.80). (b) Trace of $\\mathbf{C}$, largest under the lid near the downstream corner. (c) Pressure. (d) Change of the velocity per coupled step.',
    },
    "14": {
        "demo1": 'Cavity flow at $\\mathrm{Re} = 0.01$. (a) Horizontal position of the vortex centre (left axis) and the largest trace of $\\mathbf{C}$ (right axis) against $\\mathrm{Wi}$. (b) Streamlines of the Newtonian flow (grey) and at $\\mathrm{Wi} = 1.2$ (blue), with the two vortex centres.',
        "demo2": '(a) The regularized lid velocity $16x^2(1-x)^2$ and the uniform one. (b) Trace of $\\mathbf{C}$ in the row of cells under the lid: the uniform lid gives a spike at the downstream corner.',
        "demo3": 'Oldroyd-B fluid in a periodic channel with wavy walls. (a) First normal stress difference, largest near the walls at the throats. (b) Local Pakdel–McKinley number $\\mathcal{M}$, largest (0.53) where curved streamlines carry a high tensile stress.',
        "demo4": '(a) Largest Pakdel–McKinley number in the channel against $\\mathrm{Wi}$ for four wall amplitudes $\\varepsilon$; the dashed line is the limit 0.38 used here for illustration. (b) The same values as a table.',
    },
    "15": {
        "demo1": '(a) Mean velocity of the particles against height in a sheared box with Lees–Edwards boundaries, with the imposed linear profile. (b) Horizontal component of the minimum-image separation of a pair across the moving boundary against strain.',
        "demo2": 'Dissipative particle dynamics at three friction coefficients, with $\\sigma^2 = 2\\gamma k_BT$. (a) Kinetic temperature against the target 1.2. (b) Shear viscosity from the stress.',
        "demo3": 'Wyart–Cates model with the parameters of `SILICA_DST` (assumed) at four volume fractions. (a) Shear stress against shear rate; the curve bends back for $\\phi = 0.54$, and for $\\phi = 0.565 > \\phi_m$ the rate returns to zero at high stress. (b) Viscosity against shear rate.',
        "demo4": 'Two-dimensional dense particle simulation ($\\phi = 0.80$) at four shear rates. (a) Relative viscosity with friction ($\\mu = 1$), which rises by a factor 1.45, and without ($\\mu = 0$, constant at 25.34). (b) Fraction of contacts that carry friction.',
    },
    "16": {
        "demo1": 'A probe in a viscoelastic medium. (a) Mean-square displacement of 1200 simulated probes against the exact result. (b) Logarithmic slope of the exact result: near 1 at short times, 0.03 at its minimum, rising again at long times.',
        "demo2": "Moduli from the generalized Stokes–Einstein relation in Mason's form. (a) From the exact mean-square displacement, against the moduli of the medium; the method is approximate where the slope changes quickly. (b) From the simulated probes, where the noise is amplified.",
        "demo3": 'Fit of four non-negative weights of a tensor basis to synthetic stress data with noise. (a) Fitted against given stress components. (b) Recovered weights against the weights used to make the data.',
        "demo4": '(a) Norm of $\\boldsymbol\\tau(\\mathbf{Q}\\mathbf{C}\\mathbf{Q}^\\top) - \\mathbf{Q}\\boldsymbol\\tau(\\mathbf{C})\\mathbf{Q}^\\top$ against the rotation angle for the component-wise network and for the tensor-basis model. (b) Principal stress difference in uniaxial extension rotated by 42°: the tensor-basis model follows the exact curve, the network does not.',
    },
    "17": {
        "demo1": 'Stage 1. (a) Storage and loss moduli from a simulated probe; the dotted line is $1/\\lambda$. (b) Start-up shear stress from FENE Brownian dynamics, the FENE-P closure, the fitted tensor-basis model and a Rolie-Poly curve for comparison.',
        "demo2": 'Stage 2. (a) Flow rate (left axis) and unyielded fraction (right axis) of Bingham flow in a square duct against the Bingham number, with the limit 0.530. (b) Johnson–Segalman flow curves: monotonic for $\\beta_s = 0.30$, non-monotonic for $\\beta_s = 0.05$.',
        "demo3": 'Stage 3. (a) Start-up of the slit flow: the exact solution overshoots the steady velocity by 41 %; symbols are configuration fields. (b) Largest Pakdel–McKinley number across the channel against axial position for two wall amplitudes.',
        "demo4": 'Stage 4. (a) Largest Pakdel–McKinley number against dimensionless pressure drop for three wall amplitudes; the dashed line is the limit 0.42 assumed here. (b) The candidates that pass and fail the limit; the star is the passing candidate with the highest rate.',
    },
}

SOLUTION_CAPTIONS = {
    "00": {
        "ex1": 'Steady shear of the Johnson–Segalman model for four values of $\\xi$. (a) Polymer viscosity divided by $\\eta_p$. (b) The ratio $N_2/N_1$, which does not depend on the shear rate.',
        "ex2": 'A pre-stressed sample at rest on a turntable. (a) Shear stress in the frame of the sample: zero for the upper-convected Maxwell equation, oscillating with an amplitude above 12 Pa for the equation written with the partial time derivative. (b) Normal stress $\\tau _ {xx}$ in the same frame, against the exact relaxation $20\\,e^{-t/\\lambda}$ Pa.',
        "ex3": 'Shear at $+3\\,\\mathrm{s^{-1}}$ for 1 s followed by $-2\\,\\mathrm{s^{-1}}$: the Lodge integral with the accumulated strain (symbols) against the differential equation (lines). (a) Shear stress. (b) First normal stress difference, which passes through a minimum after the reversal.',
    },
    "01": {
        "ex1": 'Oldroyd-B Trouton ratios in uniaxial and planar extension, computed (symbols) and exact (lines). Both diverge at $\\mathrm{Wi} = 1/2$.',
        "ex2": 'The tensor $\\mathbf{C}(s)$ of the exercise as its shear component $s$ increases. (a) The second leading minor and the smallest eigenvalue change sign together at $s _ {\\mathrm{crit}} = 0.812$. (b) The dissipation formula diverges at $s _ {\\mathrm{crit}}$ and is negative beyond it.',
        "ex3": 'Giesekus model in start-up of shear and after cessation at 1.2 s, integrated with a separate fourth-order Runge–Kutta code. (a) Shear stress against the package, and the second normal stress difference, which is negative. (b) Total dissipation and the part that the Oldroyd-B model would give.',
    },
    "02": {
        "ex1": 'Frobenius norm of the difference between the time derivative of $\\exp\\boldsymbol{\\Psi}$, by finite differences, and $\\dot{\\mathbf{C}}$ from the conformation equation, for three models. The values are of the size of the finite-difference error.',
        "ex2": '(a) Smallest eigenvalue of $\\mathbf{C}$ for the fine reference, the coarse log-conformation run and the coarse direct Euler run (values below $-35$ are clipped in the plot). (b) Smallest determinant over the run against $\\Delta t/\\lambda$, clipped at $-2$: the direct Euler update stays positive definite up to $\\Delta t/\\lambda = 0.27$ and fails from 0.36 on.',
        "ex3": 'Three-dimensional FENE-P model in a mixed flow, integrated with a separate log-conformation code. (a) Two components against the package. (b) The three eigenvalues, all positive.',
    },
    "03": {
        "ex1": '(a) Radial probability density of the FENE connector at equilibrium for three values of $b$, with the Hookean limit. (b) $\\langle Q^2\\rangle _ {\\mathrm{eq}}$ by quadrature against $3b/(b+5)$.',
        "ex2": '(a) Number of steps with $Q \\ge \\sqrt{b}$ for the explicit Euler scheme, as $\\log _ {10}(\\text{count} + 1)$, over the Weissenberg number and the time step; the semi-implicit scheme has none. (b) The factor $Q/(1 - Q^2/b)$ for $b = 25$ changes sign at $Q = \\sqrt{b}$.',
        "ex3": 'A separate vectorized semi-implicit FENE code against the package, with different random numbers. (a) Shear stress. (b) First normal stress difference.',
    },
    "04": {
        "ex1": 'Equilibrium averages of the FENE dumbbell against $b$, by quadrature: $\\langle\\mathbf{Q}\\cdot\\mathbf{F}\\rangle _ {\\mathrm{eq}} = 3$ for every $b$, while $\\langle Q^2\\rangle _ {\\mathrm{eq}} = 3b/(b+5)$ is below 3.',
        "ex2": '(a) Shear stress from the raw estimate, from a control variate driven by the same random numbers, and from one driven by independent random numbers. (b) Variance reduction factor: 96 with the same random numbers, 0.53 with independent ones.',
        "ex3": "Storage and loss moduli of FENE dumbbells ($b = 80$) from oscillatory shear of amplitude 0.08 with the control variate (filled symbols), against the single-mode Maxwell curves; crosses are the raw estimate of $G'$.",
    },
    "05": {
        "ex1": 'Gaussian chains of $N$ beads sampled directly. (a) $\\langle R _ {ee}^2\\rangle = 3(N-1)$ and $\\langle R_g^2\\rangle = (N^2-1)/(2N)$. (b) Their ratio $6N/(N+1)$, which tends to 6.',
        "ex2": 'Three beads on an equilateral triangle of side $s$. (a) Smallest eigenvalue of the mobility matrix (Oseen values clipped at $-0.15$). (b) Whether the Cholesky factorization succeeds: the Oseen matrix fails below $s = 1.9a$, the Rotne–Prager–Yamakawa matrix never.',
        "ex3": '(a) The $18 \\times 18$ Rotne–Prager–Yamakawa mobility matrix of the last configuration. (b) Shear stress from runs that take the Cholesky factor and the symmetric square root of the mobility; the 5 % difference is statistical.',
    },
    "06": {
        "ex1": 'FENE-P in steady shear up to very high $\\mathrm{Wi}$: the root of the cubic (line), steady states of the integration (symbols) and the power laws $\\mathrm{Wi}^{-2/3}$ and $\\mathrm{Wi}^{2/3}$ (dashed). (a) Viscosity. (b) First normal stress difference.',
        "ex2": '(a) With a spring factor that is not 1 at $\\mathbf{C} = \\mathbf{I}$ the trace drifts from 3 to 2.73 with no flow; with the normalized factor it stays at 3. (b) Area between the up and down sweeps of planar extension with constant drag and with drag that grows with extension.',
        "ex3": 'The three branches of steady states with drag that grows with extension, from the closed form, with the turning point at $\\mathrm{Wi} _ {\\min} = 0.298$ and the states reached by sweeping the rate up and down.',
    },
    "07": {
        "ex1": '(a) At $\\dot\\gamma\\tau_b = 0.01$ the Pom-Pom shear viscosity follows the single-mode Maxwell curve. (b) Steady backbone stretch in uniaxial extension against $\\dot\\varepsilon\\tau_s$, with $\\min(q, (1 - \\mathrm{Wi} _ s)^{-1})$.',
        "ex2": '(a) Without the limit $\\bar\\lambda \\le q$ the backbone stretch grows exponentially in extension. (b) Rolie-Poly steady shear stress with $\\beta _ {\\mathrm{CCR}} = 0$, which decreases at high rates, and with 0.5.',
        "ex3": 'Three Pom-Pom modes (assumed parameters). (a) Transient extensional viscosity at two rates, with the linear envelope. (b) Stretch of each mode at $\\dot\\varepsilon = 3\\,\\mathrm{s^{-1}}$: each stops at its own limit $q$.',
    },
    "08": {
        "ex1": '(a) At $\\beta_s = 1/8$ the flow curve has a horizontal inflection point for every $\\xi$ (circles). (b) The rate at that point against $\\xi$, with $\\sqrt{3/[\\xi(2-\\xi)]}$.',
        "ex2": 'Shear-rate profiles from two initial perturbations. (a) Without stress diffusion the position of the interface and the stress depend on the perturbation. (b) With stress diffusion the two runs coincide.',
        "ex3": '(a) Shear-rate profiles for three diffusion lengths. (b) Interface width against $\\ell_d$, with a proportional fit of slope 2.13.',
    },
    "09": {
        "ex1": '(a) Bingham velocity profiles in a pipe for three values of $\\xi = \\tau_y/\\tau_w$. (b) Fraction of the cross-section occupied by the plug: $\\xi$ in a plane channel, $\\xi^2$ in a pipe.',
        "ex2": 'A gel layer held for 2 h at a wall stress of $0.8\\,\\tau_y$. (a) Displacement profiles of the Papanastasiou model for three values of $m$; the Bingham material does not move. (b) Centreline displacement: 4.0 m, 0.85 m and 0.17 m.',
        "ex3": 'Exact velocity profiles of the Herschel–Bulkley model in a plane channel, divided by their maxima, for four power-law indices; $n = 0.42$ is the assumed value of `CARBOPOL_EVP`. The plug (shaded) has the same width for all.',
    },
    "10": {
        "ex1": '(a) Area of a square with rounded corners divided by $H$ times its perimeter, against the corner radius; the maximum 0.5302 is at $R = 0.530H$. (b) The corresponding plug boundary inside the duct.',
        "ex2": '(a) Flow rate from the plane-channel formula, from the square-duct solver at the same pressure gradient (zero), and from the solver at $G = 1.35$. (b) Velocity in the duct at $G = 1.35$.',
        "ex3": 'One-dimensional augmented Lagrangian solver. (a) Velocity against the exact Bingham solution, and zero velocity at $\\tau_w = 0.8\\tau_y$. (b) The variable $d$ is zero across the plug (shaded).',
    },
    "11": {
        "ex1": 'Strain under 32 Pa until 0.25 s and no stress afterwards: the Saramito model (symbols) follows the Kelvin–Voigt solution (line) and the strain is fully recovered.',
        "ex2": 'Removal of the stress at 0.35 s. (a) Strain of the Saramito model, which recoils, and of a viscous Bingham model, which does not. (b) Shear rate.',
        "ex3": 'Saramito model in a plane channel. (a) Velocity while the pressure gradient is applied, with the unyielded core (shaded), and just after it is removed. (b) Centreline velocity, negative after the removal (the axis is cut at $-500$ mm/s).',
    },
    "12": {
        "ex1": '(a) Elasticity numbers between which the first mode of the start-up is underdamped (shaded), against $\\beta_s$; the two symbols are the cases of panel (b). (b) Centreline velocity below and inside the range.',
        "ex2": 'Refinement of the grid at 180 dumbbells per cell. (a) Norm of the second difference of the polymer shear stress. (b) Root-mean-square error of $\\partial_y\\tau _ {xy}$ against the Oldroyd-B solver. Both grow with the number of cells for independent ensembles and not for configuration fields.',
        "ex3": 'A separate implementation of configuration fields (circles) coincides with the package (squares) and follows the exact solution to within the statistical error.',
    },
    "13": {
        "ex1": 'Steady cavity flow for three values of $\\alpha$. (a) Horizontal velocity on the vertical midline. (b) Trace of $\\mathbf{C}$ in the row of cells under the lid. The results coincide because the discrete DEVSS-G terms cancel identically at convergence.',
        "ex2": 'Change of the velocity in the last step, without stabilization and with $\\alpha = 0.8$, for three solvent viscosity ratios. Without stabilization the run at $\\beta_s = 0.01$ does not converge.',
        "ex3": '(a) Divergence of a test velocity field on the staggered grid. (b) Streamlines of the projected field, whose discrete divergence is $1.5 \\times 10^{-13}$ at most.',
    },
    "14": {
        "ex1": 'Critical Weissenberg number of the Pakdel–McKinley criterion with $\\mathcal{M} _ {\\mathrm{crit}} = 5.92$ against the ratio of gap to radius of curvature, for two solvent viscosity ratios. The shaded region is above the criterion for $\\beta_s = 0.40$.',
        "ex2": '(a) Trace of $\\mathbf{C}$ at the downstream top corner against the grid size: it grows without limit for the uniform lid and stays bounded for the regularized lid. (b) Largest $\\mathcal{M}$ in a straight channel and in a wavy one ($\\varepsilon = 0.38$).',
        "ex3": '(a) Position of the vortex centre from a parabolic fit around the minimum of the stream function. (b) Vorticity from the discrete Laplacian of the stream function, with the vortex centre.',
    },
    "15": {
        "ex1": 'Smallest logarithmic slope of the rate against the stress in the Wyart–Cates model. It reaches zero at $\\phi _ {\\mathrm{DST}} = 0.5351$ (dotted).',
        "ex2": "(a) Mean velocity profile with pairwise friction and with friction on each particle's laboratory velocity, which removes the shear profile. (b) Norm of the total peculiar momentum at the end: $10^{-14}$ against 9.3.",
        "ex3": 'Wyart–Cates model under controlled rate. (a) The curve of controlled stress (dotted) and the stress followed when the rate is raised and lowered. (b) The corresponding viscosity, which jumps by a factor of about 35 on the way up.',
    },
    "16": {
        "ex1": 'Mean-square displacement of a probe in a Jeffreys medium: simulation and exact result, with the plateau $k_BT/(3\\pi a G_0)$ and the long-time diffusion line.',
        "ex2": '(a) Root-mean-square error of the component-wise network in the training frame and after a rotation by 42°, and of the tensor-basis model after the rotation. (b) Dissipation rate against stretch beyond the training range: negative for unconstrained least squares, positive for non-negative weights.',
        "ex3": 'Log-conformation integration with the fitted stress model at $\\mathrm{Wi} = 3.4$, which was not in the training data, against the FENE-P model. (a) Shear stress. (b) First normal stress difference.',
    },
    "17": {
        "ex1": '(a) Lubrication pressure drop of a channel with wall amplitude $\\varepsilon$ divided by that of a straight channel: quadrature against $(2+\\varepsilon^2)/[2(1-\\varepsilon^2)^{5/2}]$. (b) Smallest pressure gradient that moves `CARBOPOL_EVP` (assumed parameters): 9.0 kPa/m from the plane-channel formula, 17.0 kPa/m in a square duct.',
        "ex2": 'A Newtonian calculation against the viscoelastic and viscoplastic ones. (a) Largest Pakdel–McKinley number: zero for the Newtonian fluid, 0.60 for the Oldroyd-B fluid, above the assumed limit. (b) Flow rate in the square duct: 0.56 for the Newtonian fluid, zero for the Bingham fluid at $\\mathrm{Bn} = 0.56$.',
        "ex3": '(a) Largest Weissenberg number that keeps $\\mathcal{M}$ below 0.28, found by bisection, against the wall amplitude. (b) Dimensionless pressure drop at that rate.',
    },
}

FIGURES = {}
