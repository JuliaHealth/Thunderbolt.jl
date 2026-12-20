# Nonlinear Solver

## Multi-Level Newton-Raphson

A quadratically convergent Newton-Raphson scheme has been proposed by [RabSanHsu:1979:mna](@citet).
Let us assume we have a block-nonlinear problem with unknowns $\hat{\bm{u}}$ and $\hat{\bm{q}}$ of the following form:

```math
\begin{aligned}
    \bm{\hat{f}_{\textrm{G}}}(\hat{\bm{u}}, \hat{\bm{q}}) &= 0 \\
    \bm{\hat{f}_{\textrm{L}}}(\hat{\bm{u}}, \hat{\bm{q}}) &= 0
\end{aligned}
```

where solving $\bm{\hat{f}_{\textrm{L}}}(\hat{\bm{u}}, \hat{\bm{q}}) = 0$ is easy to solve for fixed $\hat{\bm{u}}$.
If we can enforce this constraint, then we can rewrite the first equation by *implicit function theorem* as:
```math
\bm{\hat{f}_{\textrm{G}}}(\hat{\bm{u}}, \hat{\bm{q}}(\hat{\bm{u}})) = 0
```
Solving this modified problem with a Newton-Raphson algorithm requires a linearization around $\hat{\bm{u}}$, such that we have to solve at each Newton step the following linear problem
```math
\left( \frac{\partial  \bm{\hat{f}_{\textrm{G}}} }{\partial \hat{\bm{u}}} + \frac{\partial \bm{\hat{f}_{\textrm{G}}} }{\partial \hat{\bm{q}}} \frac{\mathrm{d} \hat{\bm{q}} }{\mathrm{d} \hat{\bm{u}}} \right) \Delta \hat{\bm{u}} = -\bm{\hat{f}_{\textrm{G}}}(\hat{\bm{u}}, \hat{\bm{q}}(\hat{\bm{u}}))
```
In the continuum mechanics community the system matrix is also known as the *consistent linearization*.

The last missing piece the implicit function part for the system matrix, which is determined by solving an additional linear system:
```math
\frac{\partial \bm{\hat{f}_{\textrm{L}}}(\hat{\bm{u}}^{i}, \hat{\bm{q}}^{i}) }{\partial \hat{\bm{q}}} \frac{\mathrm{d} \hat{\bm{q}} }{\mathrm{d} \hat{\bm{u}}} = -\frac{\partial \bm{\hat{f}_{\textrm{L}}}(\hat{\bm{u}}^{i}, \hat{\bm{q}}^{i}) }{\partial \hat{\bm{u}}}
```

### Using finite-element structure

Time discretization schemes applied to finite element semi-discretizations with $L_2$ variables (called *internal variables*) usually lead to block-nonlinear problems with *local-global structure*, as described above.
This is commonly found in continuum mechanics problems.
The local-global structure is simply a result of the algebraic decoupling of the internal variables, as they are associated with the quadrature points.
For the resulting nonlinear form of the space-time discretization with field unknowns $u$ and internal unknowns $q = (q_1, ... q_{nqp})$, we can write the finite element discretization formally as

```math
\begin{aligned}
    f_G(u,q,p,t) =& ... \\
    f_{Q}(u,q,p,t) =& ... \\
\end{aligned}
```

TODO picture with the fundamental decomposition operators

The internal unknowns $q$ are located at the quadrature points which implies the following structure

```math
\begin{aligned}
    f_{Q_1}(u,q_1,p,t) =& ... \\
    f_{Q_2}(u,q_2,p,t) =& ... \\
    \vdots \\
    f_{Q_{nqp}}(u,q_{nqp},p,t) = &... \\
\end{aligned}
```

### Example: Creep Test of 1D Linear Viscoelasticity

A simple linear viscoelastic material model in 1D in weak form is:

```math
\begin{aligned}
                0 =& \int_{\Omega} (E_0 \partial_x u(x,t) + E_1 (\partial_x u(x,t) + q(x,t))) \cdot \partial_x \delta u(x) \textrm{d}x + Neumann \\
\partial_t q(x,t) =& \frac{E_1}{\eta_1} (\partial_x u(x,t)-q(x,t))
\end{aligned}
```

Assuming we have a single 1D element $\Omega = [-1,1]$ with linear ansatz functions and Gauss-Legendre quadrature (i.e. 2 points) the Neumann condition $\partial_x u(1,t) = 1$ and the Dirichlet condition $u(-1,t) = 0$, then applying a Galerkin semi-discretization yields the following linear DAE in mass matrix form:

```math
\begin{aligned}
            0   &=  \tilde{u}_1 \\
            0   &=  0.5\left(-(E_0 + E_1) \tilde{u}_1 + (E_0 + E_1) \tilde{u}_2 - E_1 \tilde{q}_1 - E_1 \tilde{q}_2 + 1\right) \\
d_t \tilde{q}_1 &= \frac{E_1}{\eta_1} (-\tilde{u}_1+\tilde{u}_2-\tilde{q}_1) \\
d_t \tilde{q}_2 &= \frac{E_1}{\eta_1} (-\tilde{u}_1+\tilde{u}_2-\tilde{q}_2)
\end{aligned}
```
or, after condensing the first equation,
```math
\begin{aligned}
            0   &= 0.5\left((E_0 + E_1) \tilde{u}_2(t) - E_1 \tilde{q}_1(t) - E_1 \tilde{q}_2(t) + 1\right) \\
d_t \tilde{q}_1(t) &= \frac{E_1}{\eta_1} (-\tilde{u}_1+\tilde{u}_2(t)-\tilde{q}_1(t)) \\
d_t \tilde{q}_2(t) &= \frac{E_1}{\eta_1} (-\tilde{u}_1+\tilde{u}_2(t)-\tilde{q}_2(t))
\end{aligned}
```

Applying the Backward Euler in time to this system we obtain the ,,nonlinear'' system
```math
\begin{aligned}
 0 &= 0.5\left((E_0 + E_1) \hat{\tilde{u}}^n_2 - E_1 \hat{\tilde{q}}_1 - E_1 \hat{\tilde{q}}_2 + f(t_n)\right) &= f_G(\hat{\tilde{u}}_2, \hat{\tilde{q}}_1, \hat{\tilde{q}}_2) \\
 0 &= \hat{\tilde{q}}^n_1 - \hat{\tilde{q}}^{n-1}_1 - \Delta t_n \frac{E_1}{\eta_1} (-\hat{\tilde{u}}_1+\hat{\tilde{u}}_2-\hat{\tilde{q}}_1) &= f_{Q_1}(\hat{\tilde{u}}_2, \hat{\tilde{q}}_1) \\
 0 &= \hat{\tilde{q}}^n_2 - \hat{\tilde{q}}^{n-1}_2 - \Delta t_n \frac{E_1}{\eta_1} (-\hat{\tilde{u}}_1+\hat{\tilde{u}}_2-\hat{\tilde{q}}_2) &= f_{Q_2}(\hat{\tilde{u}}_2, \hat{\tilde{q}}_2) \\
\end{aligned}
```

where we can observe that the internal problems are decoupled. The system can now be solved with the multi-level Newton-Raphson as described above.

## [Jacobian recycling](@id theory_jacobian-recycling)

Each Newton step solves a linear system with the *system matrix* $W$, the Jacobian of the residual.
Assembling and factorizing $W$ is often the most expensive part of an implicit time step.
Jacobian recycling keeps one matrix over several iterations and over several time steps, and pays for it with more, but cheaper, iterations.
The literature knows the iteration as the *modified*, *simplified* or *chord* Newton method or as a *Newton-like* iteration, and the decision when to replace the matrix as *iteration control* or *matrix strategy*.
This section gives the idea for an iteration on a single level and leaves the proofs to the references.

### Convergence with a kept matrix

Let $r(u) = 0$ be the nonlinear system of one time step, $u_\star$ its solution and $W_\star = r'(u_\star)$ the system matrix there.
With a matrix $W$ from an earlier iterate or an earlier time step the iteration reads
```math
W \Delta u_k = -r(u_k) \, , \qquad u_{k+1} = u_k + \Delta u_k \, .
```
The residual is evaluated anew in every iteration, so a kept matrix does not change the solution which the iteration converges to.
It changes the rate: close to the solution each iteration multiplies the error by $I - W^{-1} W_\star$.
The convergence is therefore linear with the *contraction factor*
```math
\Theta \approx \| W^{-1} (W - W_\star) \| \, ,
```
and it is lost once $\Theta$ reaches one [Deu:2004:nmn; Sec. 2.1.3](@cite).
A solve which starts with the error $e_0$ takes about $\log(\|e_0\| / \mathrm{tol}) / \log(1 / \Theta)$ iterations to reach the tolerance $\mathrm{tol}$ [OlsSod:1998:svp](@cite).
In a running iteration $\Theta$ is measured as the ratio of two consecutive increments or residuals.

### What makes a matrix stale

An implicit time step of a finite element model with the mass matrix $M$ leads to
```math
W = c \, M + K(u) \, , \qquad c = \frac{1}{\Delta t} \;\; \text{(backward Euler)} \, , \qquad c = \frac{1}{\beta \Delta t^2} \;\; \text{(Newmark)} \, ,
```
where $K$ is the tangent of the remaining terms, the tangent stiffness in the [displacement form of the Newmark method](@ref theory_newmark).
A matrix which was assembled at the state $\bar{u}$ with the weight $\bar{c}$ differs from the one of the current step by
```math
W - W_\star = (\bar{c} - c) \, M + K(\bar{u}) - K(u_\star) \, .
```
For a single unknown with the mass $m$, the stiffness $\bar{k}$ at assembly and the current stiffness $k$ this is
```math
\Theta = \frac{(\bar{c} - c) \, m + (\bar{k} - k)}{\bar{c} \, m + \bar{k}} \, ,
```
and a finite element model has one such ratio per mode.
Three quantities decide what a solve with a kept matrix costs:

* **The change of the step size.**
  Where the inertia dominates ($\bar{c} m \gg \bar{k}$), $\Theta \approx 1 - c / \bar{c}$.
  A larger step converges there, slowly if it is much larger.
  A smaller step diverges once $c > 2 \bar{c}$, which for the Newmark method is a step size below $\overline{\Delta t} / \sqrt{2}$.
  [GusSod:1997:csi](@citet) bound this part by the relative change of the step size for first order systems, [FelPar:1979:dti](@citet) and [ThoGla:1988:vov](@citet) treat second order systems.
  These works scale the matrix by $1/c$, which moves the effect from the slow modes to the stiff ones.
* **The change of the tangent.**
  Where the stiffness dominates ($\bar{c} m \ll \bar{k}$), $\Theta \approx 1 - k / \bar{k}$.
  This part grows with the distance in time and in state from the point of assembly, the *age* of the matrix.
  It fades with the step size as long as $M$ is positive definite [ShiVan:1991:iti](@cite).
  Without inertia, as for the [homotopy path methods](@ref theory_homotopy-path-methods), what bounds it is the length of the step along the solution path [Deu:2004:nmn; Sec. 5.1](@cite).
* **The start value.**
  A linearly convergent iteration pays for a poor initial guess with iterations, through $\|e_0\|$ above.

[Ale:1991:mnm](@citet) proves for a class of stiff first order systems that the iteration converges with a rate independent of the stiffness, if these three quantities together are small enough.

### When to replace the matrix

A new matrix costs an assembly and a factorization, a kept one costs iterations.
Codes for stiff problems commonly replace the matrix when the measured $\Theta$ exceeds a fixed limit, and suppress small changes of the step size so that the factorization can be kept [HaiWan:1996:sod; Sec. IV.8](@cite), [ZieXie:1991:sae](@cite).
[GusSod:1997:csi](@citet) separate the two causes: after a change of the step size it is enough to factorize $c M + K$ again with the stored tangent, and only a changed tangent calls for a new assembly.
[OlsSod:1998:svp; Sec. 4](@citet) derive the limit from the cost instead of fixing it: the matrix is kept as long as the average work per time step, with the work for the matrix included, does not increase.
With an iterative linear solver of relative tolerance $\eta$ the contraction factor of a step is bounded by $\eta + (1 + \eta) \Theta$, so nothing is gained by solving more accurately than the matrix contracts [BlaKoh:1993:ein](@cite).

### In Thunderbolt

| Idea | Implementation |
|:-----|:---------------|
| One matrix for all iterations of a solve | [`FrozenJacobian`](@ref) |
| One matrix across solves and time steps | [`RecycledJacobian`](@ref) |
| Convergence test on the increments, in the error norm of the time integration | [`ScaledIncrementTolerance`](@ref) |
| Tolerance of the linear solver which follows the contraction | [`EisenstatWalkerForcing`](@ref) |

[`RecycledJacobian`](@ref) works with fixed limits on $\Theta$ and on the relative change of the weight $c$ ([`Thunderbolt.step_size_weight`](@ref)).
It assembles and factorizes together, and it repeats a solve which fails with a kept matrix with a new one.
A solve also fails if a step is not confirmed by the kept matrix it was taken with: from the iterate which the step led to, the step with the same matrix has to be shorter, the natural monotonicity test [Deu:2004:nmn; Sec. 3.3.2](@cite).

## References

```@bibliography
Pages = ["nonlinear-solver.md"]
Canonical = false
```
