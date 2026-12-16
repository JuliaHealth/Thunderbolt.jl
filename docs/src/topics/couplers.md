# Couplers

Many multiphysics problems can be described by having individual physics + coupling terms.
Couplers act as the abstraction layer to describe these terms.

!!! warning
    There is no generic coupling interface yet. The mechanism below is what the existing couplings
    are built from.

A coupler is declared once in the model. How it is realized is decided when the model is
discretized: `semidiscretize` lowers the model either into one monolithic problem or, if the model
is annotated with a split, into the subproblems of an operator split.

## Coupling within one problem

In a monolithic problem the coupler becomes terms of one weak form. Unknowns which belong to no mesh
entity, e.g. a chamber pressure or the states of a lumped circuit, are algebraic variables of the
problem's `DofHandler`, and the rows of these unknowns are contributed by one algebraic term.

For the 3D-0D coupling of [`RSAFDQ2022Model`](@ref) these are

  * one [`Pressure3D0DVolumeCoupler`](@ref) per chamber, a facet term which applies the chamber
    pressure to the chamber surface and integrates the chamber volume, and
  * the [`LumpedCirculationTerm`](@ref), which contributes the circuit and balances its chamber
    volumes against the ones of the mesh.

The two belong together: the facet term opens the row of a chamber pressure and the algebraic term
closes it. `semidiscretize` therefore takes the coupled model, and refuses a structural model which
carries the facet term on its own.

The resulting function is a [`QuasiStaticFunction`](@ref) or an [`ElastodynamicsFunction`](@ref). Its
circuit rows read a rate, so it is stepped by a time integrator ([`BackwardEulerSolver`](@ref),
[`GeneralizedAlphaSolver`](@ref)) and refused by [`HomotopyPathSolver`](@ref). The chamber volumes of
the circuit have to agree with the ones of the mesh initially, which the default initial condition
ensures.

With inertia the chamber volume constrains the displacement, and the time integrator has to damp
(`ρ∞ < 1`): the chamber pressure otherwise alternates from step to step. The pressure also loses
accuracy whenever the step size changes. [`GeneralizedAlphaSolver`](@ref) has no step size control,
while a damped [`NewmarkSolver`](@ref) adapts its step size by an error estimate of the displacement
alone, unless `adaptive = false` is passed to `init`. The integrator also
projects the initial velocity onto the flow of the circuit. A wall which is at rest while the
circuit fills or empties the chamber is thereby set in motion at once, and rings afterwards as far
as the step resolves it.

Annotating the model with [`RSAFDQ2022FlowConstrained`](@ref) adds a second multiplier per
chamber. Its row holds the time derivative of the volume constraint: the rate at which the wall
changes the chamber volume equals the rate of the chamber volume of the circuit. The time integrator
then corrects the displacement of a step against its velocity along one fixed direction per chamber,
see [LunSim:2006:scm](@cite) for schemes of this kind. The chamber volumes still agree exactly, the
multiplier vanishes with the step size, and a change of the step size disturbs the chamber pressure
less. A term which reads the velocity, such as a dashpot, lacks the multiplier in its tangent.

A linear solver for block systems such as [`SchurComplementLinearSolver`](@ref) receives the system
matrix split into the unknowns on the mesh and the algebraic ones.

## Coupling subproblems of an operator split

A `GenericSplitFunction` lists its subproblems together with their index sets in the solution vector
and one synchronizer per subproblem. The synchronizer of a subproblem is called right before this
subproblem is advanced in time, which is where data from the other subproblems is handed over.

[`ParameterSynchronizer`](@ref) is the generic synchronizer. It reads a part of the solution vector,
applies a transfer operator and writes the result into a target which the receiving model evaluates.
What varies is the kind of data:

| Source | Target | Transfer operator |
| :----- | :----- | :---------------- |
| scalar unknowns | a vector, or [`ChildParameters`](@ref) | [`CopyTransfer`](@ref) |
| field or cell state | values of a [`DofFieldCoefficient`](@ref) | [`NodalIntergridInterpolation`](@ref) |
| quantity derived from a field | values of a [`DofFieldCoefficient`](@ref) | e.g. [`FiberStretchTransfer`](@ref) |

[`RSAFDQ2022Split`](@ref) lowers the 3D-0D coupling this way. The structural problem keeps the
chamber pressures as unknowns and takes the chamber volumes of the circuit as data through
[`PrescribedChamberVolumes`](@ref), and the circuit takes the chamber pressures as data. The
structural problem is advanced first and sees the chamber volumes of the previous step; the circuit
then advances with the pressures of the current one. An [`ElectromechanicsModel`](@ref) sets
its synchronizers up from a list of exchanges, see the
[electromechanics tutorial](@ref em-tutorial_simple-electromechanics).

The targets are not part of the solution vector. They hold whatever the last synchronization wrote,
so they need valid values before the first time step.

!!! note
    With an elastodynamic structural problem the split hands the 3D problem a chamber volume which
    jumps from step to step. The error estimate of the structural time integrator does not shrink
    with the step size across such a jump, so use a fixed step there.
