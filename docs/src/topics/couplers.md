# Couplers

Many multiphysics problems can be described by having individual physics + coupling terms.
Couplers act as the abstraction layer to describe these terms.

!!! warning
    There is no generic coupling interface yet. The mechanism below is what the existing couplings
    are built from.

## Coupling subproblems of an operator split

A `GenericSplitFunction` lists its subproblems together with their index sets in the solution vector
and one synchronizer per subproblem. The synchronizer of a subproblem is called right before this
subproblem is advanced in time, which is where data from the other subproblems is handed over.

[`ParameterSynchronizer`](@ref) is the generic synchronizer. It reads a part of the solution vector,
applies a transfer operator and writes the result into a buffer which the receiving model evaluates,
e.g. the values of a [`DofFieldCoefficient`](@ref). The transfer operator can change the mesh
([`NodalIntergridInterpolation`](@ref)) or derive a quantity on the way
([`FiberStretchTransfer`](@ref)). The
[electromechanics tutorial](@ref em-tutorial_simple-electromechanics) shows the pieces together.

The buffers are not part of the solution vector. They hold whatever the last synchronization wrote,
so they need valid values before the first time step.
