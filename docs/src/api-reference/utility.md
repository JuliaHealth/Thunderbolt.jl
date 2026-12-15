```@meta
DocTestSetup = :(using Thunderbolt)
```

# Utility

## Collections

```@docs
Thunderbolt.InterpolationCollection
getinterpolation
Thunderbolt.ScalarInterpolationCollection
Thunderbolt.VectorInterpolationCollection
Thunderbolt.VectorizedInterpolationCollection
LagrangeCollection
QuadratureRuleCollection
getquadraturerule
CellValueCollection
FacetValueCollection
```

## Iteration

```@docs
QuadraturePoint
QuadratureIterator
```

## IO

```@docs
ParaViewWriter
JLD2Writer
store_timestep!
store_timestep_celldata!
store_timestep_field!
finalize_timestep!
finalize!
```

## Transfer Operators

```@docs
NodalIntergridInterpolation
FiberStretchTransfer
Thunderbolt.transfer!
ParameterSynchronizer
ChildParameters
CopyTransfer
```

## Postprocessing


### ECG

```@docs
Thunderbolt.PoissonECGReconstructionCache
Thunderbolt.Plonsey1964ECGGaussCache
Thunderbolt.Geselowitz1989ECGLeadCache
Thunderbolt.evaluate_ecg
```
