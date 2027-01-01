using Thunderbolt
using Test

struct DisplayTestFunction <: Thunderbolt.AbstractSemidiscreteFunction end

@testset "Semidiscrete problem display" begin
    problem = Thunderbolt.ODEProblem(DisplayTestFunction(), [1.0, 2.0], (0.0, 1.0))

    expected = join(
        (
            "ODEProblem:",
            "  function: DisplayTestFunction",
            "  time span: (0.0, 1.0)",
            "  initial state: 2 values",
        ),
        "\n",
    )
    @test sprint(show, MIME"text/plain"(), problem) == expected
end
