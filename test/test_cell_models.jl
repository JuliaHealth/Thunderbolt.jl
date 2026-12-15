using Test
using Thunderbolt

const T = Thunderbolt

# Forward Euler on a single cell, returning the final state and the peak of state `idx`.
function integrate_cell(model, u₀, x, idx; dt = 0.01, tf = 400.0)
    u = copy(u₀)
    du = zero(u)
    peak = u[idx]
    for _ = 1:round(Int, tf/dt)
        T.cell_rhs!(du, u, x, 0.0, model)
        u .+= dt .* du
        peak = max(peak, u[idx])
    end
    return u, peak
end

@testset "Aliev-Panfilov is excitable" begin
    model = T.AlievPanfilovModel()
    φidx = T.transmembranepotential_index(model)

    subthreshold = zeros(2)
    subthreshold[φidx] = model.a / 2
    u, peak = integrate_cell(model, subthreshold, nothing, φidx)
    @test peak ≈ model.a / 2
    @test abs(u[φidx]) < 1e-3

    suprathreshold = zeros(2)
    suprathreshold[φidx] = 4 * model.a
    u, peak = integrate_cell(model, suprathreshold, nothing, φidx; tf = 2000.0)
    @test peak > 0.9
    @test abs(u[φidx]) < 1e-2
end

@testset "Stretch activated Aliev-Panfilov" begin
    model = T.StretchActivatedAlievPanfilovModel()
    @test T.state_symbols(model) == (:s, :φₘ, :Ca)
    @test T.num_states(model) == 3
    @test T.default_initial_state(model) == zeros(3)

    @testset "Unstretched cell follows Aliev-Panfilov" begin
        u₀ = [0.0, 0.2, 0.0]
        for x in (nothing, (; λ = 1.0))
            u, _ = integrate_cell(model, u₀, x, 2; tf = 100.0)
            uap, _ = integrate_cell(model.ap, u₀[1:2], nothing, 2; tf = 100.0)
            @test u[1:2] ≈ uap
        end
    end

    @testset "Stretch depolarizes, compression does not" begin
        du = zeros(3)
        rest = zeros(3)
        T.cell_rhs!(du, rest, (; λ = 1.1), 0.0, model)
        @test du[2] > 0
        T.cell_rhs!(du, rest, (; λ = 0.9), 0.0, model)
        @test du[2] == 0
        # The current vanishes at its reversal potential.
        duref = zeros(3)
        T.cell_rhs!(du, [0.0, model.Eₛ, 0.0], (; λ = 1.1), 0.0, model)
        T.cell_rhs!(duref, [0.0, model.Eₛ, 0.0], (; λ = 1.0), 0.0, model)
        @test du[2] ≈ duref[2]
    end

    @testset "Sufficient stretch triggers an action potential" begin
        x = (; λ = 1.0 + 2 * 0.005 / model.Gₛ)
        _, peak = integrate_cell(model, zeros(3), x, 2; tf = 2000.0)
        @test peak > 0.9
    end

    @testset "Calcium follows the action potential" begin
        u, peak = integrate_cell(model, [0.0, 0.2, 0.0], nothing, 3; tf = 2000.0)
        @test 0.5 < peak < 1.0
        @test abs(u[3]) < 1e-2
    end
end
