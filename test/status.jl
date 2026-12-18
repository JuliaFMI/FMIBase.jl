#
# Copyright (c) 2024 Tobias Thummerer, Lars Mikelsons
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

# Handling of the status `fmiXDiscard` and `fmiXError` while solving (`discarded`, `terminateOnFailure!`).
# The flag `termSim` and the instance state are set by the importer (FMIImport), so they are set by hand here.

import FMIBase: discarded, terminateOnFailure!
import FMIBase.SciMLBase: ReturnCode

# minimal integrator, that only supports what `terminateOnFailure!` needs
mutable struct StatusTestSolution
    retcode::ReturnCode.T
end
mutable struct StatusTestIntegrator
    t::Float64
    sol::StatusTestSolution
end
StatusTestIntegrator() = StatusTestIntegrator(0.5, StatusTestSolution(ReturnCode.Default))
function FMIBase.SciMLBase.terminate!(integrator::StatusTestIntegrator)
    integrator.sol.retcode = ReturnCode.Terminated
    return nothing
end

@testset "Status handling while solving" begin
    for (c, fmu, stateContinuousTime, stateError) in (
        (
            FMU2Component{FMU2}(),
            FMU2(),
            fmi2ComponentStateContinuousTimeMode,
            fmi2ComponentStateError,
        ),
        (
            FMU3Instance{FMU3}(),
            FMU3(),
            fmi3InstanceStateContinuousTimeMode,
            fmi3InstanceStateError,
        ),
    )
        c.fmu = fmu
        c.state = stateContinuousTime
        @test !c.termSim

        ### discarded ###

        # successful evaluation
        evaluated = false
        @test !discarded(c) do
            evaluated = true
        end
        @test evaluated
        @test !c.termSim

        # discard: The FMU state is unchanged, the step can be repeated (no termination)
        @test discarded(c) do
            c.termSim = true
        end
        @test !c.termSim

        # error: The FMU left continuous time mode, the simulation must be terminated
        @test !discarded(c) do
            c.termSim = true
            c.state = stateError
        end
        @test c.termSim

        # a termination requested before (e.g. discard in a callback) is kept ...
        c.state = stateContinuousTime
        c.termSim = true
        @test !discarded(c) do
        end
        @test c.termSim

        # ... also if the evaluation is discarded
        @test discarded(c) do
            c.termSim = true
        end
        @test c.termSim

        ### terminateOnFailure! ###

        # no failure
        c.termSim = false
        integrator = StatusTestIntegrator()
        @test !terminateOnFailure!(c, integrator, "test(...)")
        @test integrator.sol.retcode == ReturnCode.Default

        # termination requested (discard or error)
        c.termSim = true
        @test terminateOnFailure!(c, integrator, "test(...)")
        @test integrator.sol.retcode == ReturnCode.Terminated
        @test terminateOnFailure!(c, integrator, "test(...)") # repeated call
        @test integrator.sol.retcode == ReturnCode.Terminated

        # FMU is not in continuous time mode anymore
        c.termSim = false
        c.state = stateError
        integrator = StatusTestIntegrator()
        @test terminateOnFailure!(c, integrator, "test(...)")
        @test integrator.sol.retcode == ReturnCode.Terminated
    end
end
