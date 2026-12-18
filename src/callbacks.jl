#
# Copyright (c) 2024 Tobias Thummerer, Lars Mikelsons
# Licensed under the MIT license. See LICENSE file in the project root for details.
#

import ProgressMeter

const derivative_discontinuity! = if isdefined(SciMLBase, :derivative_discontinuity!)
    SciMLBase.derivative_discontinuity!
else
    SciMLBase.u_modified!
end

# Error handling during solving, see FMISpec2.0.4[p.19] (2.1.3) and FMISpec3.0 (2.2.4):
# - `fmiXError`: The simulation cannot be continued, it is terminated (`terminateOnFailure!`).
# - `fmiXDiscard`: The FMU is in the same state as before the call, it is recommended to repeat the
#   step with a smaller step size (`discarded`, used for the right-hand side). If this is not possible
#   (discard while handling a callback, where the step is already accepted), the simulation is terminated.
# The flag `c.termSim` is set by FMIImport if a FMU function returns `fmiXDiscard` or worse.

"""
    discarded(evaluate, c::FMUInstance)

Runs `evaluate()` (the evaluation of the FMU as part of the right-hand side of the ODE) and returns
`true`, if the FMU discarded the evaluation (status `fmiXDiscard`). In this case, the right-hand side
must return `NaN`, so that adaptive solvers reject the step and repeat it with a smaller step size
(solvers without step size control stop with return code `Unstable`).
"""
function discarded(evaluate, c::FMUInstance)
    termSim = c.termSim
    c.termSim = false
    evaluate()
    if c.termSim && isContinuousTimeMode(c)
        # discard: The FMU is in the same state as before the call, the step can be repeated
        c.termSim = termSim
        return true
    end
    c.termSim = c.termSim || termSim
    return false
end

"""
    terminateOnFailure!(c::FMUInstance, integrator, caller::String)

Terminates the integration if the FMU cannot be evaluated any further, this is if a FMU function
returned `fmiXDiscard` or `fmiXError` outside of the right-hand side (`c.termSim`) or if the FMU
is not in continuous time mode anymore (after an error).
Returns `true` if the simulation is terminated, the calling callback must return immediately then.
The solve finishes with return code `Terminated`, so the solution has `success = false`.
"""
function terminateOnFailure!(c::FMUInstance, integrator, caller::String)
    if !c.termSim && isContinuousTimeMode(c)
        return false
    end

    if integrator.sol.retcode != SciMLBase.ReturnCode.Terminated
        logError(
            c.fmu,
            "$(caller): Terminating simulation at t=$(unsense(integrator.t))s, because the FMU returned a discard or error status (solution has `success=false`).\n" *
            "If the FMU printed no message, check that the FMU message printing is enabled (tool dependent, selected during export) and see https://juliafmi.github.io/FMI.jl/dev/features/#Debugging-/-Logging",
        )
        SciMLBase.terminate!(integrator)
    end

    return true
end

# returns the event indicators for an FMU
function condition(c::FMUInstance, out, x, t, integrator, inputFunction)
    if terminateOnFailure!(c, integrator, "condition(...)")
        out .= 1.0 # no event
        return nothing
    end

    condition!(c, out, x, t, inputFunction)

    # the event indicators are undefined if the FMU discarded, the step is already done
    if terminateOnFailure!(c, integrator, "condition(...)")
        out .= 1.0 # no event
    end
    return nothing
end

function condition!(
    c::FMUInstance,
    ec,
    x::AbstractArray{<:Real},
    t::Real,
    inputFunction::Union{Nothing,FMUInputFunction},
)
    @assert isContinuousTimeMode(c) "condition!(...):\n" * ERR_MSG_CONT_TIME_MODE

    c.solution.evals_condition += 1

    u = getEmptyReal(c)
    u_refs = getEmptyValueReference(c)
    if !isnothing(inputFunction)
        u = eval!(inputFunction, c, x, t)
        u_refs = inputFunction.vrs
    end

    c(; x = x, u = u, u_refs = u_refs, t = t, ec = ec)

    @debug "condition!(c=_, ec=$(ec), x=_, t=$(t), integrator=_, inputFunction=_) -> nothing"

    return nothing
end

# Read next time event from FMU and provide it to the integrator 
function time_choice(c::FMU2Component, integrator, tStart, tStop)

    if terminateOnFailure!(c, integrator, "time_choice(...)")
        return nothing
    end

    c.solution.evals_timechoice += 1

    if isTrue(c.eventInfo.nextEventTimeDefined)

        if c.eventInfo.nextEventTime >= tStart && c.eventInfo.nextEventTime <= tStop
            @debug "time_choice(...) -> $(c.eventInfo.nextEventTime)"
            return c.eventInfo.nextEventTime
        else
            # the time event is outside the simulation range!
            @debug "Next time event @$(c.eventInfo.nextEventTime)s is outside simulation time range ($(tStart), $(tStop)), skipping.\ntime_choice(...) -> $(c.eventInfo.nextEventTime)"
            return nothing
        end
    else
        @debug "No event time defined, skipping.\ntime_choice(...) -> nothing"
        return nothing
    end
end
function time_choice(c::FMU3Instance, integrator, tStart, tStop)

    if terminateOnFailure!(c, integrator, "time_choice(...)")
        return nothing
    end

    c.solution.evals_timechoice += 1

    if isTrue(c.nextEventTimeDefined)

        if c.nextEventTime >= tStart && c.nextEventTime <= tStop
            @debug "time_choice(...) -> $(c.nextEventTime)"
            return c.nextEventTime
        else
            # the time event is outside the simulation range!
            @debug "Next time event @$(c.nextEventTime)s is outside simulation time range ($(tStart), $(tStop)), skipping.\ntime_choice(...) -> $(c.nextEventTime)"
            return nothing
        end
    else
        @debug "No event time defined, skipping.\ntime_choice(...) -> nothing"
        return nothing
    end
end

# f evaluation (IP)
function f(
    c::FMUInstance,
    dx::AbstractArray{<:Real},
    x::AbstractArray{<:Real},
    p::Tuple,
    t::Real,
    inputFunction::Union{Nothing,FMUInputFunction};
    force::Bool = false,
)
    c.solution.evals_fx_inplace += 1

    @debug "f(t=$(t), ...) [in-place, eval count: $(c.solution.evals_fx_inplace)]"

    u = getEmptyReal(c)
    u_refs = getEmptyValueReference(c)
    if !isnothing(inputFunction)
        u = eval!(inputFunction, c, x, t)
        u_refs = inputFunction.vrs
    end

    oldForce = c.force
    c.force = force

    isDiscarded = discarded(c) do
        if c.fmu.isZeroState
            c(; u = u, u_refs = u_refs, t = t)
        else
            c(; dx = dx, x = x, u = u, u_refs = u_refs, t = t)
        end
    end

    c.force = oldForce

    if isDiscarded
        # the solver rejects the step and repeats it with a smaller step size
        fill!(dx, NaN)
    end

    return nothing
end

# f evaluation (OOP)
function f(
    c::FMUInstance,
    x::AbstractArray{<:Real},
    p::Tuple,
    t::Real,
    inputFunction::Union{Nothing,FMUInputFunction};
    kwargs...,
)

    c.solution.evals_fx_outofplace += 1

    @debug "f(t=$(t), ...) [out-of-place, eval count: $(c.solution.evals_fx_outofplace)]"

    dx = zeros(getRealType(c), length(x))

    f(c, dx, x, p, t, inputFunction; kwargs...)

    # correct statistics, because fx-call above -> this was in fact an out-of-place evaluation
    c.solution.evals_fx_inplace -= 1

    return dx
end

# just set state, time, etc. no getter
function f_set(
    c::FMUInstance,
    x::AbstractArray{<:Real},
    t::Real,
    inputFunction::Union{Nothing,FMUInputFunction};
    force::Bool = false,
)
    # Info: no `dx` is allocated, so this counts as "in-place"
    c.solution.evals_fx_inplace += 1

    @debug "f(t=$(t), ...) [in-place, eval count: $(c.solution.evals_fx_inplace)]"

    u = getEmptyReal(c)
    u_refs = getEmptyValueReference(c)
    if !isnothing(inputFunction)
        u = eval!(inputFunction, c, x, t)
        u_refs = inputFunction.vrs
    end

    oldForce = c.force
    c.force = force

    c(; x = x, u = u, u_refs = u_refs, t = t)

    c.force = oldForce

    return nothing
end

# save FMU values 
function saveValues(c::FMUInstance, recordValues, x, t, integrator, inputFunction)

    if terminateOnFailure!(c, integrator, "saveValues(...)")
        return ntuple(_ -> NaN, length(recordValues))
    end

    c.solution.evals_savevalues += 1

    # update inputs
    f_set(c, x, t, inputFunction)

    # ToDo: Replace by inplace statement!
    return (getValue(c, recordValues)...,)
end

function saveEventIndicators(
    c::FMUInstance,
    recordEventIndicators,
    x,
    t,
    integrator,
    inputFunction,
)

    if terminateOnFailure!(c, integrator, "saveEventIndicators(...)")
        return ntuple(_ -> NaN, length(recordEventIndicators))
    end

    c.solution.evals_saveeventindicators += 1

    f_set(c, x, t, inputFunction)

    out = zeros(getRealType(c), c.fmu.modelDescription.numberOfEventIndicators)
    condition!(c, out, x, t, inputFunction)

    # ToDo: Replace by inplace statement!
    return (out[recordEventIndicators]...,)
end

function saveEigenvalues(c::FMUInstance, x, t, integrator, inputFunction)

    if terminateOnFailure!(c, integrator, "saveEigenvalues(...)")
        return ntuple(_ -> NaN, 2 * length(x)) # real and imaginary parts
    end

    c.solution.evals_saveeigenvalues += 1

    f_set(c, x, t, inputFunction)

    # ToDo: Replace this by an directional derivative call!
    A = ReverseDiff.jacobian(_x -> FMI.f(c, _x, [], t), x)
    eigs = eigvals(A)

    vals = []
    for e in eigs
        push!(vals, real(e))
        push!(vals, imag(e))
    end

    # ToDo: Replace by inplace statement!
    return (vals...,)
end


# Does one step in the simulation.
function stepCompleted(
    c::FMU2Component,
    x,
    t,
    integrator,
    inputFunction,
    progressMeter,
    tStart,
    tStop,
)

    if terminateOnFailure!(c, integrator, "stepCompleted(...)")
        return nothing
    end

    c.solution.evals_stepcompleted += 1

    if !isnothing(progressMeter)
        stat = 1000.0 * (t - tStart) / (tStop - tStart)
        if !isnan(stat)
            stat = floor(Integer, stat)
            ProgressMeter.update!(progressMeter, stat)
        end
    end

    noSetFMUStatePriorToCurrentPoint = fmi2False
    status = fmi2CompletedIntegratorStep!(
        c,
        noSetFMUStatePriorToCurrentPoint,
        c._ptr_enterEventMode,
        c._ptr_terminateSimulation,
    )

    if terminateOnFailure!(c, integrator, "stepCompleted(...)")
        return nothing
    end

    if isTrue(c.terminateSimulation)
        @error "stepCompleted(...): FMU requested termination!"
    end

    @debug "stepCompleted(t=$(t), ...) -> enterEventMode=$(c.enterEventMode), terminateSimulation=$(c.terminateSimulation)"

    if isTrue(c.enterEventMode)
        affectFMU!(c, integrator, -1, inputFunction)
    else
        if !isnothing(inputFunction)
            u = eval!(inputFunction, c, x, t)
            u_refs = inputFunction.vrs
            fmi2SetReal(c, u_refs, u) # [ToDo] other input types
        end
    end
end
function stepCompleted(
    c::FMU3Instance,
    x,
    t,
    integrator,
    inputFunction,
    progressMeter,
    tStart,
    tStop,
)

    if terminateOnFailure!(c, integrator, "stepCompleted(...)")
        return nothing
    end

    c.solution.evals_stepcompleted += 1

    if !isnothing(progressMeter)
        stat = 1000.0 * (t - tStart) / (tStop - tStart)
        if !isnan(stat)
            stat = floor(Integer, stat)
            ProgressMeter.update!(progressMeter, stat)
        end
    end

    noSetFMUStatePriorToCurrentPoint = fmi3False
    status = fmi3CompletedIntegratorStep!(
        c,
        noSetFMUStatePriorToCurrentPoint,
        c._ptr_enterEventMode,
        c._ptr_terminateSimulation,
    )

    if terminateOnFailure!(c, integrator, "stepCompleted(...)")
        return nothing
    end

    if isTrue(c.terminateSimulation)
        @error "stepCompleted(...): FMU requested termination!"
    end

    @debug "stepCompleted(t=$(t), ...) -> enterEventMode=$(c.enterEventMode), terminateSimulation=$(c.terminateSimulation)"

    if isTrue(c.enterEventMode)
        affectFMU!(c, integrator, -1, inputFunction)
    else
        if !isnothing(inputFunction)
            u = eval!(inputFunction, c, x, t)
            u_refs = inputFunction.vrs
            fmi3SetFloat64(c, u_refs, u) # [ToDo] other input types
        end
    end
end

function affectFMU!(c::FMU2Component, integrator, idx, inputFunction)

    if terminateOnFailure!(c, integrator, "affectFMU!(...)")
        return nothing
    end

    t = integrator.t

    @debug "affectFMU!(t=$(t), ...) -> ..."

    c.solution.evals_affect += 1

    # there are fx-evaluations before the event is handled, reset the FMU state to the current integrator step
    f_set(c, integrator.u, t, inputFunction; force = true)

    fmi2EnterEventMode(c)

    # Event found - handle it
    handleEvents(c)

    left_x = nothing
    right_x = nothing

    if isTrue(c.eventInfo.valuesOfContinuousStatesChanged)
        # copy, so the recorded states are not mutated by the integrator afterwards
        left_x = copy(integrator.u)
        right_x = getContinuousStates(c)
        @debug "affectFMU!(...): Handled event at t=$(integrator.t), new state is $(right_x)"
        integrator.u .= right_x

        derivative_discontinuity!(integrator, true)
    else
        derivative_discontinuity!(integrator, false)
        @debug "affectFMU!(...): Handled event at t=$(integrator.t), no new state."
    end

    if isTrue(c.eventInfo.nominalsOfContinuousStatesChanged)
        x_nom = getNominalsOfContinuousStates(c)
    end

    ignore_derivatives() do
        recordEvents!(c, integrator, idx, left_x, right_x)
    end

    #fmi2EnterContinuousTimeMode(c)
end
function affectFMU!(c::FMU3Instance, integrator, idx, inputFunction)

    if terminateOnFailure!(c, integrator, "affectFMU!(...)")
        return nothing
    end

    t = integrator.t

    @debug "affectFMU!(t=$(t), ...) -> ..."

    # there are fx-evaluations before the event is handled, reset the FMU state to the current integrator step
    f_set(c, integrator.u, t, inputFunction; force = true)

    # update the event flags (`stepEvent`, `stateEvent`, `timeEvent`, `rootsFound`) passed to the FMU
    setEventFlags!(c, idx)

    fmi3EnterEventMode(
        c,
        c.stepEvent,
        c.stateEvent,
        c.rootsFound,
        Csize_t(c.fmu.modelDescription.numberOfEventIndicators),
        c.timeEvent,
    ) # [todo] this is actually not an inplace operation!

    # Event found - handle it
    handleEvents(c)

    left_x = nothing
    right_x = nothing

    if c.valuesOfContinuousStatesChanged == fmi3True
        # copy, so the recorded states are not mutated by the integrator afterwards
        left_x = copy(integrator.u)
        right_x = getContinuousStates(c)
        @debug "affectFMU!(...): Handled event at t=$(integrator.t), new state is $(right_x)"
        integrator.u .= right_x

        derivative_discontinuity!(integrator, true)
        #set_proposed_dt!(integrator, 1e-10)
    else
        derivative_discontinuity!(integrator, false)
        @debug "affectFMU!(...): Handled event at t=$(integrator.t), no new state."
    end

    if c.nominalsOfContinuousStatesChanged == fmi3True
        x_nom = getNominalsOfContinuousStates(c)
    end

    ignore_derivatives() do
        recordEvents!(c, integrator, idx, left_x, right_x)
    end

    #fmi3EnterContinuousTimeMode(c)
end

# sets the event flags (`stepEvent`, `stateEvent`, `timeEvent`, `rootsFound`) on the instance,
# these are passed to the FMU via `fmi3EnterEventMode`
# scalar `idx`: -1 step event, 0 time event, >=1 state event with indicator `idx` (crossing direction unknown)
function setEventFlags!(c::FMU3Instance, idx::Integer)
    c.stepEvent = (idx == -1 ? fmi3True : fmi3False)
    c.timeEvent = (idx == 0 ? fmi3True : fmi3False)
    c.stateEvent = (idx >= 1 ? fmi3True : fmi3False)
    fill!(c.rootsFound, fmi3Int32(0))
    if 1 <= idx <= length(c.rootsFound)
        c.rootsFound[idx] = fmi3Int32(1)
    end
    return nothing
end
# vector `idxs` (state events via `VectorContinuousCallback`): `idxs[i] ∈ (0, +1, -1)` matches the
# `rootsFound` semantics (no root / rising / falling) for event indicator `i`
function setEventFlags!(c::FMU3Instance, idxs::AbstractVector{<:Integer})
    c.stepEvent = fmi3False
    c.timeEvent = fmi3False
    c.stateEvent = (any(!iszero, idxs) ? fmi3True : fmi3False)
    for i = 1:length(c.rootsFound)
        c.rootsFound[i] = (i <= length(idxs) ? fmi3Int32(idxs[i]) : fmi3Int32(0))
    end
    return nothing
end

# records the event(s) handled by `affectFMU!` in the solution object
# scalar `idx`: -1 no event, 0 time event, >=1 state event with indicator `idx`
function recordEvents!(c::FMUInstance, integrator, idx::Integer, left_x, right_x)
    if idx != -1
        e = FMUEvent(integrator.t, UInt64(idx), left_x, right_x)
        push!(c.solution.events, e)
    end
    return nothing
end
# vector `idxs` (state events via `VectorContinuousCallback`): `idxs[i]` is `0` if event
# indicator `i` did not trigger, `+1` for an upcrossing and `-1` for a downcrossing,
# multiple indicators may trigger simultaneously
function recordEvents!(
    c::FMUInstance,
    integrator,
    idxs::AbstractVector{<:Integer},
    left_x,
    right_x,
)
    for idx = 1:length(idxs)
        if idxs[idx] != 0
            e = FMUEvent(integrator.t, UInt64(idx), left_x, right_x)
            push!(c.solution.events, e)
        end
    end
    return nothing
end


# Handles events and returns the values and nominals of the changed continuous states.
function handleEvents(c::FMU2Component)

    @assert isEventMode(c) "handleEvents(...): Must be in event mode!"

    # invalidate all cached jacobians/gradients 
    invalidate!(c.∂ẋ_∂x)
    invalidate!(c.∂ẋ_∂u)
    invalidate!(c.∂ẋ_∂p)
    invalidate!(c.∂y_∂x)
    invalidate!(c.∂y_∂u)
    invalidate!(c.∂y_∂p)
    invalidate!(c.∂e_∂x)
    invalidate!(c.∂e_∂u)
    invalidate!(c.∂e_∂p)
    invalidate!(c.∂ẋ_∂t)
    invalidate!(c.∂y_∂t)
    invalidate!(c.∂e_∂t)

    #@debug "Handle Events..."

    # trigger the loop
    c.eventInfo.newDiscreteStatesNeeded = fmi2True

    valuesOfContinuousStatesChanged = fmi2False
    nominalsOfContinuousStatesChanged = fmi2False
    nextEventTimeDefined = fmi2False
    nextEventTime = 0.0

    numCalls = 0
    while c.eventInfo.newDiscreteStatesNeeded == fmi2True
        numCalls += 1
        fmi2NewDiscreteStates!(c, c.eventInfo)

        if c.eventInfo.valuesOfContinuousStatesChanged == fmi2True
            valuesOfContinuousStatesChanged = fmi2True
        end

        if c.eventInfo.nominalsOfContinuousStatesChanged == fmi2True
            nominalsOfContinuousStatesChanged = fmi2True
        end

        if c.eventInfo.nextEventTimeDefined == fmi2True
            nextEventTimeDefined = fmi2True
            nextEventTime = c.eventInfo.nextEventTime
        end

        if c.eventInfo.terminateSimulation == fmi2True
            @error "handleEvents(...): FMU throws `terminateSimulation`!"
        end

        @assert numCalls <= c.fmu.executionConfig.maxNewDiscreteStateCalls "handleEvents(...): `fmi2NewDiscreteStates!` exceeded $(c.fmu.executionConfig.maxNewDiscreteStateCalls) calls, this may be an error in the FMU. If not, you can change the max value for this FMU in `fmu.executionConfig.maxNewDiscreteStateCalls`."
    end

    c.eventInfo.valuesOfContinuousStatesChanged = valuesOfContinuousStatesChanged
    c.eventInfo.nominalsOfContinuousStatesChanged = nominalsOfContinuousStatesChanged
    c.eventInfo.nextEventTimeDefined = nextEventTimeDefined
    c.eventInfo.nextEventTime = nextEventTime

    @debug "handleEvents(...) -> valuesOfContinuousStatesChanged=$(c.eventInfo.valuesOfContinuousStatesChanged), nextEventTimeDefined=$(c.eventInfo.nextEventTimeDefined), nextEventTime=$(c.eventInfo.nextEventTime)"

    @assert fmi2EnterContinuousTimeMode(c) == fmi2StatusOK "FMU is not in state continuous time after event handling."

    return nothing
end
function handleEvents(c::FMU3Instance)

    @assert isEventMode(c) "handleEvents(...): Must be in event mode!"

    # invalidate all cached jacobians/gradients 
    invalidate!(c.∂ẋ_∂x)
    invalidate!(c.∂ẋ_∂u)
    invalidate!(c.∂ẋ_∂p)
    invalidate!(c.∂y_∂x)
    invalidate!(c.∂y_∂u)
    invalidate!(c.∂y_∂p)
    invalidate!(c.∂e_∂x)
    invalidate!(c.∂e_∂u)
    invalidate!(c.∂e_∂p)
    invalidate!(c.∂ẋ_∂t)
    invalidate!(c.∂y_∂t)
    invalidate!(c.∂e_∂t)

    #@debug "Handle Events..."

    # trigger the loop
    c.discreteStatesNeedUpdate = fmi3True

    numCalls = 0
    while isTrue(c.discreteStatesNeedUpdate)
        numCalls += 1
        fmi3UpdateDiscreteStates(
            c,
            c._ptr_discreteStatesNeedUpdate,
            c._ptr_terminateSimulation,
            c._ptr_nominalsOfContinuousStatesChanged,
            c._ptr_valuesOfContinuousStatesChanged,
            c._ptr_nextEventTimeDefined,
            c._ptr_nextEventTime,
        )

        if isTrue(c.terminateSimulation)
            @error "handleEvents(...): FMU throws `terminateSimulation`!"
        end

        @assert numCalls <= c.fmu.executionConfig.maxNewDiscreteStateCalls "handleEvents(...): Exceeded $(c.fmu.executionConfig.maxNewDiscreteStateCalls) calls, this may be an error in the FMU. If not, you can change the max value for this FMU in `fmu.executionConfig.maxNewDiscreteStateCalls`."
    end

    @debug "handleEvents(...) -> valuesOfContinuousStatesChanged=$(c.valuesOfContinuousStatesChanged), nextEventTimeDefined=$(c.nextEventTimeDefined), nextEventTime=$(c.nextEventTime)"

    @assert isStatusOK(c, fmi3EnterContinuousTimeMode(c)) "FMU is not in state continuous time after event handling."

    return nothing
end
