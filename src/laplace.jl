# Laplace approximation for count observation models: the pseudo-observations are chosen at
# the posterior mode of the latent function under the current kernel. The notation follows
# Rasmussen & Williams (2006), sections 3.4 and 5.5.1, with the latent function `g` being
# the Gaussian process plus white noise, so that its covariance is `C = K + noise * I`.
#
# The same computations appear in other packages, which may be easier to reason from:
# - The mode finder and the evidence are Rasmussen & Williams' algorithm 3.1, as in
#   `LaplaceApproximation` of ApproximateGPs.jl. Here the Newton step also has step halving,
#   a floor on the curvature and jitter on `C`, and a failed factorisation gives a log
#   density of `-Inf` instead of an error.
# - Each Newton step is a penalised iteratively reweighted least squares (PIRLS) update for
#   a Poisson regression with a log link, as MixedModels.jl uses for generalised linear
#   mixed models, with the Gaussian process prior as the penalty.
# - The gradient is the one of Kristensen et al. (2016), "TMB: Automatic Differentiation and
#   Laplace Approximation", section 4.1, written in closed form, which is possible because
#   `W` is diagonal.
# ApproximateGPs.jl is not a dependency because its Newton step is undamped, it does not
# accept counts that are not integers, and it has no gradient for likelihood parameters.
# The reason to accept non-integers here is that some nowcasts of counts might themselves not
# be integer values. The poisson "loss" function can deal with these cleanly, hence we don't
# want to be 100% strict on only allowing counts.

# Largest number of Newton steps in the mode finder.
const LAPLACE_MAX_STEPS = 100
# Largest number of step halvings in each Newton step.
const LAPLACE_MAX_HALVINGS = 30
# The mode finder stops when a step changes no log-intensity by more than this.
const LAPLACE_STEP_TOL = 1.0e-8
# The mode finder also stops when a step improves the objective by less than this, relative
# to the size of the objective, which is the level of rounding error. A step may decrease
# the objective by as much.
const LAPLACE_OBJECTIVE_TOL = 1.0e-13
# Multiples of the typical variance that are added to the diagonal of the latent covariance,
# in turn, until the factorisations succeed. The first is always enough unless rounding
# error makes the kernel matrix indefinite.
const LAPLACE_JITTERS = (0.0, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0)
# Key of the last Laplace solve in task-local storage.
const LAPLACE_CACHE_KEY = :NowcastAutoGP_laplace_solve

"""
    PoissonLaplace(c0, c1)
    PoissonLaplace(values)

`Gen` distribution used as the `AutoGP` observation model for
`PoissonObservation(inference = :laplace)`. It scores a vector of counts `y` given the
noise-free kernel matrix `K` and the white noise variance `noise` by the Laplace
approximation to the evidence of the model

    y[t] ~ Poisson(exp(c0 + c1 * g[t])),    g ~ N(0, K + noise * I)

that is

    log p(y | ĝ) - ĝ' * inv(C) * ĝ / 2 - logdet(I + sqrt(W) * C * sqrt(W)) / 2

where `C = K + noise * I`, `ĝ` is the posterior mode of `g` and `W` is the negative
second derivative of the Poisson log likelihood at the mode, a diagonal matrix.

The mode is found by Newton's method with step halving, which is a convex problem. If the
mode finder has not converged after $(LAPLACE_MAX_STEPS) steps, the value at its last
iterate is used, which is the best one found. The log density is finite for finite inputs
and does not throw.

The gradient includes the dependence of the mode on `K` and `noise`. `Gen` evaluates the log
density and its gradient several times on identical inputs, so the last solve is kept in
task-local storage and reused.

The second constructor sets `c0` and `c1` from `values` in the same way as
[`PoissonFixedSites`](@ref).
"""
struct PoissonLaplace <: PoissonObservationDistribution
    c0::Float64
    c1::Float64
end

PoissonLaplace(values::AbstractVector{<:Real}) = PoissonLaplace(_link_constants(values)...)

# Poisson log likelihood of counts `y` given the latent values `g`, minus its largest
# possible value, which is attained when every count is its own Poisson mean. This is minus
# half the deviance. Written so that large counts do not lose precision to cancellation.
# Counts need not be integers, since nowcast estimates are not.
function _log_likelihood_ratio(d::PoissonLaplace, y::Vector{Float64}, g::Vector{Float64})
    ll = 0.0
    for i in eachindex(y, g)
        eta = d.c0 + d.c1 * g[i]
        mu = exp(eta)
        if y[i] == 0
            ll -= mu
        elseif abs(mu - y[i]) < y[i] / 2
            ll += y[i] * log1pmx((mu - y[i]) / y[i])
        else
            ll += y[i] * (eta - log(y[i])) + y[i] - mu
        end
    end
    return ll
end

# Largest possible value of the Poisson log likelihood of counts `y`.
function _saturated_log_likelihood(::PoissonLaplace, y::Vector{Float64})
    return sum(v -> xlogy(v, v) - v - loggamma(v + 1), y)
end

# First derivative, negative second derivative and third derivative of the Poisson log
# likelihood with respect to each latent value.
function _likelihood_derivatives(d::PoissonLaplace, y::Vector{Float64}, g::Vector{Float64})
    mu = exp.(d.c0 .+ d.c1 .* g)
    return d.c1 .* (y .- mu), d.c1^2 .* mu, -d.c1^3 .* mu
end

# Latent values at which each count is its own Poisson mean, up to the offset that makes
# zeros finite. The mode finder takes its first step from here.
function _saturated_latent(d::PoissonLaplace, y::Vector{Float64})
    return (log.(y .+ SITE_OFFSET) .- d.c0) ./ d.c1
end

"""
    LaplaceSolve

Result of the Laplace mode finder for one set of inputs.

# Fields
- `y`, `K`, `noise`: The inputs, which identify the solve.
- `C`: Covariance matrix of the latent values, `K + noise * I` plus any jitter that was
  needed.
- `a`: `inv(C) * g`.
- `g`: Latent values at the mode.
- `grad`, `third`: First and third derivatives of the log likelihood at the mode.
- `sqrtW`: Square root of the negative second derivative of the log likelihood at the mode.
- `F`: Cholesky factorisation of `I + sqrt(W) * C * sqrt(W)`.
- `logevidence`: Laplace approximation to the log evidence.
- `converged`: Whether the mode finder converged.
- `steps`: Number of Newton steps taken.
"""
struct LaplaceSolve
    y::Vector{Float64}
    K::Matrix{Float64}
    noise::Float64
    C::Matrix{Float64}
    a::Vector{Float64}
    g::Vector{Float64}
    grad::Vector{Float64}
    third::Vector{Float64}
    sqrtW::Vector{Float64}
    F::Cholesky{Float64, Matrix{Float64}}
    logevidence::Float64
    converged::Bool
    steps::Int
end

# Square root of the negative second derivatives `W`. They are positive, and are kept above
# the smallest positive number so that the mode finder can divide by them.
_sqrt_curvature(W::Vector{Float64}) = sqrt.(max.(W, floatmin(Float64)))

# Cholesky factorisation of `I + sqrt(W) * C * sqrt(W)`, or `nothing` if it fails.
function _laplace_factor(C::Matrix{Float64}, sqrtW::Vector{Float64})
    B = sqrtW .* C .* sqrtW'
    for i in axes(B, 1)
        B[i, i] += 1
    end
    F = cholesky!(Symmetric(B, :L); check = false)
    return issuccess(F) ? F : nothing
end

# The Newton iterate in terms of `a = inv(C) * g`, which is `inv(I + W * C) * b`. Written
# without inverting `C`, and without subtracting nearly equal numbers when `C` is large.
_newton_iterate(F, sqrtW, b) = sqrtW .* (F \ (b ./ sqrtW))

# The objective of the mode finder: log likelihood plus log prior density of the latent
# values, up to a constant. Not finite values are reported as `-Inf`.
function _laplace_objective(d, y, a, g)
    psi = _log_likelihood_ratio(d, y, g) - dot(a, g) / 2
    return isfinite(psi) ? psi : -Inf
end

# Newton's method with step halving for the posterior mode of the latent values with
# covariance `C`. Returns `nothing` if a factorisation fails.
function _laplace_newton(d, y::Vector{Float64}, K, noise, C::Matrix{Float64}, max_steps)
    n = length(y)
    # Start from the better of the prior mean and one Newton step from the saturated fit.
    a = zeros(n)
    g = zeros(n)
    psi = _laplace_objective(d, y, a, g)
    g_start = _saturated_latent(d, y)
    grad, W, third = _likelihood_derivatives(d, y, g_start)
    sqrtW = _sqrt_curvature(W)
    F = _laplace_factor(C, sqrtW)
    isnothing(F) && return nothing
    a_start = _newton_iterate(F, sqrtW, W .* g_start .+ grad)
    g_start = C * a_start
    psi_start = _laplace_objective(d, y, a_start, g_start)
    if psi_start > psi
        a, g, psi = a_start, g_start, psi_start
    end

    converged = false
    steps = 0
    while true
        grad, W, third = _likelihood_derivatives(d, y, g)
        sqrtW = _sqrt_curvature(W)
        F = _laplace_factor(C, sqrtW)
        isnothing(F) && return nothing
        (converged || steps >= max_steps) && break
        steps += 1
        da = _newton_iterate(F, sqrtW, W .* g .+ grad) .- a
        dg = C * da
        # Halve the step until the objective does not decrease by more than rounding error.
        # If no step achieves that, the current iterate is taken as the mode.
        slack = LAPLACE_OBJECTIVE_TOL * (1 + abs(psi))
        step = 1.0
        converged = true
        for _ in 1:LAPLACE_MAX_HALVINGS
            a_new = a .+ step .* da
            g_new = g .+ step .* dg
            psi_new = _laplace_objective(d, y, a_new, g_new)
            if psi_new >= psi - slack
                converged = psi_new - psi <= slack ||
                    step * abs(d.c1) * maximum(abs, dg) < LAPLACE_STEP_TOL
                a, g, psi = a_new, g_new, psi_new
                break
            end
            step /= 2
        end
    end
    logevidence = psi + _saturated_log_likelihood(d, y) - sum(log, diag(F.L))
    isfinite(logevidence) || return nothing
    return LaplaceSolve(
        y, K, noise, C, a, g, grad, third, sqrtW, F, logevidence, converged, steps
    )
end

"""
    _laplace_solve(d, y, K, noise; max_steps = LAPLACE_MAX_STEPS)

Find the posterior mode of the latent values for counts `y`, noise-free kernel matrix `K`
and white noise variance `noise`, and return a [`LaplaceSolve`](@ref). The mode finder
takes at most `max_steps` Newton steps and returns its last iterate if it has not
converged by then.

Returns `nothing` if the inputs are not finite, and otherwise only if no amount of jitter
makes the kernel matrix positive definite, which does not happen for a kernel matrix that
is positive semi-definite up to rounding error.
"""
function _laplace_solve(
        d::PoissonLaplace, y::AbstractVector{<:Real}, K::AbstractMatrix{<:Real}, noise::Real;
        max_steps::Int = LAPLACE_MAX_STEPS
    )
    # Copies, so that the solve still identifies its inputs if the caller changes them.
    y = Vector{Float64}(y)
    K = Matrix{Float64}(K)
    noise = Float64(noise)
    (isfinite(noise) && all(isfinite, K)) || return nothing
    C = K + noise * I
    C = (C + C') / 2
    scale = max(tr(C) / length(y), floatmin(Float64))
    jitter_added = 0.0
    for jitter in LAPLACE_JITTERS
        for i in axes(C, 1)
            C[i, i] += jitter * scale - jitter_added
        end
        jitter_added = jitter * scale
        solve = _laplace_newton(d, y, K, noise, C, max_steps)
        isnothing(solve) || return solve
    end
    return nothing
end

# The Laplace solve for these inputs, from task-local storage if it is the last one made by
# this task.
function _cached_laplace_solve(d::PoissonLaplace, y, K, noise)
    cached = get(task_local_storage(), LAPLACE_CACHE_KEY, nothing)
    if !isnothing(cached)
        (cached_d, solve) = cached::Tuple{PoissonLaplace, LaplaceSolve}
        if cached_d == d && solve.noise == noise && solve.y == y && solve.K == K
            return solve
        end
    end
    solve = _laplace_solve(d, y, K, noise)
    isnothing(solve) || task_local_storage(LAPLACE_CACHE_KEY, (d, solve))
    return solve
end

# Gradient of the Laplace log evidence with respect to the latent covariance matrix `C`,
# treating all its entries as independent.
function _laplace_evidence_gradient(solve::LaplaceSolve)
    (; C, a, grad, third, sqrtW, F) = solve
    # `R = inv(C + inv(W))`.
    A = F.L \ Diagonal(sqrtW)
    R = A' * A
    # Explicit dependence of the evidence on `C`, at a fixed mode.
    G = (a * a' - R) / 2
    # Dependence through the mode. The evidence depends on the mode only through `W`,
    # since the mode maximises the other terms. `s[i]` is the derivative of the evidence
    # with respect to the latent value `i` and `(I - C * R) * dC * grad` is the derivative
    # of the mode.
    AC = A * C
    posterior_var = [C[i, i] - sum(abs2, view(AC, :, i)) for i in axes(C, 1)]
    s = posterior_var .* third ./ 2
    u = s .- R * (C * s)
    G .+= (u * grad' + grad * u') / 2
    return G
end

function Gen.logpdf(
        d::PoissonLaplace, y::AbstractVector{<:Real}, K::AbstractMatrix{<:Real},
        noise::Real
    )
    isempty(y) && return 0.0
    _valid_counts(y) || return -Inf
    solve = _cached_laplace_solve(d, y, K, noise)
    return isnothing(solve) ? -Inf : solve.logevidence
end

function Gen.logpdf_grad(
        d::PoissonLaplace, y::AbstractVector{<:Real}, K::AbstractMatrix{<:Real},
        noise::Real
    )
    n = length(y)
    n == 0 && return (nothing, zeros(0, 0), 0.0)
    solve = _valid_counts(y) ? _cached_laplace_solve(d, y, K, noise) : nothing
    isnothing(solve) && return (nothing, zeros(n, n), 0.0)
    dK = _laplace_evidence_gradient(solve)
    all(isfinite, dK) || return (nothing, zeros(n, n), 0.0)
    return (nothing, dK, tr(dK))
end

Gen.random(d::PoissonLaplace, K::AbstractMatrix{<:Real}, noise::Real) =
    _random_counts(d, K, noise)
(d::PoissonLaplace)(K, noise) = Gen.random(d, K, noise)
Gen.has_output_grad(::PoissonLaplace) = false
Gen.has_argument_grads(::PoissonLaplace) = (true, true)

# Mean and covariance of the Gaussian process plus white noise at `ts_pred`, given counts
# `y` at `ts`, from the Gaussian approximation to the posterior of the latent values at
# their mode.
function _latent_conditional(
        d::PoissonLaplace, kernel, noise::Real, ts::Vector{Float64},
        y::Vector{Float64}, ts_pred::Vector{Float64}
    )
    n = length(ts)
    K = eval_cov(kernel, vcat(ts, ts_pred))
    K12 = K[1:n, (n + 1):end]
    K22 = K[(n + 1):end, (n + 1):end]
    solve = _laplace_solve(d, y, K[1:n, 1:n], noise)
    isnothing(solve) &&
        error("the kernel matrix of a particle is not finite, so it cannot be used to predict")
    mu = K12' * solve.a
    V = solve.F.L \ (solve.sqrtW .* K12)
    Sigma = K22 - V' * V
    Sigma = (Sigma + Sigma') / 2 + noise * I
    return mu, Sigma
end
