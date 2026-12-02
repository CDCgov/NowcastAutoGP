@testsnippet LaplaceHelpers begin
    using LinearAlgebra
    using Random
    using AutoGP
    using NowcastAutoGP: PoissonLaplace, PoissonFixedSites, _laplace_solve
    Gen = NowcastAutoGP.Gen
    Distributions = AutoGP.Distributions

    # Log of the joint density of counts `y` and latent values `g` with covariance `C`,
    # written independently of the package code.
    function log_joint(d, y, g, C)
        ll = sum(
            Distributions.logpdf(Distributions.Poisson(exp(d.c0 + d.c1 * gi)), yi)
                for (yi, gi) in zip(y, g)
        )
        return ll + Distributions.logpdf(Distributions.MvNormal(zeros(length(g)), C), g)
    end

    # Central finite difference of `f` at `x` with step `h`.
    central_difference(f, x, h) = (f(x + h) - f(x - h)) / (2h)

    laplace_ts = collect(range(0, 1, length = 24))
    laplace_counts = Float64[
        0, 0, 1, 0, 2, 3, 7, 12, 9, 15, 6, 4, 1, 0, 0, 0, 1, 0, 2, 5, 8, 3, 1, 0,
    ]
end

@testitem "PoissonObservation inference option" begin
    using NowcastAutoGP: PoissonFixedSites, PoissonLaplace, _observation_distribution

    @test PoissonObservation().inference == :fixed_sites
    @test PoissonObservation(inference = :laplace).inference == :laplace
    @test_throws ArgumentError PoissonObservation(inference = :exact)

    # Both approximations use the same link constants, so their latent scales agree.
    y = [0, 2, 5, 40, 7]
    fixed = _observation_distribution(PoissonObservation(), y)
    laplace = _observation_distribution(PoissonObservation(inference = :laplace), y)
    @test fixed isa PoissonFixedSites
    @test laplace isa PoissonLaplace
    @test (laplace.c0, laplace.c1) == (fixed.c0, fixed.c1)
end

@testitem "Poisson log likelihood and its derivatives" setup = [LaplaceHelpers] begin
    using NowcastAutoGP: _likelihood_derivatives, _log_likelihood_ratio,
        _saturated_log_likelihood

    d = PoissonLaplace(0.7, 1.9)
    y = Float64[0, 1, 3, 40, 1.0e6, 0, 250]
    # Latent values near and far from the counts, on both sides.
    for g in ([-0.5, 0.1, 0.2, 1.6, 6.9, -3.0, 2.5], fill(0.3, 7), fill(-20.0, 7))
        log_likelihood = _log_likelihood_ratio(d, y, g) + _saturated_log_likelihood(d, y)
        expected = sum(
            Distributions.logpdf(Distributions.Poisson(exp(d.c0 + d.c1 * gi)), yi)
                for (yi, gi) in zip(y, g)
        )
        @test isapprox(log_likelihood, expected; rtol = 1.0e-10)
    end

    # Derivatives against finite differences, one latent value at a time.
    y = Float64[0, 1, 3, 40, 2.5]
    g = [-0.4, 0.1, 0.3, 1.5, 0.2]
    grad, W, third = _likelihood_derivatives(d, y, g)
    @test all(>(0), W)
    for i in eachindex(g)
        shifted(x) = [j == i ? x : g[j] for j in eachindex(g)]
        log_likelihood(x) = _log_likelihood_ratio(d, y, shifted(x))
        @test isapprox(
            grad[i], central_difference(log_likelihood, g[i], 1.0e-5); rtol = 1.0e-6
        )
        first_derivative(x) = _likelihood_derivatives(d, y, shifted(x))[1][i]
        second_derivative(x) = -_likelihood_derivatives(d, y, shifted(x))[2][i]
        @test isapprox(
            -W[i], central_difference(first_derivative, g[i], 1.0e-5); rtol = 1.0e-6
        )
        @test isapprox(
            third[i], central_difference(second_derivative, g[i], 1.0e-5); rtol = 1.0e-6
        )
    end
end

@testitem "Laplace mode" setup = [LaplaceHelpers] begin
    using NowcastAutoGP: _likelihood_derivatives

    K = [0.7 * exp(-abs(a - b) / 0.3) for a in laplace_ts, b in laplace_ts]
    noise = 0.05
    C = K + noise * I
    d = PoissonLaplace(laplace_counts)
    solve = _laplace_solve(d, laplace_counts, K, noise)

    @test solve.converged
    @test solve.steps < 10
    # The mode is a stationary point of the log joint density.
    @test isapprox(solve.g, C * solve.a; rtol = 1.0e-10)
    @test isapprox(solve.grad, solve.a; atol = 1.0e-8)
    @test solve.grad == _likelihood_derivatives(d, laplace_counts, solve.g)[1]
    # No other point nearby has a higher log joint density.
    Random.seed!(3)
    at_mode = log_joint(d, laplace_counts, solve.g, C)
    @test all(
        log_joint(d, laplace_counts, solve.g .+ 1.0e-3 .* randn(length(solve.g)), C) < at_mode
            for _ in 1:50
    )
    # The evidence is the log joint density at the mode times the Gaussian volume there.
    W = solve.sqrtW .^ 2
    expected = at_mode + length(W) * log(2pi) / 2 - logdet(inv(C) + Diagonal(W)) / 2
    @test isapprox(solve.logevidence, expected; rtol = 1.0e-10)
    @test Gen.logpdf(d, laplace_counts, K, noise) == solve.logevidence

    # The result does not depend on the order of the data.
    perm = randperm(length(laplace_counts))
    @test isapprox(
        Gen.logpdf(d, laplace_counts[perm], K[perm, perm], noise), solve.logevidence;
        rtol = 1.0e-10
    )
end

@testitem "Laplace evidence against quadrature" setup = [LaplaceHelpers] begin
    # Exact evidence for one count by quadrature over its latent value.
    function evidence_1d(d, y, c)
        gs = range(-12 * sqrt(c), 12 * sqrt(c), length = 20_001)
        return log(step(gs) * sum(exp(log_joint(d, [y], [g], fill(c, 1, 1))) for g in gs))
    end
    # Exact evidence for two counts by quadrature over both latent values.
    function evidence_2d(d, y, C)
        s1, s2 = sqrt(C[1, 1]), sqrt(C[2, 2])
        g1s = range(-9 * s1, 9 * s1, length = 601)
        g2s = range(-9 * s2, 9 * s2, length = 601)
        total = sum(exp(log_joint(d, y, [g1, g2], C)) for g1 in g1s, g2 in g2s)
        return log(step(g1s) * step(g2s) * total)
    end

    K1 = fill(0.8, 1, 1)
    noise = 0.1
    # (count, c0, tolerance): the approximation is closest for large counts.
    for (y, c0, tol) in (
            (0.0, 0.0, 0.05), (1.0, 0.0, 0.05), (3.0, 1.0, 0.05), (50.0, 4.0, 0.005),
            (500.0, 6.0, 0.001),
        )
        d = PoissonLaplace(c0, 1.3)
        @test isapprox(Gen.logpdf(d, [y], K1, noise), evidence_1d(d, y, 0.9); atol = tol)
    end

    K2 = [0.8 0.5; 0.5 0.6]
    for (y, c0, tol) in (
            ([0.0, 0.0], -0.5, 0.05), ([0.0, 2.0], 0.0, 0.05), ([4.0, 1.0], 0.5, 0.05),
            ([300.0, 420.0], 6.0, 0.001),
        )
        d = PoissonLaplace(c0, 1.3)
        @test isapprox(
            Gen.logpdf(d, y, K2, noise), evidence_2d(d, y, K2 + noise * I); atol = tol
        )
    end
end

@testitem "Laplace evidence against importance sampling" setup = [LaplaceHelpers] begin
    # Evidence by importance sampling from the Gaussian approximation at the mode with
    # its covariance inflated, and the standard error of the estimate.
    function evidence_is(d, y, K, noise, n_samples)
        C = K + noise * I
        solve = _laplace_solve(d, y, K, noise)
        Sigma = Symmetric(1.2 .* inv(inv(C) + Diagonal(solve.sqrtW .^ 2)))
        proposal = Distributions.MvNormal(solve.g, Sigma)
        gs = rand(proposal, n_samples)
        logw = [
            log_joint(d, y, gs[:, i], C) - Distributions.logpdf(proposal, gs[:, i])
                for i in 1:n_samples
        ]
        w = exp.(logw .- maximum(logw))
        mean_w = sum(w) / n_samples
        se = sqrt(sum(abs2, w .- mean_w) / (n_samples - 1) / n_samples) / mean_w
        return log(mean_w) + maximum(logw), se
    end

    Random.seed!(88)
    n = 16
    ts = collect(range(0, 1, length = n))
    K = [0.5 * exp(-abs2(a - b) / (2 * 0.2^2)) for a in ts, b in ts]
    noise = 0.02
    # (counts, tolerance): low counts with zeros, and counts in the hundreds.
    low = Float64[0, 0, 1, 0, 2, 4, 3, 6, 5, 2, 1, 0, 0, 1, 0, 0]
    high = Float64[310, 342, 389, 455, 520, 588, 640, 702, 731, 690, 655, 580, 512, 470, 398, 351]
    for (y, tol) in ((low, 0.2), (high, 0.02))
        d = PoissonLaplace(y)
        estimate, se = evidence_is(d, y, K, noise, 50_000)
        @test se < 0.01
        @test isapprox(Gen.logpdf(d, y, K, noise), estimate; atol = tol)
    end
end

@testitem "Laplace gradient for every kernel type" setup = [LaplaceHelpers] begin
    GP = AutoGP.GP

    # Each kernel as a function of its parameters. Constant and Linear kernels give
    # rank-deficient kernel matrices.
    smooth(p) = GP.GammaExponential(p[1], p[2], p[3])
    kernels = [
        "Constant" => (p -> GP.Constant(p[1]), [0.6]),
        "Linear" => (p -> GP.Linear(p[1], p[2], p[3]), [0.3, 0.4, 0.8]),
        "SquaredExponential" => (p -> GP.SquaredExponential(p[1], p[2]), [0.2, 0.7]),
        "GammaExponential" => (smooth, [0.3, 1.4, 0.8]),
        "Periodic" => (p -> GP.Periodic(p[1], p[2], p[3]), [0.5, 0.25, 0.4]),
        "RandomWalk" => (p -> RandomWalk(p[1]), [0.9]),
        "IntegratedBrownianMotion" => (p -> IntegratedBrownianMotion(p[1]), [1.5]),
        "Plus" => (p -> GP.Plus(GP.Constant(p[1]), smooth(p[2:4])), [0.6, 0.3, 1.4, 0.8]),
        "Times" => (
            p -> GP.Times(GP.Linear(p[1], p[2], p[3]), GP.Periodic(p[4], p[5], p[6])),
            [0.3, 0.4, 0.8, 0.5, 0.25, 0.4],
        ),
        "ChangePoint" => (
            p -> GP.ChangePoint(GP.Constant(p[1]), smooth(p[2:4]), p[5], p[6]),
            [0.6, 0.3, 1.4, 0.8, 0.45, 0.05],
        ),
        "ChangePoint of ChangePoint" => (
            p -> GP.ChangePoint(
                GP.Linear(p[1], p[2], p[3]),
                GP.ChangePoint(GP.Periodic(p[4], p[5], p[6]), GP.Constant(p[7]), 0.7, 0.02),
                p[8], 0.1
            ),
            [0.3, 0.4, 0.8, 0.5, 0.25, 0.4, 0.6, 0.35],
        ),
    ]

    ts = laplace_ts
    # Relative step of the finite differences. Smaller steps lose accuracy to rounding
    # error for the rank-deficient kernel matrices.
    h = 1.0e-5
    # Low counts with zeros, counts in the hundreds and non-integer counts.
    all_counts = (laplace_counts, 300 .+ 20 .* laplace_counts, laplace_counts .+ 0.37)
    # A typical noise level, and one small enough to leave the kernel matrix rank-deficient.
    for (name, (build, p)) in kernels, y in all_counts, noise in (0.05, 1.0e-5)
        d = PoissonLaplace(y)
        K = GP.eval_cov(build(p), ts)
        solve = _laplace_solve(d, y, K, noise)
        @test solve.converged
        (dy, dK, dnoise) = Gen.logpdf_grad(d, y, K, noise)
        @test isnothing(dy)
        @test dK ≈ dK'

        fd_noise = central_difference(x -> Gen.logpdf(d, y, K, x), noise, h * noise)
        @test isapprox(dnoise, fd_noise; rtol = 1.0e-4)

        # Directions in which the kernel matrix moves when each parameter changes.
        for i in eachindex(p)
            shifted(x) = GP.eval_cov(build([j == i ? x : p[j] for j in eachindex(p)]), ts)
            direction = central_difference(shifted, p[i], h * p[i])
            fd = central_difference(x -> Gen.logpdf(d, y, shifted(x), noise), p[i], h * p[i])
            @test isapprox(sum(dK .* direction), fd; rtol = 1.0e-4, atol = 1.0e-6)
        end
    end
end

@testitem "Laplace gradient through Gen" setup = [LaplaceHelpers] begin
    # Gradient of the trace score with respect to the noise, as used by HMC, for kernels
    # drawn from the prior. `AutoGP` does not pass the gradient of the log density on to
    # the kernel parameters, whatever the observation model, so their gradients through
    # `Gen` are those of the prior alone. The gradient with respect to the kernel matrix
    # is tested directly above.
    Random.seed!(88)
    d = PoissonLaplace(laplace_counts)
    config = GPConfig(observation_model = d)
    observations = Gen.choicemap((:xs, laplace_counts))
    for _ in 1:10
        trace, = Gen.generate(AutoGP.Model.model, (laplace_ts, config), observations)
        (_, _, gradients) = Gen.choice_gradients(trace, Gen.select(:noise))
        args = Gen.get_args(trace)
        argdiffs = map(_ -> Gen.NoChange(), args)
        function score(x)
            new_trace, = Gen.update(trace, args, argdiffs, Gen.choicemap((:noise, x)))
            return Gen.get_score(new_trace)
        end
        @test isapprox(
            gradients[:noise], central_difference(score, trace[:noise], 1.0e-6);
            rtol = 1.0e-4, atol = 1.0e-6
        )
    end
end

@testitem "Laplace log density is finite for prior kernel draws" setup = [LaplaceHelpers] begin
    Random.seed!(88)
    n = 30
    ts = collect(range(0, 1, length = n))
    all_counts = [
        zeros(n),                                   # all zeros
        Float64.(rand(0:3, n)),                     # low counts
        Float64.(rand(200:900, n)),                 # high counts
        vcat(zeros(n - 2), [1.0e6, 0.0]),           # a huge count next to zeros
        5 .* rand(n),                               # non-integer counts
    ]
    distributions = PoissonLaplace.(all_counts)
    config = GPConfig()

    for _ in 1:500
        trace = Gen.simulate(AutoGP.Model.model, (ts, config))
        K = AutoGP.GP.eval_cov(Gen.get_retval(trace), ts)
        noise = AutoGP.Model.transform_param(:noise, trace[:noise], config) +
            AutoGP.Model.JITTER
        for (d, y) in zip(distributions, all_counts)
            @test isfinite(Gen.logpdf(d, y, K, noise))
            (_, dK, dnoise) = Gen.logpdf_grad(d, y, K, noise)
            @test all(isfinite, dK)
            @test isfinite(dnoise)
            @test _laplace_solve(d, y, K, noise).converged
        end
    end

    # Kernel matrices far outside the prior: huge and tiny amplitudes, exactly singular
    # and zero matrices, and one that rounding error has made indefinite.
    y, d = all_counts[2], distributions[2]
    se(amplitude, lengthscale) =
        [amplitude * exp(-abs2(a - b) / (2 * lengthscale^2)) for a in ts, b in ts]
    indefinite = se(1.0, 2.0) - 1.0e-3 * I
    extreme = (
        se(1.0e10, 0.01), se(1.0e6, 0.3), se(1.0e-12, 0.3), fill(1.0e4, n, n), zeros(n, n),
        indefinite,
    )
    for K in extreme, noise in (1.0e-5, 1.0)
        @test isfinite(Gen.logpdf(d, y, K, noise))
        (_, dK, dnoise) = Gen.logpdf_grad(d, y, K, noise)
        @test all(isfinite, dK)
        @test isfinite(dnoise)
    end

    # Inputs that are not valid have zero density and zero gradient, and do not throw.
    K = se(1.0, 0.2)
    K_nan = copy(K)
    K_nan[2, 3] = NaN
    @test Gen.logpdf(d, y, K_nan, 0.1) == -Inf
    @test Gen.logpdf_grad(d, y, K_nan, 0.1) == (nothing, zeros(n, n), 0.0)
    @test Gen.logpdf(d, y, K, Inf) == -Inf
    y_negative = copy(y)
    y_negative[1] = -1.0
    @test Gen.logpdf(d, y_negative, K, 0.1) == -Inf
    @test Gen.logpdf_grad(d, y_negative, K, 0.1) == (nothing, zeros(n, n), 0.0)

    # No observations, as at the start of sequential Monte Carlo.
    @test Gen.logpdf(d, Float64[], zeros(0, 0), 0.1) == 0.0
    @test Gen.logpdf_grad(d, Float64[], zeros(0, 0), 0.1) == (nothing, zeros(0, 0), 0.0)
    @test Gen.random(d, zeros(0, 0), 0.1) == Float64[]

    # Simulation draws counts.
    draw = Gen.random(d, K, 0.1)
    @test draw isa Vector{Float64}
    @test length(draw) == n
    @test all(x -> x >= 0 && isinteger(x), draw)
    @test Gen.has_argument_grads(d) == (true, true)
    @test !Gen.has_output_grad(d)
end

@testitem "Laplace mode finder stopped early" setup = [LaplaceHelpers] begin
    # Without convergence the last iterate is used: a finite value below the converged one,
    # which more steps improve.
    K = [3.0 * exp(-abs2(a - b) / (2 * 0.1^2)) for a in laplace_ts, b in laplace_ts]
    noise = 0.01
    y = vcat(zeros(length(laplace_ts) - 2), [1.0e6, 0.0])
    d = PoissonLaplace(y)
    converged = _laplace_solve(d, y, K, noise)
    @test converged.converged
    @test converged.steps > 3

    objective(solve) = NowcastAutoGP._laplace_objective(d, y, solve.a, solve.g)
    stopped = [_laplace_solve(d, y, K, noise; max_steps = max_steps) for max_steps in 0:3]
    for (max_steps, solve) in zip(0:3, stopped)
        @test !solve.converged
        @test solve.steps == max_steps
        @test isfinite(solve.logevidence)
        @test all(isfinite, NowcastAutoGP._laplace_evidence_gradient(solve))
    end
    @test issorted(objective.(stopped))
    @test objective(stopped[end]) < objective(converged)
end

@testitem "Laplace solves are reused within a task" setup = [LaplaceHelpers] begin
    using NowcastAutoGP: _cached_laplace_solve

    K = [0.7 * exp(-abs(a - b) / 0.3) for a in laplace_ts, b in laplace_ts]
    noise = 0.05
    y = laplace_counts
    d = PoissonLaplace(y)

    # Identical inputs reuse the solve, including for the gradient and for equal copies.
    solve = _cached_laplace_solve(d, y, K, noise)
    @test _cached_laplace_solve(d, y, K, noise) === solve
    @test _cached_laplace_solve(d, copy(y), copy(K), noise) === solve
    Gen.logpdf_grad(d, y, K, noise)
    @test _cached_laplace_solve(d, y, K, noise) === solve

    # Any change of input gives a new solve, which matches a direct one.
    other_d = PoissonLaplace(d.c0 + 0.1, d.c1)
    other_y = y .+ 1
    for (d2, y2, K2, noise2) in (
            (d, y, K, 0.06), (d, y, 1.1 .* K, noise), (d, other_y, K, noise),
            (other_d, y, K, noise),
        )
        direct = _laplace_solve(d2, y2, K2, noise2)
        @test _cached_laplace_solve(d2, y2, K2, noise2) !== solve
        @test Gen.logpdf(d2, y2, K2, noise2) == direct.logevidence
        @test Gen.logpdf(d, y, K, noise) == solve.logevidence
    end

    # The solve keeps its own copy of the inputs, so changing them afterwards is detected.
    y_changing = copy(y)
    before = Gen.logpdf(d, y_changing, K, noise)
    y_changing[1] += 5
    @test Gen.logpdf(d, y_changing, K, noise) != before
    @test Gen.logpdf(d, y_changing, K, noise) == _laplace_solve(d, y_changing, K, noise).logevidence

    # Tasks do not share solves, so concurrent evaluations cannot mix them up.
    noises = [0.01 * i for i in 1:16]
    expected = [_laplace_solve(d, y, K, x).logevidence for x in noises]
    tasks = map(noises) do x
        Threads.@spawn begin
            values = [Gen.logpdf(d, y, K, x) for _ in 1:3]
            gradient = Gen.logpdf_grad(d, y, K, x)[3]
            (values, gradient)
        end
    end
    results = fetch.(tasks)
    @test all(all(==(expected[i]), results[i][1]) for i in eachindex(noises))
    @test [r[2] for r in results] == [Gen.logpdf_grad(d, y, K, x)[3] for x in noises]
end

@testitem "Laplace predictive" setup = [LaplaceHelpers] begin
    using NowcastAutoGP: _latent_conditional, _site_conditional

    ts = laplace_ts
    ts_pred = [0.5, 1.05, 1.1, 1.2]
    noise = 0.02
    kernel = AutoGP.GP.Plus(
        AutoGP.GP.GammaExponential(0.3, 1.5, 0.8), AutoGP.GP.Periodic(0.5, 0.25, 0.4)
    )
    y = laplace_counts
    d = PoissonLaplace(y)

    # The predictive is the site-based one, with pseudo-observations taken from the mode.
    solve = _laplace_solve(d, y, AutoGP.GP.eval_cov(kernel, ts), noise)
    W = solve.sqrtW .^ 2
    z = solve.g .+ solve.grad ./ W
    mu, Sigma = _latent_conditional(d, kernel, noise, ts, y, ts_pred)
    mu_sites, Sigma_sites = _site_conditional(kernel, noise, ts, z, 1 ./ W, ts_pred)
    @test isapprox(mu, mu_sites; atol = 1.0e-8)
    @test isapprox(Sigma, Sigma_sites; atol = 1.0e-8)
    @test Sigma ≈ Sigma'

    # For counts in the hundreds the two choices of pseudo-observations agree closely.
    y_high = 300 .+ 20 .* y
    d_high = PoissonLaplace(y_high)
    d_fixed = PoissonFixedSites(y_high)
    mu_laplace, Sigma_laplace = _latent_conditional(d_high, kernel, noise, ts, y_high, ts_pred)
    mu_fixed, Sigma_fixed = _latent_conditional(d_fixed, kernel, noise, ts, y_high, ts_pred)
    @test isapprox(d_high.c1 .* mu_laplace, d_fixed.c1 .* mu_fixed; atol = 1.0e-3)
    @test isapprox(Sigma_laplace, Sigma_fixed; rtol = 1.0e-2)

    # For a run of zeros, fixed pseudo-observations hold the log-intensity near
    # `digamma(1/2)`, a rate of 0.14, whatever the length of the run. At the mode the
    # predicted rate is lower.
    n = 40
    ts_zero = collect(range(0, 1, length = n))
    y_zero = zeros(n)
    constant = AutoGP.GP.Constant(1.0)
    function rate(d)
        mu, _ = _latent_conditional(d, constant, noise, ts_zero, y_zero, [1.1])
        return exp(d.c0 + d.c1 * mu[1])
    end
    @test 0.1 < rate(PoissonFixedSites(y_zero)) < 0.2
    @test rate(PoissonLaplace(y_zero)) < 0.05
end

@testitem "Fit and forecast counts with Laplace inference" begin
    using AutoGP
    using Dates
    using Random
    Random.seed!(88)

    # Weekly counts with a seasonal rate that falls close to zero in the trough.
    dates = collect(Date(2023, 1, 7):Week(1):Date(2024, 3, 30))
    rate = exp.(1.0 .+ 1.4 .* sin.(2pi .* (1:length(dates)) ./ 52))
    counts = NowcastAutoGP._sample_counts(log.(rate))
    data = create_count_data(
        dates, counts; observation_model = PoissonObservation(inference = :laplace)
    )
    model = make_and_fit_model(data; n_particles = 2, n_mcmc = 10, n_hmc = 5)

    @test model.config.observation_model isa NowcastAutoGP.PoissonLaplace
    @test model.y == Float64.(counts)
    @test all(isfinite, AutoGP.log_marginal_likelihood_estimate(model))
    @test all(isfinite, AutoGP.particle_weights(model))

    forecast_dates = dates[end] .+ Week.(1:4)
    forecasts = forecast(model, forecast_dates, 50)
    @test forecasts isa Matrix{Int}
    @test size(forecasts) == (4, 50)
    @test all(>=(0), forecasts)
    @test 0.1 * maximum(counts) < sum(forecasts) / length(forecasts) < 10 * maximum(counts)

    # HMC refinement between draws.
    forecasts_hmc = forecast(model, forecast_dates[1:2], 4; forecast_n_hmc = 1)
    @test forecasts_hmc isa Matrix{Int}
    @test size(forecasts_hmc) == (2, 4)

    # Nowcast scenarios, with and without refining parameters after adding each one.
    n_before = length(model.ds)
    nowcasts = create_nowcast_data([[3, 4], [5, 2], [4.5, 3.2]], forecast_dates[1:2])
    forecasts_nowcast = forecast_with_nowcasts(model, nowcasts, forecast_dates[3:4], 20)
    @test forecasts_nowcast isa Matrix{Int}
    @test size(forecasts_nowcast) == (2, 3 * 20)
    @test length(model.ds) == n_before
    forecasts_nowcast_hmc = forecast_with_nowcasts(
        model, nowcasts[1:2], forecast_dates[3:4], 5; n_hmc = 1
    )
    @test size(forecasts_nowcast_hmc) == (2, 2 * 5)

    # An all-zero series fits and forecasts small counts.
    zero_data = create_count_data(
        dates, zeros(Int, length(dates));
        observation_model = PoissonObservation(inference = :laplace)
    )
    zero_model = make_and_fit_model(zero_data; n_particles = 2, n_mcmc = 10, n_hmc = 5)
    zero_forecasts = forecast(zero_model, forecast_dates[1:2], 400)
    @test sum(zero_forecasts) / length(zero_forecasts) < 1
end
