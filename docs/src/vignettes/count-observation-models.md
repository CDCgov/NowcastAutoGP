````julia
using Markdown
````

# Forecasting low counts with `NowcastAutoGP`

*Count observation models for NHSN influenza admissions in a small jurisdiction*

**CDC Center for Forecasting and Outbreak Analytics (CFA/CDC)**

In [Getting started with `NowcastAutoGP`](getting-started.md), we transformed hospitalisation counts and modelled the transformed values with Gaussian noise.
That works well when counts are in the hundreds or more.
For a small jurisdiction, or in the off-season, it has three weaknesses:

- Zeros need an offset before a log or Box-Cox transformation.
- Every week shares one noise level on the transformed scale, although a count of 4 is relatively much noisier than a count of 400.
- Forecasts are continuous values, not counts.

A count observation model addresses these by modelling the counts directly:

```math
y_t \sim \text{Poisson}\left(\exp(\eta_t)\right), \qquad \eta_t = c_0 + c_1 (f_t + \epsilon_t).
```

Here `f` is the Gaussian process whose kernel structure `AutoGP` learns and `ϵ` is white noise.
`c₀` and `c₁` are fixed numbers, not parameters to infer: they are computed once from the counts, as roughly the centre and range of `log(y + ½)`.
They do the job that `AutoGP`'s automatic rescaling of the data axis does for continuous data, which cannot be applied to counts directly, and the time axis is rescaled by `AutoGP` as usual.
The white noise sits inside the exponential, so it acts as overdispersion relative to a Poisson distribution.

In this vignette we:

1. Load weekly influenza hospital admissions for Wyoming, which are zero or close to zero for much of the year.
2. Fit and forecast with a count model, using both of the available inference options.
3. Compare the forecasts with those from a log transformation over two seasons.
4. Batch forecasts over nowcast scenarios that are counts.

## Loading dependencies

````julia
import NowcastAutoGP.AutoGP as AGP
using NowcastAutoGP
using CairoMakie
using Dates, Downloads, Logging, Random, Statistics
using CSV, TidierData

Random.seed!(90)
AGP.seed!(90)
CairoMakie.activate!(type = "png")
````

## Loading Surveillance Data

We use the CDC's National Healthcare Safety Network (NHSN) weekly confirmed influenza hospital admissions for Wyoming, from the public dataset [Weekly Hospital Respiratory Data (HRD) Metrics by Jurisdiction](https://data.cdc.gov/Public-Health-Surveillance/Weekly-Hospital-Respiratory-Data-HRD-Metrics-by-Ju/ua7e-t2fy).
The extract is downloaded the first time this vignette is run and stored locally after that.

````julia
datapath = joinpath(
    pkgdir(NowcastAutoGP), "docs", "vignettes", "data", "nhsn_wy_flu.csv"
)
if !isfile(datapath)
    query = join(
        [
            raw"$select=weekendingdate,totalconfflunewadm",
            raw"$where=jurisdiction = 'WY' AND weekendingdate between '2022-07-01T00:00:00' and '2026-10-31T00:00:00'",
            raw"$order=weekendingdate",
            raw"$limit=1000",
        ],
        "&"
    )
    mkpath(dirname(datapath))
    Downloads.download(
        "https://data.cdc.gov/resource/ua7e-t2fy.csv?" *
            replace(query, " " => "%20", "'" => "%27"),
        datapath
    )
end

nhsn_wy_flu = @chain CSV.read(datapath, DataFrame) begin
    @mutate(
        reference_date = Date(weekendingdate),
        admissions = Int(totalconfflunewadm)
    )
    @select(reference_date, admissions)
    @arrange(reference_date)
end

@glimpse nhsn_wy_flu
````

````
Rows: 227
Columns: 2
.reference_dateDates.Date     2022-07-02, 2022-07-09, 2022-07-16, 2022-07-23, 20
.admissions    Int64          1, 2, 3, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2,

````

The series runs from July 2022 to October 2026.
Admissions reach around 100 per week at the peak of a season, but most weeks have five or fewer and many have none.

````julia
(
    weeks = nrow(nhsn_wy_flu),
    weeks_with_zero = count(==(0), nhsn_wy_flu.admissions),
    weeks_with_five_or_fewer = count(<=(5), nhsn_wy_flu.admissions),
    largest_week = maximum(nhsn_wy_flu.admissions),
)
````

````
(weeks = 227, weeks_with_zero = 50, weeks_with_five_or_fewer = 145, largest_week = 116)
````

````julia
fig_data = let
    fig = Figure(size = (900, 400))
    ax = Axis(
        fig[1, 1];
        xlabel = "Reference Date",
        ylabel = "NHSN confirmed influenza admissions",
        title = "Weekly influenza hospital admissions, Wyoming",
        yscale = Makie.pseudolog10,
        yticks = [0, 1, 5, 20, 50, 100]
    )
    x = Dates.value.(nhsn_wy_flu.reference_date)
    scatterlines!(ax, x, nhsn_wy_flu.admissions; color = :black, markersize = 5)
    hlines!(ax, 5; color = :firebrick, linestyle = :dash, label = "5 admissions")
    tick_dates = collect(Date(2022, 7, 1):Month(6):Date(2026, 7, 1))
    ax.xticks = (
        Dates.value.(tick_dates),
        [monthname(d)[1:3] * "-" * string(year(d))[3:4] for d in tick_dates],
    )
    axislegend(ax; position = :rt)
    fig
end
````
![](count-observation-models-8.png)

The vertical axis is on a log-like scale so that the low weeks are visible.

## Fitting a count model

Count data is created with `create_count_data` and passed to `make_and_fit_model`, in the same way as transformed data.
There is no transformation and no offset: the counts are used as they are.

We start in the summer trough, with data up to the week ending 4 July 2026, and forecast the next four weeks.
For a compact docs example we use a small particle ensemble; in a real analysis, increase `n_particles`, `n_mcmc` and `n_hmc`.

````julia
fit_params = (
    n_particles = 8, # number of SMC particles, i.e. GP models, to maintain in the ensemble
    smc_data_proportion = 0.1, # proportion of data to ingest per SMC step
    n_mcmc = 50, n_hmc = 25, # MCMC and HMC steps after each SMC step
)
n_forecasts = 1000

trough_date = Date(2026, 7, 4)
trough_data = @filter(nhsn_wy_flu, reference_date <= !!trough_date)
trough_forecast_dates = [trough_date + Week(k) for k in 1:4]

count_data = create_count_data(trough_data.reference_date, trough_data.admissions)
count_model = with_logger(NullLogger()) do
    make_and_fit_model(count_data; fit_params...)
end
count_forecasts = forecast(count_model, trough_forecast_dates, n_forecasts)
````

`forecast` returns integer counts for a count model, one row per forecast date and one column per draw.
No inverse transformation is needed.

````julia
count_forecasts[:, 1:12]
````

````
4×12 Matrix{Int64}:
 0  3  0  1  1  0  0  1  1  0  0  0
 1  4  0  4  0  0  1  0  1  2  0  2
 0  4  0  0  1  0  0  0  0  1  0  1
 0  8  0  2  1  1  1  1  0  3  2  2
````

### Choosing the inference option

The latent log-intensity `η` is not sampled.
Instead, each count is replaced by a Gaussian pseudo-observation of the log-intensity, so that fitting remains a Gaussian process regression.
`PoissonObservation` offers two ways of choosing the pseudo-observations:

- `inference = :fixed_sites`, the default used above, sets each pseudo-observation from its own count alone. Each kernel then costs the same to evaluate as for transformed data.
- `inference = :laplace` places the pseudo-observations at the most probable log-intensities given all of the counts and the kernel being considered. For a given kernel this is closer to the exact count model at low counts. Each kernel takes more work to evaluate, because the most probable log-intensities are found by an iterative search.

The second option is the Laplace approximation for Gaussian process models.
The standard reference is Rasmussen and Williams (2006), [*Gaussian Processes for Machine Learning*](https://gaussianprocess.org/gpml/), sections 3.4 and 5.5.1.
They describe it for classification; the same steps apply here with a Poisson likelihood.

The option is passed with the observation model:

````julia
laplace_data = create_count_data(
    trough_data.reference_date, trough_data.admissions;
    observation_model = PoissonObservation(inference = :laplace)
)
laplace_model = with_logger(NullLogger()) do
    make_and_fit_model(laplace_data; fit_params...)
end
laplace_forecasts = forecast(laplace_model, trough_forecast_dates, n_forecasts)
````

For comparison, we also fit the same data with the `"positive"` transformation, which is a log transformation with an offset because the data contains zeros.

````julia
transformation, inv_transformation = get_transformations(
    "positive", trough_data.admissions
)
log_data = create_transformed_data(
    trough_data.reference_date, trough_data.admissions; transformation
)
log_model = with_logger(NullLogger()) do
    make_and_fit_model(log_data; fit_params...)
end
log_forecasts = forecast(
    log_model, trough_forecast_dates, n_forecasts; inv_transformation
)
````

````
[ Info: Using positive transformation with offset = 0.5

````

### Forecast distributions in the trough

The difference between the approaches is clearest in the forecast distribution for a single low week.
Below is the one-week-ahead forecast from each approach.
The count models give a probability for each whole number of admissions.
The transformed model gives a continuous distribution, with the draws that fall below zero after the offset is removed collected at zero.

````julia
approaches = ["Log transformation", "Poisson, fixed sites", "Poisson, Laplace"]
approach_colors = Makie.wong_colors()[[2, 1, 3]]
trough_target_date = trough_forecast_dates[1]
trough_observed = only(
    @filter(nhsn_wy_flu, reference_date == !!trough_target_date).admissions
)

fig_trough = let
    fig = Figure(size = (1000, 360))
    one_week_ahead = (log_forecasts[1, :], count_forecasts[1, :], laplace_forecasts[1, :])
    for (j, draws) in enumerate(one_week_ahead)
        ax = Axis(
            fig[1, j];
            title = approaches[j],
            xlabel = "Admissions, week ending $(trough_target_date)",
            ylabel = j == 1 ? "Density" : "Probability",
            xticks = 0:2:8
        )
        if eltype(draws) <: Integer
            barplot!(ax, 0:8, [mean(draws .== k) for k in 0:8]; color = approach_colors[j])
        else
            hist!(
                ax, draws;
                bins = 0:0.25:8.5, normalization = :pdf, color = approach_colors[j]
            )
        end
        vlines!(
            ax, trough_observed;
            color = :black, linestyle = :dash, linewidth = 2, label = "observed"
        )
        xlims!(ax, -0.6, 8.6)
        j == 3 && axislegend(ax; position = :rt)
    end
    fig
end
````
![](count-observation-models-18.png)

The table below summarises the same three forecasts.
For the transformed model, the probability of zero is the share of draws that round to zero.

````julia
DataFrame(
    approach = approaches,
    mean_forecast = [
        round(mean(log_forecasts[1, :]), digits = 2),
        round(mean(count_forecasts[1, :]), digits = 2),
        round(mean(laplace_forecasts[1, :]), digits = 2),
    ],
    probability_of_zero = [
        mean(round.(log_forecasts[1, :]) .== 0),
        mean(count_forecasts[1, :] .== 0),
        mean(laplace_forecasts[1, :] .== 0),
    ],
)
````

````
3×3 DataFrame
 Row │ approach              mean_forecast  probability_of_zero
     │ String                Float64        Float64
─────┼──────────────────────────────────────────────────────────
   1 │ Log transformation             0.66                0.598
   2 │ Poisson, fixed sites           1.18                0.426
   3 │ Poisson, Laplace               0.85                0.492
````

The fixed-site model has the highest mean forecast and the lowest probability of zero.
This reflects a limitation of that option: its pseudo-observation for a week with no admissions corresponds to a small positive rate, so a run of zeros cannot pull the forecast rate all the way down.
Laplace inference does not have this floor.

## Forecasting through the season

A single week says little about forecast quality, so we now repeat the fits at a sequence of forecast dates.
The helper below fits one approach to the data up to a given date and forecasts the following four weeks.

````julia
function fit_and_forecast(
        approach, last_date;
        data = nhsn_wy_flu,
        max_ahead = 4,
        n_forecasts = n_forecasts,
        fit_params = fit_params
    )
    train = @filter(data, reference_date <= !!last_date)
    forecast_dates = [last_date + Week(k) for k in 1:max_ahead]

    start_time = time()
    if approach == "Log transformation"
        transformation, inv_transformation = get_transformations(
            "positive", train.admissions
        )
        data_to_fit = create_transformed_data(
            train.reference_date, train.admissions; transformation
        )
        model = make_and_fit_model(data_to_fit; fit_params...)
        forecasts = forecast(model, forecast_dates, n_forecasts; inv_transformation)
    else
        inference = approach == "Poisson, Laplace" ? :laplace : :fixed_sites
        data_to_fit = create_count_data(
            train.reference_date, train.admissions;
            observation_model = PoissonObservation(; inference)
        )
        model = make_and_fit_model(data_to_fit; fit_params...)
        forecasts = forecast(model, forecast_dates, n_forecasts)
    end
    seconds = time() - start_time

    return (; approach, last_date, forecast_dates, forecasts, seconds)
end
````

We forecast from every fifth week between August 2024 and September 2026, which gives 23 forecast dates covering two influenza seasons and two summers.
Each approach is fitted from scratch at each date.

````julia
evaluation_dates = nhsn_wy_flu.reference_date[110:5:220]

all_forecasts = with_logger(NullLogger()) do
    [
        fit_and_forecast(approach, last_date)
            for last_date in evaluation_dates, approach in approaches
    ]
end
````

As in the other vignettes, we plot the sequence of forecasts over the data.
Each ribbon is the forecast made from one of the forecast dates: the dashed line is the median, the darker band the 50% prediction interval and the lighter band the 90% prediction interval.
The vertical axis is on the same log-like scale as before.

````julia
function forecast_summary(fc)
    return (;
        lower_05 = [quantile(row, 0.05) for row in eachrow(fc)],
        lower_25 = [quantile(row, 0.25) for row in eachrow(fc)],
        median = [quantile(row, 0.5) for row in eachrow(fc)],
        upper_75 = [quantile(row, 0.75) for row in eachrow(fc)],
        upper_95 = [quantile(row, 0.95) for row in eachrow(fc)],
    )
end

function plot_with_forecasts(
        all_forecasts, title::String;
        data = nhsn_wy_flu,
        plot_start_date = Date(2024, 6, 1),
        plot_end_date = Date(2026, 11, 7),
        y_lim_up = 400,
        size = (900, 780)
    )
    # Convert Date xticks to numeric — band! and lines! don't support Date
    tick_dates = collect(Date(2024, 7, 1):Month(3):Date(2026, 10, 1))
    tick_labels = [monthname(d)[1:3] * "-" * string(year(d))[3:4] for d in tick_dates]
    numeric_xticks = (Dates.value.(tick_dates), tick_labels)

    fig = Figure(size = size)
    Label(fig[0, 1], title; fontsize = 18, font = :bold, tellwidth = false)
    for (j, approach) in enumerate(approaches)
        ax = Axis(
            fig[j, 1];
            xlabel = j == length(approaches) ? "Reference Date" : "",
            ylabel = "Admissions",
            title = approach,
            xticks = numeric_xticks,
            yscale = Makie.pseudolog10,
            yticks = [0, 1, 5, 20, 50, 100, 200]
        )

        # Plot the data
        scatterlines!(
            ax, Dates.value.(data.reference_date), data.admissions;
            color = :black, linewidth = 1.5, markersize = 5, label = "data"
        )

        # Plot the forecast made from each forecast date
        for (i, F) in enumerate(all_forecasts[:, j])
            color = Makie.wong_colors()[mod1(i, 7)]
            s = forecast_summary(F.forecasts)
            forecast_date_values = Dates.value.(F.forecast_dates)

            # Plot uncertainty bands (5%-95% and 25%-75%)
            band!(ax, forecast_date_values, s.lower_05, s.upper_95; color = (color, 0.2))
            band!(ax, forecast_date_values, s.lower_25, s.upper_75; color = (color, 0.4))

            # Plot median forecast
            lines!(
                ax, forecast_date_values, s.median;
                color = color, linewidth = 3, linestyle = :dash
            )
        end

        xlims!(ax, Dates.value(plot_start_date), Dates.value(plot_end_date))
        ylims!(ax, -0.5, y_lim_up)
    end
    return fig
end
````

````julia
plot_with_forecasts(
    all_forecasts, "NHSN confirmed influenza admissions: forecasts from different forecast dates"
)
````
![](count-observation-models-27.png)

## Scoring

As in the other vignettes, we score forecasts with the Continuous Ranked Probability Score (CRPS), where lower is better:

```math
\text{CRPS}(X, y) = \mathbb{E}[|X - y|] - \frac{1}{2}\mathbb{E}[|X_1 - X_2|].
```

The CRPS is in units of admissions, so weeks with high counts dominate an overall mean.
We therefore also report it separately for weeks in which 0-5, 6-20 and more than 20 admissions were observed.
We also record whether each observation fell inside the central 50% and 90% prediction intervals.

````julia
function crps(y::Real, X::Vector{<:Real})
    term1 = mean(abs.(X .- y))
    pairwise_diffs = [abs(X[i] - X[j]) for i in eachindex(X) for j in (i + 1):lastindex(X)]
    term2 = mean(pairwise_diffs)
    return term1 - 0.5 * term2
end

count_level(y) = y <= 5 ? "0-5" : y <= 20 ? "6-20" : "over 20"

scores = mapreduce(vcat, vec(all_forecasts)) do F
    rows = map(enumerate(F.forecast_dates)) do (horizon, target_date)
        y = only(@filter(nhsn_wy_flu, reference_date == !!target_date).admissions)
        X = collect(F.forecasts[horizon, :])
        q05, q25, q75, q95 = quantile(X, [0.05, 0.25, 0.75, 0.95])
        (
            approach = F.approach, forecast_date = F.last_date, horizon = horizon,
            observed = y, level = count_level(y), crps = crps(y, X),
            in_50 = q25 <= y <= q75, in_90 = q05 <= y <= q95,
        )
    end
    DataFrame(rows)
end
````

Mean CRPS and interval coverage over all forecast dates and horizons.
The last column is the mean time in seconds to fit and forecast at one date on the machine that rendered this page.
It varies between runs with whatever else the machine is doing, so read it as a rough guide.

````julia
fit_seconds = DataFrame(
    approach = [F.approach for F in vec(all_forecasts)],
    seconds = [F.seconds for F in vec(all_forecasts)]
)
mean_seconds = @chain fit_seconds begin
    @group_by(approach)
    @summarize(mean_seconds = round(mean(seconds), digits = 1))
end

overall_scores = @chain scores begin
    @group_by(approach)
    @summarize(
        mean_crps = round(mean(crps), digits = 2),
        coverage_50 = round(mean(in_50), digits = 2),
        coverage_90 = round(mean(in_90), digits = 2)
    )
    @left_join(mean_seconds)
end
````

````
3×5 DataFrame
 Row │ approach              mean_crps  coverage_50  coverage_90  mean_seconds
     │ String                Float64    Float64      Float64      Float64?
─────┼─────────────────────────────────────────────────────────────────────────
   1 │ Log transformation         8.0          0.47         0.9           13.3
   2 │ Poisson, fixed sites       8.14         0.61         0.91          15.2
   3 │ Poisson, Laplace           7.26         0.61         0.88          15.2
````

Mean CRPS by the level of the observed count, with the number of scored forecasts at each level:

````julia
level_scores = @chain scores begin
    @group_by(level, approach)
    @summarize(n = n(), mean_crps = round(mean(crps), digits = 2))
    @ungroup
    @pivot_wider(names_from = approach, values_from = mean_crps)
    @arrange(level)
end
````

````
3×5 DataFrame
 Row │ level    n      Log transformation  Poisson, fixed sites  Poisson, Laplace
     │ String   Int64  Float64?            Float64?              Float64?
─────┼────────────────────────────────────────────────────────────────────────────
   1 │ 0-5         56                1.36                  1.26              1.19
   2 │ 6-20        17               12.39                 11.68              9.47
   3 │ over 20     19               23.64                 25.25             23.18
````

The approaches are scored on the same forecast dates, so they are best compared date by date.
Below is the mean CRPS at each forecast date, followed by the mean difference between pairs of approaches over the 23 forecast dates, with its standard error.

````julia
date_scores = @chain scores begin
    @group_by(forecast_date, approach)
    @summarize(mean_crps = mean(crps))
    @ungroup
    @pivot_wider(names_from = approach, values_from = mean_crps)
    @arrange(forecast_date)
end

fig_scores = let
    fig = Figure(size = (900, 400))
    tick_dates = collect(Date(2024, 8, 1):Month(4):Date(2026, 8, 1))
    ax = Axis(
        fig[1, 1];
        xlabel = "Forecast date",
        ylabel = "Mean CRPS",
        title = "Mean CRPS over horizons of 1-4 weeks, by forecast date",
        xticks = (
            Dates.value.(tick_dates),
            [monthname(d)[1:3] * "-" * string(year(d))[3:4] for d in tick_dates],
        )
    )
    for (approach, color) in zip(approaches, approach_colors)
        scatterlines!(
            ax, Dates.value.(date_scores.forecast_date), date_scores[!, approach];
            color = color, linewidth = 2, label = approach
        )
    end
    axislegend(ax; position = :rt)
    fig
end
````
![](count-observation-models-35.png)

````julia
function score_difference(approach, reference)
    differences = date_scores[!, approach] .- date_scores[!, reference]
    return (
        approach = approach, minus = reference,
        mean_difference = round(mean(differences), digits = 2),
        standard_error = round(std(differences) / sqrt(length(differences)), digits = 2),
    )
end

score_differences = DataFrame(
    [
        score_difference("Poisson, fixed sites", "Log transformation"),
        score_difference("Poisson, Laplace", "Log transformation"),
        score_difference("Poisson, Laplace", "Poisson, fixed sites"),
    ]
)
````

````
3×4 DataFrame
 Row │ approach              minus                 mean_difference  standard_error
     │ String                String                Float64          Float64
─────┼─────────────────────────────────────────────────────────────────────────────
   1 │ Poisson, fixed sites  Log transformation               0.14            0.91
   2 │ Poisson, Laplace      Log transformation              -0.74            1.15
   3 │ Poisson, Laplace      Poisson, fixed sites            -0.87            0.87
````

In this run the three approaches score similarly.
Laplace inference has the lowest mean CRPS overall and at each level of the observed count, but none of the differences between approaches is large next to its standard error.
One series and one random seed do not separate the approaches on forecast scores.

The interval coverage differs more.
The 50% intervals of the count models contain the observation more often than half of the time, where those of the log transformation are close to nominal.
Some of this is expected for counts, because an interval that runs between whole numbers usually contains more than its nominal probability.
Coverage of the 90% intervals is close to nominal for all three approaches.

Laplace inference does more work each time a kernel is evaluated, so it can take longer to fit than the fixed-site model.

## Batching over nowcast scenarios

`forecast_with_nowcasts` works with a count model in the same way as with a transformed one.
Each nowcast scenario is treated as observed counts, so the scenarios are created without a transformation, and the forecasts are again integer counts.
The nowcast values themselves do not need to be whole numbers, because many nowcasting methods return expected counts.

This extract has no report-date vintages, so we illustrate the mechanics with a made-up nowcast.
We treat the week ending 3 October 2026 as provisional and draw 100 scenarios for its final value around the reported one.

````julia
nowcast_date = Date(2026, 10, 3)
confirmed_data = @filter(nhsn_wy_flu, reference_date < !!nowcast_date)
provisional_value = only(@filter(nhsn_wy_flu, reference_date == !!nowcast_date).admissions)

base_model = with_logger(NullLogger()) do
    make_and_fit_model(
        create_count_data(
            confirmed_data.reference_date, confirmed_data.admissions;
            observation_model = PoissonObservation(inference = :laplace)
        );
        fit_params...
    )
end

n_nowcast_samples = 100
nowcast_samples = [
    [provisional_value * exp(0.1 + 0.2 * randn())] for _ in 1:n_nowcast_samples
]
nowcasts = create_nowcast_data(nowcast_samples, [nowcast_date])

nowcast_forecast_dates = [nowcast_date + Week(k) for k in 1:4]
nowcast_forecasts = forecast_with_nowcasts(
    base_model, nowcasts, nowcast_forecast_dates, n_forecasts ÷ n_nowcast_samples
)
size(nowcast_forecasts)
````

````
(4, 1000)
````

The result has one row per forecast date and one column per draw, with ten draws for each of the 100 scenarios.
Below, the bar at week zero shows the 90% range of the nowcast scenarios, and the bands show the forecasts that follow from them.

````julia
fig_nowcast = let
    fig = Figure(size = (820, 400))
    ax = Axis(
        fig[1, 1];
        xlabel = "Weeks from nowcast date",
        ylabel = "NHSN confirmed influenza admissions",
        title = "Forecast batched over nowcast scenarios, from $(nowcast_date)"
    )
    weeks = Dates.value.(nhsn_wy_flu.reference_date .- nowcast_date) .÷ 7
    before = -12 .<= weeks .< 0
    after = 0 .<= weeks .<= 4
    scatterlines!(
        ax, weeks[before], nhsn_wy_flu.admissions[before];
        color = :black, markersize = 6, label = "confirmed data"
    )
    scatter!(
        ax, weeks[after], nhsn_wy_flu.admissions[after];
        color = :white, strokecolor = :black, strokewidth = 1.5, markersize = 8,
        label = "final values"
    )
    scenario_values = first.(nowcast_samples)
    rangebars!(
        ax, [0], [quantile(scenario_values, 0.05)], [quantile(scenario_values, 0.95)];
        color = :firebrick, linewidth = 3, whiskerwidth = 10, label = "nowcast scenarios"
    )
    s = forecast_summary(nowcast_forecasts)
    x = 1:4
    band!(ax, x, s.lower_05, s.upper_95; color = (approach_colors[3], 0.2))
    band!(ax, x, s.lower_25, s.upper_75; color = (approach_colors[3], 0.4))
    lines!(ax, x, s.median; color = approach_colors[3], linewidth = 3, label = "median forecast")
    axislegend(ax; position = :lt)
    fig
end
````
![](count-observation-models-40.png)

For more on nowcasting, including refreshing the particle ensemble as nowcast scenarios are added, see [Getting started with `NowcastAutoGP`](getting-started.md).

## Summary

- Count data is created with `create_count_data` and needs no transformation or offset. `forecast` and `forecast_with_nowcasts` return integer counts for a count model.
- `PoissonObservation()` uses fixed pseudo-observations, which are as cheap to evaluate as transformed data. Its forecast rate cannot fall all the way to zero in a long run of zeros.
- `PoissonObservation(inference = :laplace)` is closer to the exact count model at low counts and does not have that floor. It does more work per kernel, so fits can take longer.
- On this series the three approaches had similar forecast scores. The practical gain from a count model here is forecasts that are counts, with zeros handled without an offset.
- For series that stay in the hundreds or more, count noise is small next to the level, and the transformations in [Getting started with `NowcastAutoGP`](getting-started.md) remain a good choice.
- Nowcast scenarios for a count model are passed without a transformation and do not need to be whole numbers.

---

*This page was generated using [Literate.jl](https://github.com/fredrikekre/Literate.jl).*
