# NowcastAutoGP.jl

*Centers for Disease Control and Prevention • Center for Forecasting and Outbreak Analytics*

**Automated Gaussian Process model discovery for time series data with significant on-going revisions**


## About NowcastAutoGP.jl

**NowcastAutoGP.jl** is a Julia package for combining **nowcasting** of epidemiological time series data with **forecasting** using an ensemble of Gaussian process (GP) models.
The package was developed for the [CDC Center for Forecasting and Outbreak Analytics (CFA)](https://www.cdc.gov/forecasting/index.html) to support real-time situational awareness and epidemiological forecasting.

The basic idea behind this package is to use the incremental fitting capabilities of [`AutoGP.jl`](https://github.com/probsys/AutoGP.jl) to batch forecasts over probababilistic nowcasts of recent data points. In this way, `NowcastAutoGP.jl` is able to account for the uncertainty in recent data points that are still being revised, while also leveraging the flexibility and scalability of Gaussian processes for forecasting.

The main upside of this approach is that its flexibility allows us to be agnostic to the nowcasting method used, as long as it can produce generative samples over the distribution of recent data points; noting that point estimate nowcasts can also be used as one-sample degenerate distributions. However, this does mean that:

1. The quality of the nowcasts will impact the quality of the forecasts.
2. The nowcasting and forecasting models are not jointly inferred, which may lead to suboptimal performance compared to a fully Bayesian approach in some circumstances; for example, if the nowcasting model is poorly specified.

## Installation

`NowcastAutoGP.jl` depends on a fork of `AutoGP.jl`, so install both:

```julia
using Pkg
Pkg.add([
    PackageSpec(url = "https://github.com/SamuelBrand1/AutoGP.jl", rev = "main"),
    PackageSpec(url = "https://github.com/CDCgov/NowcastAutoGP"),
])
```

Adding the fork explicitly is needed on Julia 1.11, which does not pick it up automatically when `NowcastAutoGP.jl` is added to another environment.
Without the fork, transformed data can still be fitted and forecast, but features that rely on it, such as count observation models, are unavailable.

In a project with its own `Project.toml`, the equivalent is to list `NowcastAutoGP` and `AutoGP` under `[deps]` and give both a source:

```toml
[sources]
AutoGP = {url = "https://github.com/SamuelBrand1/AutoGP.jl", rev = "main"}
NowcastAutoGP = {url = "https://github.com/CDCgov/NowcastAutoGP"}
```

## Getting Started

- **[Getting started example](vignettes/getting-started.md)**: A getting started guide demonstrating basic usage for combining forecasting and nowcasting on NHSN covid-19 hospitalization data.
- **[Forecasting percentage data](vignettes/use-percentages.md)**: Forecasting public NSSP emergency department visit percentages.
- **[Setting GP priors](vignettes/setting-priors.md)**: Customising the AutoGP prior for epidemiological seasonality.
- **[Custom leaf kernels](vignettes/custom-leaf-kernels.md)**: Using the `RandomWalk` and `IntegratedBrownianMotion` kernels.
- **[Forecasting low counts](vignettes/count-observation-models.md)**: Using count observation models for series with zeros and small counts, on NHSN influenza hospital admissions for a small jurisdiction.

## API Reference and Resources

- **[API Documentation](api.md)**
