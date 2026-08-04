"""Command line utilities for pygg.match2obs."""

import argparse
import logging
from pathlib import Path

import pandas as pd
import xarray as xr
import numpy as np

from pygg.inputs.meteo import read_meteopgt
from pygg.match2obs.background import get_background_co2_series
from pygg.match2obs.air_density import interpolate_air_density_at_co2_sites
from pygg.match2obs.catalogues import load_catalogues
from pygg.match2obs.co2_simulation import simulate_co2
from pygg.match2obs.configs import Match2ObsStep, add_config_arg, read_config
from pygg.match2obs.observations import load_observations
from pygg.match2obs.scaling_factors import match2obs_scaling_factors
from pygg.match2obs.wind_matching import match2obs_wind
from pygg.outputs.catalogue import Catalogues

logger = logging.getLogger("pygg.match2obs")


def should_run_step(
    step: Match2ObsStep,
    output_file: Path,
    steps_to_recalculate: set[Match2ObsStep],
) -> bool:
    """Return whether a pipeline step should be executed."""

    should_run = step in steps_to_recalculate or not output_file.exists()
    if not should_run:
        logger.info(f"Skipping {step}: {output_file} already exists.")

    return should_run


def main():
    """CLI entrypoint for pygg.match2obs."""
    parser = argparse.ArgumentParser(
        description="Run utilities for matching simulations to observations."
    )
    add_config_arg(parser)

    args = parser.parse_args()

    config = read_config(args.config)

    config_log_level = getattr(logging, config.logging.level.upper(), None)
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=config_log_level,
    )

    logger.info(f"Loaded match2obs config: {args.config}")
    logger.info(f"workdir: {config.workdir}")
    logger.info(f"gg_run_dir: {config.gg_run_dir}")

    # Load the catalogues

    dss_catalogues = load_catalogues(config.catalogues)

    ds_obs = load_observations(config.observations)
    ds_obs = ds_obs.sel(
        time=slice(config.observations.dt_start, config.observations.dt_end)
    )

    config.workdir.mkdir(parents=True, exist_ok=True)

    if config.air_density_calculation is not None:
        air_density_file = config.workdir / "air_density_co2.nc"
        if should_run_step(
            Match2ObsStep.AIR_DENSITY,
            air_density_file,
            config.steps_to_recalculate,
        ):
            da_air_density = interpolate_air_density_at_co2_sites(
                ds_obs,
                config.air_density_calculation,
            )
            da_air_density.to_netcdf(air_density_file)
            logger.info(f"Wrote air density array to {air_density_file}")

    if config.background is not None:
        background_file = config.workdir / "background_co2.nc"
        if should_run_step(
            Match2ObsStep.BACKGROUND,
            background_file,
            config.steps_to_recalculate,
        ):
            da_background = get_background_co2_series(ds_obs, config.background)
            da_background.to_netcdf(background_file)
            logger.info(f"Wrote background series to {background_file}")

    df_meteopgt = read_meteopgt(config.gg_run_dir / "meteopgt.all")

    best_wind_matching_file = config.workdir / "best_wind_matching.nc"
    if config.wind_matching is not None and should_run_step(
        Match2ObsStep.BEST_WIND_MATCHING,
        best_wind_matching_file,
        config.steps_to_recalculate,
    ):
        ds_wind_export = match2obs_wind(
            config.wind_matching, dss_catalogues, ds_obs, df_meteopgt
        )
        ds_wind_export.to_netcdf(best_wind_matching_file)
        logger.info(f"Wrote best wind matching to {best_wind_matching_file}")

    scaling_factors_file = config.workdir / "scaling_factors.csv"
    if should_run_step(
        Match2ObsStep.SCALING_FACTORS,
        scaling_factors_file,
        config.steps_to_recalculate,
    ):
        df_scaling_factors = match2obs_scaling_factors(
            config.source_groups,
            config.emission_profiles,
            ds_obs,
            config.timezone,
        )
        df_scaling_factors.round(3).to_csv(scaling_factors_file)
        logger.info(f"Wrote scaling factors to {scaling_factors_file}")

    co2_simulated_file = config.workdir / "co2_simulated.nc"
    if should_run_step(
        Match2ObsStep.CO2_SIMULATED,
        co2_simulated_file,
        config.steps_to_recalculate,
    ):
        ds_wind_matching = xr.load_dataset(best_wind_matching_file)
        da_background = xr.load_dataarray(background_file)
        df_scaling_factors = pd.read_csv(scaling_factors_file, index_col=0)

        # Load air density for PPM conversion if available
        da_air_density = xr.load_dataarray(air_density_file)

        ds_cat = dss_catalogues[Catalogues.GRAL_CONCS]
        # Currently: site simulation instead of process
        ds_cat = ds_cat.groupby("site").mean()
        get_site = lambda x: x.split("|")[0]  # Extract site from process name
        # Group by processes
        da_air_density = da_air_density.groupby("process").mean("process")
        da_air_density["site"] = (
            "process",
            da_air_density["process"].astype(str).to_pandas().apply(get_site).values,
        )
        da_air_density = (
            da_air_density.groupby("site").mean().sel(site=ds_cat["site"].values)
        )
        da_obs_co2 = ds_obs["CO2"]
        da_obs_co2["site"] = (
            "process_co2",
            da_obs_co2["process_co2"].astype(str).to_pandas().apply(get_site).values,
        )
        da_obs_co2 = da_obs_co2.groupby("site").mean().sel(site=ds_cat["site"].values)

        ds_output = simulate_co2(
            ds_cat,
            ds_wind_matching,
            df_scaling_factors,
            da_background,
            config.source_groups.mapping,
            da_air_density=da_air_density,
            da_obs=da_obs_co2,
        )
        # Rename axis sites to platform and number of identifier
        ds_output = ds_output.rename({"site": "platform"})
        ds_output["number_of_identifier"] = (
            "platform",
            np.arange(len(ds_output.platform)),
        )
        # Set the dimension to number of identifier instead of platform
        ds_output = ds_output.swap_dims({"platform": "number_of_identifier"})
        ds_output.to_netcdf(co2_simulated_file)

        # drop too large arrays for fluxie
        ds_fluxie = ds_output.drop_vars(
            [
                "co2_unscaled_source_group",
                "co2_unscaled_sector",
                "co2_simulated_sector",
                "co2_catalogue",
            ]
        )
        ds_fluxie.to_netcdf(config.workdir / "fluxie.nc")
        logger.info(f"Wrote simulated CO2 fields to {co2_simulated_file}")


if __name__ == "__main__":
    main()
