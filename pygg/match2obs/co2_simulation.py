"""CO2 simulation for match2obs using source-group mapping and scaling factors."""

import logging

import pandas as pd
import xarray as xr


def simulate_co2(
    ds_catalogue_concs: xr.Dataset,
    ds_wind_matching: xr.Dataset,
    df_scaling_factors: pd.DataFrame,
    da_background: xr.DataArray,
    source_group_to_sector: dict[int, str],
    da_air_density: xr.DataArray,
    da_obs: xr.DataArray,
) -> xr.Dataset:
    """Simulate CO2 concentrations from catalogue, best situations, and scaling factors.

    :param ds_catalogue_concs: Concentration catalogue with dims (weather_situation, process, source_group)
    :param ds_wind_matching: Wind matching results containing weather_situations_used
    :param df_scaling_factors: Scaling factors for sectors with time index and sector columns
    :param da_background: Background CO2 time series
    :param source_group_to_sector: Mapping from source group ID to sector name
    :param da_air_density: Optional air density time series for GRAL-to-PPM conversion
    :param da_obs: Observations data array
    :return: Dataset with co2_simulated_sourcegroup, co2_simulated_sector, and mf_simulated (in ppm if air density provided)
    """
    logger = logging.getLogger("pygg.match2obs.co2_simulation")

    # Convert scaling factors to DataArray
    da_scaling_factors = xr.DataArray(
        df_scaling_factors,
        dims=("time", "sector"),
        coords={
            "time": pd.to_datetime(df_scaling_factors.index, utc=True).tz_convert(None),
            "sector": df_scaling_factors.columns,
        },
        name="scaling_factor",
    )

    # Compute PPM conversion factor if air density is provided
    # Constants for conversion from GRAL mass concentration to volume mixing ratio
    M_dry = 28.97  # molar mass of dry air (g/mol)
    M_CO2 = 44.01  # molar mass of CO2 (g/mol)
    # VMR = M_air/M_CO2 * C_(mug/m3) / rho * 1e-9 * 1e6
    ppm_conversion_factor = (M_dry / (M_CO2 * da_air_density)) * 1e-9 * 1e6
    logger.info("Using air density for GRAL-to-PPM unit conversion")

    # Extract concentrations for best situations
    best_situations = ds_wind_matching["weather_situations_used"]
    da_co2_sourcegroup = (
        ds_catalogue_concs["conc"]
        .sel(weather_situation=best_situations)
        .mean("situation_rank")
        .rename("co2_unscaled_source_group")
    )

    # Filter and map source groups to sectors
    mapped_source_groups = [
        sg
        for sg in da_co2_sourcegroup["source_group"].values
        if int(sg) in source_group_to_sector
    ]
    da_co2_sourcegroup = da_co2_sourcegroup.sel(source_group=mapped_source_groups)
    da_co2_sourcegroup = da_co2_sourcegroup.assign_coords(
        sector=(
            "source_group",
            [
                source_group_to_sector[int(sg)]
                for sg in da_co2_sourcegroup["source_group"].values
            ],
        )
    )

    # Aggregate source groups to sectors and apply scaling factors and unit conversion
    da_co2_sector = da_co2_sourcegroup.groupby("sector").sum("source_group")
    da_co2_sector = (da_co2_sector * ppm_conversion_factor).rename("co2_unscaled_sector")

    da_co2_simulated = (da_co2_sector * da_scaling_factors).rename(
        "co2_simulated_sector"
    )

    # Compute final simulated mixing ratio: background + simulated emissions
    da_mf_prior = (da_background + da_co2_simulated.sum("sector")).rename("mf_prior")
    da_mf_simulated = da_mf_prior.rename("mf_simulated")

    # Keep units explicit for downstream plotting tools.
    da_mf_prior.attrs["units"] = "ppm"
    da_mf_simulated.attrs["units"] = "ppm"
    da_background.attrs["units"] = da_background.attrs.get("units", "ppm")
    da_obs.attrs["units"] = da_obs.attrs.get("units", "ppm")

    logger.info("Completed CO2 simulation from best weather situations")

    da_sector_of_source_group = xr.DataArray(
        [source_group_to_sector[int(sg)] for sg in da_co2_sourcegroup["source_group"].values],
        dims=("source_group",),
        coords={"source_group": da_co2_sourcegroup["source_group"]},
        name="sector_of_source_group",
    )

    return xr.merge(
        [
            da_co2_sourcegroup,
            da_co2_sector,
            da_co2_simulated,
            da_mf_prior,
            da_mf_simulated,
            da_obs.rename("mf_observed"),
            ds_wind_matching,
            da_background.rename("mf_background"),
            da_air_density.rename("air_density"),
            da_scaling_factors.rename("scaling_factors"),
            ds_catalogue_concs["conc"].rename("co2_catalogue"),
            da_sector_of_source_group
        ]
    )
