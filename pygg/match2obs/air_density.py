"""Air density estimation for match2obs."""

import numpy as np
import xarray as xr

from pygg.inputs.airdensity import calculate_air_density
from pygg.match2obs.configs import AirDensityCalculationConfig

M_DRY_AIR = 0.0289644  # kg/mol
R_GAS = 8.31446261815324  # J/(mol K)
G0 = 9.81  # m/s2


def interpolate_air_density_at_co2_sites(
    ds_obs: xr.Dataset,
    config: AirDensityCalculationConfig,
) -> xr.DataArray:
    """Estimate dry-air density for all selected CO2 processes and times.
    """

    mask_process_rho = ds_obs["process"].isin(config.air_density_processes)
    processes_rho = ds_obs["process"].loc[mask_process_rho]
    rho_altitudes = ds_obs["altitude"].loc[mask_process_rho] + ds_obs[
        "height_above_ground_measurement"
    ].loc[mask_process_rho].fillna(2.0)

    da_rho_dry = ds_obs["RHO_DRY"].loc[dict(process_rho_dry=processes_rho)]

    da_rho_dry_by_altitude = (
        da_rho_dry.assign_coords(altitude=("process", rho_altitudes.values))
        .swap_dims({"process": "altitude"})
        .sortby("altitude")
    )
    rho_fit = da_rho_dry_by_altitude.polyfit(dim="altitude", deg=2, skipna=True)

    # Get the altitude of the CO2 processes
    co2_processes = ds_obs["process_co2"]
    mask_co2 = ds_obs["process"].isin(co2_processes)
    da_co2_alt = ds_obs["altitude"].loc[dict(process=mask_co2)] + ds_obs[
        "height_above_ground_measurement"
    ].loc[dict(process=mask_co2)].fillna(2.0)

    da_rho_dry_co2 = xr.polyval(da_co2_alt, rho_fit.polyfit_coefficients)
    da_rho_dry_co2["process"] = da_rho_dry_co2["process"].astype(str)
    
    return da_rho_dry_co2
