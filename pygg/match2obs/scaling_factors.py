import logging
from pathlib import Path

import pandas as pd
import xarray as xr

from emiproc.profiles.hdd import create_HDD_scaling_factor
from emiproc.profiles.temporal.io import from_yaml
from emiproc.profiles.temporal.operators import create_scaling_factors_time_serie

from pygg.match2obs.configs import (
    EmissionProfilesConfig,
    HeatingProfilesConfig,
    ObservationsEmissionProfileConfig,
    SourceGroupsConfig,
    TimeseriesProfileConfig,
    VPRMProfileConfig,
    VPRMVariable,
    YamlProfileConfig,
)

# Maps the config variable name to the column name in VPRM CSV files.
_VPRM_COLUMN: dict[VPRMVariable, str] = {
    VPRMVariable.NEE: "nee",
    VPRMVariable.GEE: "gee",
    VPRMVariable.RE: "resp",
}


def get_observed_temperature_profile(
    ds_obs: xr.Dataset,
    selected_processes: list[str],
) -> pd.DataFrame:
    """Build an HDD input dataframe from observed temperatures.

    Temperatures are averaged over the selected processes.
    """
    mean_temperature = (
        ds_obs["T"]
        .sel(process_t=[str(p) for p in selected_processes])
        .mean(dim="process_t", skipna=True)
    )
    return mean_temperature.to_series()


def get_observed_scaling_factor_profile(
    ds_obs: xr.Dataset,
    variable: str,
    selected_processes: list[str],
    timezone: str,
) -> pd.Series:
    """Build a normalized scaling-factor series from observed processes."""
    if variable not in ds_obs:
        available_variables = ", ".join(sorted(ds_obs.data_vars))
        raise ValueError(
            f"Observation variable {variable!r} not found in dataset. "
            f"Available variables: {available_variables}"
        )

    data_array = ds_obs[variable]

    process_dim = f"process_{variable.lower()}"
    available_processes = set(data_array[process_dim].astype(str).values.tolist())
    missing_processes = [
        process for process in selected_processes if process not in available_processes
    ]
    if missing_processes:
        raise ValueError(
            f"Processes {missing_processes!r} not found for observation variable {variable!r}."
        )

    selected_data = data_array.sel({process_dim: selected_processes})
    # Scaling factor over each process first
    scaling_factors = selected_data / selected_data.mean(dim="time", skipna=True)
    median_scaling_factor = scaling_factors.median(dim=process_dim, skipna=True)
    # Average the median scaling factor to be one
    mean_scaling_factor = median_scaling_factor / median_scaling_factor.mean(dim="time", skipna=True)
    return mean_scaling_factor.to_series().tz_localize("UTC").tz_convert(timezone)


def match2obs_scaling_factors(
    config_source_groups: SourceGroupsConfig,
    config_emission_profiles: EmissionProfilesConfig,
    ds_obs: xr.Dataset,
    timezone: str,
) -> pd.DataFrame:
    """Calculate the scaling factors for the emissions based on the profiles.


    :return: DataFrame with the scaling factors for each sector (columns) and time.
    """
    # Load the timeseries
    series = {}

    logger = logging.getLogger("pygg.match2obs.scaling_factors")

    logger.info("Calculating scaling factors for emission profiles.")
    logger.info(f"Using emission profiles from {config_emission_profiles=}")

    sectors = set(config_source_groups.mapping.values())
    sectors.update(config_emission_profiles.named_profiles.keys())

    obs_time = ds_obs.time.to_index()
    # Observations are in UTC, but the scaling factors should be in the timezone selected.
    obs_time = obs_time.tz_localize("UTC").tz_convert(timezone)
    start_end_times = (obs_time.min(), obs_time.max())
    logger.info(f"Using start and end times from observations: {start_end_times=}")

    cached_vprm_files: dict[str, pd.DataFrame] = {}

    yaml_dir = config_emission_profiles.yml_dir

    for sector in sectors:
        sector_config = config_emission_profiles.named_profiles.get(
            sector, YamlProfileConfig(yaml=f"{sector}.yaml")
        )

        match sector_config:
            case YamlProfileConfig():
                sector_file = yaml_dir / sector_config.yaml
                if not sector_file.is_file():
                    raise ValueError(
                        f"Emission profile YAML file not found: {sector_file}"
                    )

                profiles = from_yaml(sector_file)
                series[sector] = create_scaling_factors_time_serie(
                    *start_end_times,
                    profiles=profiles,
                )

            case HeatingProfilesConfig():
                config_hdd = sector_config.hdd
                temperature_serie = get_observed_temperature_profile(
                    ds_obs,
                    selected_processes=config_hdd.temperature_processes,
                ).tz_localize("UTC").tz_convert(timezone)
                hdd_scalingfactors = create_HDD_scaling_factor(
                    temperature_serie,
                    dhw_profile=from_yaml(yaml_dir / config_hdd.dhw_profile),
                    heating_profile=from_yaml(yaml_dir / config_hdd.heating_profile),
                    dhw_scaling=config_hdd.dhw_scaling,
                    min_heating_T=config_hdd.min_heating_T,
                    inside_T=config_hdd.inside_T,
                )
                series[sector] = hdd_scalingfactors
            case ObservationsEmissionProfileConfig():
                config_obs = sector_config.observations
                series[sector] = get_observed_scaling_factor_profile(
                    ds_obs,
                    variable=config_obs.variable,
                    selected_processes=config_obs.processes,
                    timezone=timezone,
                )
            case VPRMProfileConfig():
                file_path = str(sector_config.file)
                col_name = _VPRM_COLUMN[sector_config.vprm_variable]
                sector_name = sector_config.name or sector

                if file_path not in cached_vprm_files:
                    cached_vprm_files[file_path] = (
                        pd.read_csv(
                            sector_config.file,
                            header=[0, 1],
                            index_col=0,
                            parse_dates=True,
                        )
                        .tz_localize("UTC")
                        .tz_convert(timezone)
                        .loc[slice(*start_end_times)]
                    )

                df_vprm = cached_vprm_files[file_path]
                if (sector_name, col_name) not in df_vprm.columns:
                    raise ValueError(
                        f"Column ({sector_name!r}, {col_name!r}) not found in {sector_config.file}. "
                        f"Available sectors: {df_vprm.columns.get_level_values(0).unique().tolist()}"
                    )

                serie = df_vprm[(sector_name, col_name)].copy()
                # Units for the new vegetation are now areas of 10m * 10m (100m2) with emission rate of 1 kg/h
                # If the full area is covered by vegetation, the emission rate is 1.
                # otherwise, it is the ratio covered by vegetation
                # One area is 1e-2 kg/m2/h
                # vprm is in units umoles/m2/s
                # To match gral we need to multiply by
                # vprm umoles/m2/s * 3600 s/h * (44.01e-9 kg/umoles)
                # Then we need to rescale to the emissions of gral
                serie *= 3600 * 44.01e-9 / 1.0e-2

                series[sector] = serie
            case TimeseriesProfileConfig():
                timeserie_path = sector_config.timeserie
                if not Path(timeserie_path).is_file():
                    timeserie_path = yaml_dir / timeserie_path
                if not Path(timeserie_path).is_file():
                    raise ValueError(
                        f"Timeseries file not found for sector {sector}: {timeserie_path}"
                    )
                # Load the timeseries data
                df_timeserie = pd.read_csv(timeserie_path, parse_dates=True, index_col=0)
                df_timeserie = df_timeserie.tz_localize("UTC").tz_convert(timezone)
                if sector not in df_timeserie.columns:
                    raise ValueError(
                        f"Sector {sector} not found in timeseries file {timeserie_path}. "
                        f"Available sectors: {df_timeserie.columns.tolist()}"
                    )
                # interplate on the observation time index
                df_timeserie = df_timeserie.reindex(obs_time, method=sector_config.interpolation_method)
                series[sector] = df_timeserie[sector]
            case _:
                raise ValueError(
                    f"Unsupported emission profile configuration for sector {sector}: {sector_config}"
                )

    return pd.concat(series, ignore_index=False, axis=1).tz_convert("UTC")
