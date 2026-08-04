"""Background CO2 extraction for match2obs.


Author: Dominik Brunner
Modified by: Leonie Bernet, Lionel Constantin
"""

from __future__ import annotations

import logging
from enum import StrEnum, auto
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr
from suntime import Sun

from pygg.match2obs.observations import get_all_processes

if TYPE_CHECKING:
    from pygg.match2obs.configs import BackgroundConfig

logger = logging.getLogger(__name__)


class Background(StrEnum):
    """Enum for the different types of CO2 background."""

    # Mean background from all configured processes.
    PROCESS_MEAN = auto()

    # Mean background from various background sites according to wind direction.
    LOCALIZED_MEAN = auto()

    # Single site as as background during day, MEAN during night, with smooth transition.
    SITE_COMBINED = auto()


class ProcessesMergeMethod(StrEnum):
    """How to merge multiple processes into a single time series."""

    # Arithmetic mean over all available processes at each timestep.
    MEAN = auto()

    # Take the first process value; if NaN, fallback to the next process, etc.
    FIRST_NOT_NA = auto()


def merge_processes(
    da: xr.DataArray,
    process_dim: str,
    merge_method: ProcessesMergeMethod,
) -> xr.DataArray:
    """Merge processes according to the configured merge method."""
    match merge_method:
        case ProcessesMergeMethod.MEAN:
            return da.mean(process_dim)
        case ProcessesMergeMethod.FIRST_NOT_NA:
            return da.bfill(process_dim).isel({process_dim: 0}, drop=True)
        case _:
            raise NotImplementedError(f"Unknown merge method: {merge_method}.")


def _plot_for_background(
    ds_obs: xr.Dataset,
    processes_co2: list[str],
    out_file: Path,
    da_weights: xr.DataArray | None = None,
    da_specific: xr.DataArray | None = None,
):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        figsize=(10, 5), layout="constrained", nrows=2, sharex=True
    )
    ax_co2, ax_weights = axes
    for process in processes_co2:
        ax_co2.plot(
            ds_obs["time"].values,
            ds_obs["CO2"].sel({"process_co2": process}).values,
            label=process,
        )
        if da_weights is None:
            continue

        if "process" in da_weights.dims:
            weights = da_weights.sel({"process": process})
        else:
            weights = da_weights
        ax_weights.plot(
            da_weights["time"].values,
            weights.values,
            label=process,
        )
    if da_specific is not None:
        ax_co2.plot(
            da_specific["time"].values,
            da_specific.values,
            label="specific background",
            color="black",
            linestyle="--",
        )
    ax_co2.set_title("CO2 concentrations at background sites")
    axes[-1].set_xlabel("Time")
    ax_co2.set_ylabel("CO2 concentration (ppm)")
    ax_weights.set_ylabel("Weight (unitless)")
    ax_co2.legend()
    fig.savefig(out_file)


def average_background_co2(ds_obs: xr.Dataset, processes: list[str]) -> xr.DataArray:
    """Average the CO2 background from the given processes."""
    background = ds_obs["CO2"].sel(process_co2=processes)
    return background.mean("process_co2").squeeze(drop=True).rename("background")


def get_background_co2_series(
    ds_obs: xr.Dataset,
    config: BackgroundConfig,
) -> xr.DataArray:
    """Return the background CO2 time series for configured process(es)."""

    background_processes = get_all_processes(
        ds_obs, config.background_processes, process_name="process_co2"
    )

    if config.specific_background_processes is not None:
        specific_background_processes = get_all_processes(
            ds_obs,
            config.specific_background_processes,
            process_name="process_co2",
        )
    else:
        specific_background_processes = None

    logger.info(f"Using background processes: {background_processes}")
    if config.background_wind_processes is not None:
        wind_processes = get_all_processes(
            ds_obs,
            config.background_wind_processes,
            process_name="process_wind",
        )
    else:
        wind_processes = None

    if (
        config.reference_process is not None
        and config.reference_process not in ds_obs["process_co2"].values
    ):
        raise ValueError(
            f"Reference process {config.reference_process} not found in dataset. "
            f"Available processes: {ds_obs['process_co2'].values}"
        )

    match config.background_method, wind_processes, config.reference_process, specific_background_processes:
        case Background.PROCESS_MEAN, *_:
            return average_background_co2(ds_obs, background_processes)

        # Handle missing values
        case Background.LOCALIZED_MEAN | Background.SITE_COMBINED as method, None, *_:
            raise ValueError(
                f"background_wind_process must be provided for `{method}` background method."
            )

        case Background.LOCALIZED_MEAN | Background.SITE_COMBINED as method, _, None, _:
            raise ValueError(
                f"reference_process must be provided for `{method}` background method."
            )
        case Background.SITE_COMBINED as method, _, _, None:
            raise ValueError(
                f"specific_background_processes must be provided for `{method}` background method."
            )

        case Background.LOCALIZED_MEAN, processes_wind, ref_process, _:

            return create_background_localized(
                ds_obs,
                processes_co2=background_processes,
                processes_wind=processes_wind,
                wind_merge_method=config.background_wind_processes_merge_method,
                reference_process=ref_process,
                out_dir=config.out_dir,
            )

        case (
            Background.SITE_COMBINED,
            processes_wind,
            ref_process,
            specific_background_processes,
        ):
            return compute_background_combined(
                ds_obs,
                processes_co2=background_processes,
                processes_co2_specific=specific_background_processes,
                processes_wind=processes_wind,
                wind_merge_method=config.background_wind_processes_merge_method,
                reference_process=ref_process,
                out_dir=config.out_dir,
            )

        case unknown_method, *_:
            raise NotImplementedError(
                f"Background method `{unknown_method}` not implemented."
            )


def get_sunrise_sunset(time_array, lat: float = 47.37174, lon: float = 8.54226):
    """Get a dataframe with sunrise and sunset time of the day for each timestep of time_array"""
    sun_local = Sun(lat, lon)

    to_pydatetime_list = lambda x: [pd.Timestamp(t).to_pydatetime() for t in x.values]
    time_list = to_pydatetime_list(time_array)
    sunrise_times = [sun_local.get_sunrise_time(t) for t in time_list]
    sunset_times = [sun_local.get_sunset_time(t) for t in time_list]

    # make a pandas dataframe with sunrise and sunset times for each timestep
    # set time as index
    df_suntime = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(time_array)))
    df_suntime["time"] = [t.time() for t in df_suntime.index]
    df_suntime["time_sunrise"] = [t.time() for t in sunrise_times]
    df_suntime["time_sunset"] = [t.time() for t in sunset_times]
    df_suntime["is_day"] = (df_suntime["time"] > df_suntime["time_sunrise"]) & (
        df_suntime["time"] < df_suntime["time_sunset"]
    )
    return df_suntime


def get_sites_angles_and_weights(
    ds_obs: xr.Dataset, processes: list[str], reference_process: str
) -> xr.DataArray:
    """
    Calculate wind direction  compared to the
    """

    # We construct a background time series with regular hourly timesteps by averaging Breite, Lägern and Beromünster
    # with weights corresponding to the distance of the actual wind angle to the angle
    # at which a given station is ideally upwind of Zurich
    # Coordinates:
    ds_obs_this = ds_obs.sel({"process": processes})
    x = ds_obs_this["x"]
    y = ds_obs_this["y"]

    # Reference coordinate: Zurich
    ref_x = ds_obs.sel({"process": reference_process})["x"].values
    ref_y = ds_obs.sel({"process": reference_process})["y"].values

    # Located East of the reference -> negative wind directions
    site_angles = xr.where(x < ref_x, 90.0, 270.0) - np.rad2deg(
        np.arctan((x - ref_x) / (y - ref_y))
    )

    return site_angles


def create_background_localized(
    ds_obs: xr.Dataset,
    processes_co2: list[str],
    processes_wind: list[str],
    wind_merge_method: ProcessesMergeMethod,
    reference_process: str,
    out_dir: PathLike | None = None,
):
    """Create a background time series based on weighted with the wind direction"""

    # we can try to use wind measurements at Breite to determine the general flow siutation
    logger.info(f"Using wind processes: {processes_wind}")

    u = merge_processes(
        ds_obs["U"].sel({"process_wind": processes_wind}),
        process_dim="process_wind",
        merge_method=wind_merge_method,
    )
    v = merge_processes(
        ds_obs["V"].sel({"process_wind": processes_wind}),
        process_dim="process_wind",
        merge_method=wind_merge_method,
    )
    da_wind_dir = (270.0 - np.rad2deg(np.arctan2(v, u))) % 360

    logger.debug(f"da_wind_dir shape: {da_wind_dir.shape}, {da_wind_dir=}")

    da_co2 = ds_obs["CO2"].sel({"process_co2": processes_co2})

    # Get the angles of the background sites relative to the reference site
    sites_angles = get_sites_angles_and_weights(
        ds_obs, processes_co2, reference_process=reference_process
    )

    width = 30  # width (1 sigma) of the gaussian weights in degrees

    logger.debug(f"{sites_angles=}, {da_wind_dir=}, {width=}")
    # compute weights for the three stations and sum of weights
    # formula for a gaussian is exp(-x^2/(2*sigma^2)
    da_weights = np.exp(
        -np.square(
            np.minimum(
                np.abs(da_wind_dir - sites_angles),
                np.abs(da_wind_dir - 360.0 - sites_angles),
            )
        )
        / (2 * width**2)
    )
    logger.debug(f"{da_weights=}\n{da_co2=}\n{da_wind_dir=}")
    if out_dir is not None:
        _plot_for_background(
            ds_obs,
            processes_co2,
            out_file=out_dir / "background_sites_co2.png",
            da_weights=da_weights,
        )

    # Rename the dim to co2
    da_weights = da_weights.rename({"process": "process_co2"})

    da_weights = xr.where(da_co2.notnull(), da_weights, 0.0)

    # weighted mean concentration
    da_weights_sum = da_weights.sum("process_co2")
    da_bg = (da_co2 * da_weights) / da_weights_sum

    da_bg = da_bg.sum("process_co2").rename("background")

    # Remove the nan values when we have not wind
    da_bg = xr.where(da_weights_sum > 0, da_bg, np.nan)

    return da_bg


def compute_background_combined(
    ds_obs: xr.Dataset,
    processes_co2: list[str],
    processes_co2_specific: list[str],
    processes_wind: list[str],
    wind_merge_method: ProcessesMergeMethod,
    reference_process: str,
    out_dir: PathLike | None = None,
):
    """Compute a background time series that is a combination of a site-specific background during the day and a mean background during the night, with a smooth transition between the two."""
    # Check background requirements
    bg_mean = create_background_localized(
        ds_obs,
        processes_co2=processes_co2,
        processes_wind=processes_wind,
        wind_merge_method=wind_merge_method,
        reference_process=reference_process,
        out_dir=out_dir,
    )

    bg_specific = average_background_co2(
        ds_obs,
        processes=processes_co2_specific,
    )

    ds_ref = ds_obs.sel({"process": reference_process})

    # check sunrise and sunset to decide when to transit to night-background
    df = get_sunrise_sunset(
        ds_obs["time"], lat=ds_ref["lat"].values, lon=ds_ref["lon"].values
    )

    # Build full datetime using index date and time
    dates = pd.to_datetime(df.index.date)
    df["sunrise_dt"] = dates + pd.to_timedelta(df["time_sunrise"].astype(str))
    df["sunset_dt"] = dates + pd.to_timedelta(df["time_sunset"].astype(str))

    # Apply shifts to define day period
    start_after_sunset, stop_after_sunrise = 1, 1
    df["sunset_shift"] = df["sunset_dt"] + pd.Timedelta(hours=start_after_sunset)
    df["sunrise_shift"] = df["sunrise_dt"] + pd.Timedelta(hours=stop_after_sunrise)

    # Sigmoid smoothing function
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    transition_hours = 2  # width of transition
    scale = 1.5  # steepness of sigmoid

    # Distance from transitions (in hours)
    delta_sunrise = (df.index - df["sunrise_shift"]) / pd.Timedelta(hours=1)
    delta_sunset = (df["sunset_shift"] - df.index) / pd.Timedelta(hours=1)

    # Smooth weights
    w_sunrise = sigmoid((delta_sunrise - transition_hours / 2) * scale)
    w_sunset = sigmoid((delta_sunset - transition_hours / 2) * scale)

    # Combine daytime (mean) and nighttime (site) background
    w = np.minimum(w_sunrise, w_sunset).clip(0, 1).values

    logger.debug(f"{w=}")
    logger.debug(f"{bg_mean=}")
    logger.debug(f"{bg_specific=}")
    # Final smooth combination
    background_conc = w * bg_mean + (1 - w) * bg_specific

    if out_dir is not None:
        _plot_for_background(
            ds_obs,
            processes_co2,
            out_file=out_dir / "background_combined.png",
            da_weights=xr.DataArray(w, dims=["time"], coords={"time": df.index}),
            da_specific=bg_specific,
        )

    logger.debug(f"{background_conc=}")

    return background_conc


# Run the function if main is executed
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from pygg.match2obs.configs import BackgroundConfig
    from pygg.match2obs.observations import load_observations
    from pygg.match2obs.configs import ObservationsConfig

    plt.switch_backend("Agg")  # Use a non-interactive backend for plotting

    logging.basicConfig(
        level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    data_dir = Path("/capstor/store/cscs/c2sm/amrs/gg/zurich")
    save_dir = Path("/capstor/scratch/cscs/lconstan/gg/plots/background")
    save_dir.mkdir(parents=True, exist_ok=True)

    ds_obs = load_observations(
        ObservationsConfig(
            sensate_nc=data_dir
            / "measurements_data"
            / "sensate_export_gg_empa_august2024.nc",
        )
    )
    # create_mean_background_co2(carbosense_data, data_dir, save_dir, save_file=True)

    ## Plot example of different background mehtods
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")

    for BACKGROUND_TYPE in Background:
        config = BackgroundConfig(
            background_method=BACKGROUND_TYPE,
            background_processes=[
                "brei*",  # Breite
                "lae*",  # Lägern
                "brm*",  # Beromünster
            ],
            background_wind_processes=["brm*"],
            background_wind_processes_merge_method=ProcessesMergeMethod.FIRST_NOT_NA,
            reference_process="zue_20220704|co2|zicosm",  # Zurich Kaserne
            specific_background_processes=["zhbr*"],
            out_dir=save_dir,
        )
        background_conc = get_background_co2_series(
            ds_obs,
            config=config,
        )
        ax.plot(
            background_conc.time, background_conc.values, label=BACKGROUND_TYPE.name
        )

    ax.legend()
    # set x-axis limites to specific dates
    # plt.xlim("2023-06-11", "2023-06-17") # EXAMPLE PERIOD
    # ax.set_xlim(datetime(2024, 8, 25), datetime(2024, 9, 2))  # EXAMPLE PERIOD
    # adapt y-axis limits to the zoomed period
    # plt.ylim(400, 460)
    fig.savefig(out_dir := (save_dir / "example_bckgr_methods.png"))
    logger.info(f"Saved example background methods plot to {out_dir}")
