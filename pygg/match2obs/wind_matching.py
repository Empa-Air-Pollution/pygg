import logging

import numpy as np
import pandas as pd
import xarray as xr

from pygg.match2obs import (
    calculate_score,
    get_mask_invalid_irradiation,
    get_mask_invalid_stability,
    get_mask_invalid_wind,
    smooth_scoring,
)
from pygg.match2obs.configs import WindMatchingConfig
from pygg.outputs.catalogue import WIND_CATALOGUE_FROM_MODEL, Catalogues


def match2obs_wind(
    config: WindMatchingConfig,
    dss_catalogues: dict[Catalogues, xr.Dataset],
    ds_obs: xr.Dataset,
    df_meteopgt: pd.DataFrame,
):

    logger = logging.getLogger("pygg.match2obs.wind_matching")

    catalogue_wind = WIND_CATALOGUE_FROM_MODEL.get(config.model)
    ds_cat_wind = dss_catalogues[catalogue_wind]
    # Get the process ids from the catalogue
    processes = (
        ds_obs["process_id"].sel(process=ds_cat_wind["process"].values).to_series()
    )
    # Replace windspeed by wind
    processes.index = processes.index.str.replace("|ws|", "|wind|")

    # Wind matching
    params_wind_matching = ["U", "V", "WIND_SPEED", "WIND_DIR"]
    if "stability_letter" in ds_obs:
        params_wind_matching.append("stability_letter")

    ds_obs_wind = (
        ds_obs[params_wind_matching]
        .sel(process_wind=processes.index)
        .rename_dims({"process_wind": "process"})
    )

    # Remove the nan values and times where we cannot perform matching
    available_winds = (~ds_obs_wind["WIND_SPEED"].isnull()).sum("process")
    valid_times = available_winds >= config.minimum_stations
    ds_obs_wind = ds_obs_wind.loc[{"time": valid_times}]

    # TODO: invalidated observations based on the deployements of the processes

    ds_scores = calculate_score(
        ds_cat_wind.reset_index("process"),
        ds_obs_wind,
        algorithm=config.algorithm,
        **config.algorithm_parameters,
    )

    logger.info(f"Calculated scores for wind matching: {ds_scores}")

    if config.smoothing_window:
        ds_scores = smooth_scoring(ds_scores, smooth_window=config.smoothing_window)

    # Max score will be used to invalidate times in the catalogue that cannot be matched to observations (e.g. due to missing data)
    max_score = ds_scores.max().item()

    if config.radiation_filter:
        # Mean over stations
        average_rad = ds_obs["RAD"].sel(time=ds_scores["time"]).mean("process_rad")
        mask_invalid_irradiation = get_mask_invalid_irradiation(
            average_rad, df_meteopgt
        )
        ds_scores = ds_scores.where(~mask_invalid_irradiation, max_score)

    if config.wind_filter:
        process_average_wind = config.wind_filter_process
        if process_average_wind is None:
            raise ValueError(
                "process_average_wind must be specified when wind_filter is True"
            )
        average_wind = ds_obs_wind["WIND_SPEED"].sel(process_wind=process_average_wind)
        # drop the coordinates that are not required anymore (except time)
        average_wind = average_wind.drop(
            [coord for coord in average_wind.coords if coord != "time"]
        )

        mask_invalid_wind = get_mask_invalid_wind(average_wind, df_meteopgt)
        # Apply the max score where it should not be valid
        ds_scores = ds_scores.where(~mask_invalid_wind, max_score)

    if config.stability_filter:
        # Invalidate when the letter is not the same
        mask_invalid_stability = get_mask_invalid_stability(
            ds_obs_wind,
            df_meteopgt,
            distance=config.stability_filter_distance,
        )

        ds_scores = ds_scores.where(~mask_invalid_stability, max_score)

    # Get the times invalid where we did not pass any filter
    invalid_times = ds_scores.min("weather_situation") == max_score
    logger.info(
        f"Invalid times after applying filters: {invalid_times.sum().item()} out of {ds_scores.sizes['time']}"
    )

    ds_scores = ds_scores.where(~invalid_times)

    # Now that we have the scores, we can specify how to match the weather situations to the observations

    # For each time, apply argsort the scores along the weather_situation dimension
    argsorted_situations = xr.apply_ufunc(
        np.argsort,
        ds_scores,
        input_core_dims=[["weather_situation"]],
        output_core_dims=[["weather_situation"]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[int],
    )
    # Modifiy the weather_situation coordinates as now it is the rank
    ranks = np.arange(0, ds_scores["weather_situation"].size)
    ranks = argsorted_situations.assign_coords({"weather_situation": ranks}).rename(
        {"weather_situation": "rank"}
    )
    # Map from ranking (index start at 0) to weather_situation(index start at one and could possibly have gaps or other isues)
    sorted_situations = argsorted_situations["weather_situation"][ranks]
    # Also change the name of the data variable
    sorted_situations.name = "sorted_situations"

    # Apply the match2obs to the wind
    best_situation = sorted_situations.isel(
        rank=slice(0, config.n_best_situations)
    )  # #use isel to select first (0) to nth-1 element => if N_BEST_SITUATIONS=5: 5 best ranks selected when using .isel (but one more when using .sel!)
    # Now we have the best situation for each time, (the axis is now weater situation)
    ds_best_situations = ds_cat_wind.sel(weather_situation=best_situation)
    # Add the stability classes and values
    ds_best_situations = ds_best_situations.assign(stability=df_meteopgt["stability"])
    ds_best_situations = ds_best_situations.assign(
        stability_classes=ds_best_situations["stability"].sel(
            situation_id=ds_best_situations["weather_situation"]
        )
    )
    # Calculate the mean over the first ranks (the best situations)
    ds_best_situation = ds_best_situations.mean("rank")
    # Calculate the standard deviation over the first ranks (the best situations)
    ds_best_situation_std = ds_best_situations.std("rank")

    ## a mean of the wind direction makes no sense, recompute WIND_DIR from mean U and mean V:
    ds_best_situation["WIND_DIR"] = (
        270 - np.rad2deg(np.arctan2(ds_best_situation["V"], ds_best_situation["U"]))
    ) % 360
    # TODO correct std of wind_dir?
    ds_best_situation_std["WIND_DIR"] = (
        270
        - np.rad2deg(np.arctan2(ds_best_situation_std["V"], ds_best_situation_std["U"]))
    ) % 360

    dims = ("time", "process_wind")
    ds_wind_export = xr.Dataset(
        data_vars={
            "wind_speed_observed": (dims, ds_obs_wind["WIND_SPEED"].values),
            "wind_speed_simulated": (dims, ds_best_situation["WIND_SPEED"].values),
            "wind_dir_observed": (dims, ds_obs_wind["WIND_DIR"].values),
            "wind_dir_simulated": (dims, ds_best_situation["WIND_DIR"].values),
            "stability_simulated": (
                ("time",),
                ds_best_situation["stability_classes"].values,
            ),
            "weather_situations_used": (
                ("time", "situation_rank"),
                best_situation.values,
            ),
            # "match2obs_score": (dims, ds_scores.min("weather_situation").values),
        },
        coords={
            "time": ds_obs_wind["time"].values,
            "process_wind_str": (("process_wind",), ds_obs_wind["process_wind"].values),
        },
    )
    if "stability_letter" in ds_obs_wind:
        ds_wind_export = ds_wind_export.assign(
            stability_observed=ds_obs_wind["stability_letter"].broadcast_like(
                ds_obs_wind["WIND_SPEED"]
            )
        )

    return ds_wind_export
