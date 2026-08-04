from __future__ import annotations
from typing import TYPE_CHECKING

import xarray as xr
import numpy as np
from pygg.inputs.stability import (
    Method,
    calculate_stability_letter,
    load_eddy_flux_file,
)

if TYPE_CHECKING:
    from pygg.match2obs.configs import ObservationsConfig


def get_all_processes(
    ds: xr.Dataset,
    list_of_processes: list[str],
    process_name: str = "process",
    ensure_exists: bool = True,
) -> list[str]:
    """Get all processes from a dataset.

    If some processes are given as strings with asterisks,
    e.g. "brei*", then all processes starting with "brei" will be returned.
    """
    processes = []
    for process in list_of_processes:
        if not process.endswith("*"):
            processes.append(process)
            continue
        prefix = process[:-1]
        processes.extend([p for p in ds[process_name].values if p.startswith(prefix)])

    if ensure_exists and len(processes) == 0:
        raise ValueError(
            f"No processes found for {list_of_processes} in {ds[process_name].values}"
        )

    return processes


def load_observations(observations_config: ObservationsConfig) -> xr.Dataset:
    """Load the observations specified in the config."""
    ds = xr.load_dataset(observations_config.sensate_nc)

    trigonometric_angle = np.deg2rad(270 - ds["W_PROV"])
    wind_speed = ds["WS"]
    ds["U"] = wind_speed * np.cos(trigonometric_angle)
    ds["V"] = wind_speed * np.sin(trigonometric_angle)

    # rename variables to match catalogue
    ds = ds.rename(
        {
            "WS": "WIND_SPEED",
            "W_PROV": "WIND_DIR",
        }
    )

    if observations_config.stability_file:
        # Load stability data and merge with observations
        df = load_eddy_flux_file(observations_config.stability_file, quality=1)
        # Put on the same axis
        df = df.reindex(ds["time"])
        ds["stability_letter"] = (
            "time",
            calculate_stability_letter(df["L"].values, method=Method.PHOENICS),
        )
    return ds
