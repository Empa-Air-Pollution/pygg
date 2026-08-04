from pathlib import Path

from pygg.match2obs.configs import CataloguesConfig
from pygg.outputs.catalogue import Catalogues
import xarray as xr
import numpy as np


def load_catalogues(dss_catalogues_config: CataloguesConfig) -> dict[Catalogues, xr.Dataset]:
    """Load the catalogues specified in the config."""

    catalogues = {}

    path_dir = Path(dss_catalogues_config.dir)
    catalogues_path = {
        cat: path_dir / attr
        for cat in Catalogues
        if (attr:= getattr(dss_catalogues_config, cat.value.lower())) is not None
    }

    for cat, catalogue_path in catalogues_path.items():

        ds_cat = xr.load_dataset(catalogue_path)

        if "U" in ds_cat and "V" in ds_cat:
            ds_cat["WIND_SPEED"] = np.hypot(ds_cat["U"], ds_cat["V"])
            # Correctly resolve the wind direction in degrees
            # N = 0, E = 90, S = 180, W = 270
            ds_cat["WIND_DIR"] = (
                270 - np.rad2deg(np.arctan2(ds_cat["V"], ds_cat["U"]))
            ) % 360

        catalogues[cat] = ds_cat

    if not catalogues:
        raise ValueError(
            f"No catalogues were loaded. Please check the config and the paths: {dss_catalogues_config}"
        )
    return catalogues
