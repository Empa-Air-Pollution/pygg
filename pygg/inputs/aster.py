"""Aster data.

https://asterweb.jpl.nasa.gov/ 

The aster data can be loaded using the function :func:`load_topo_data`
for the grid of interest. It is then saved in the GGOEM.asc file.

.. note::
    It is not clear how the data was downloaded.
    This implementation is based on the data format from the 
    existing project. 
"""
from __future__ import annotations
import logging
from math import ceil
from os import PathLike
from pathlib import Path

import numpy as np
import xarray as xr

import rioxarray
from rioxarray.merge import merge_arrays

from pygg.grids import GrammGrid

logger = logging.getLogger("pygg.inputs.aster")

# ASTER fixed resolution (m)
ASTER_DXY = 30
# CRS of ASTER data
ASTER_CRS = 4326


def latlon_2_aster_filename(lat: float, lon: float) -> str:
    """Convert lat/lon to ASTER file name.

    Example name: ASTGTM2_N45E009_dem.tif
    """

    lonstr = "E" if lon >= 0 else "W"
    latstr = "N" if lat >= 0 else "S"

    # return "ASTGTM2_" + latstr + "{:02d}".format(lat) + lonstr + "{:03d}".format(lon) + "_dem.tif"
    return f"ASTGTM2_{latstr}{int(lat):02d}{lonstr}{int(lon):03d}_dem.tif"


def smooth_borders(
    aster_array: xr.DataArray, ns: int
) -> tuple[xr.DataArray, float]:
    """Smooth the borders of the ASTER data.

    .. note:: From coli. I don't know what this does in details.
        If someone knows, please add a description.

    :arg aster_array: Data array with the ASTER data.
    :arg ns: Number of cells to smooth.

    :return: Data array with smoothed borders, and the height at the border.
    """

    # Get all the values at the border of the array
    array = aster_array.to_numpy()
    borders = np.concatenate((array[0, :], array[:, 0], array[-1, :], array[:, -1]))
    bordermin = borders.min()

    # Smooth the borders

    if ns < 2:
        print("No smoothing is applied")
        return aster_array, bordermin

    aster_array = aster_array.copy()

    vmin = aster_array.min().values

    # Modifying the array will modify aster_array
    array = aster_array.to_numpy()

    minref = bordermin - (bordermin - vmin) / (ns - 0.5) * (ns - 2)

    # Filling two border lines with minref
    array[:2, :] = minref
    array[:, :2] = minref
    array[-2:, :] = minref
    array[:, -2:] = minref

    # Interpolation on the buffering cells
    # Consecutively, E, S, N, W borders
    dz = (array[ns, :] - array[0, :]) / (ns - 2)
    for k in range(2, ns):
        array[k, :] = minref + (k - 1.5) * dz

    dz = (array[:, ns] - array[:, 0]) / (ns - 2)
    for k in range(2, ns):
        array[:, k] = minref + (k - 1.5) * dz

    dz = (array[-ns - 1, :] - array[-1, :]) / (ns - 2)
    for k in range(2, ns):
        array[-k - 1, :] = minref + (k - 1.5) * dz

    dz = (array[:, -ns - 1] - array[:, -1]) / (ns - 2)
    for k in range(2, ns):
        array[:, -k - 1] = minref + (k - 1.5) * dz

    return aster_array, minref


def _load_topo_data(
    tifs_dir: PathLike, bounds: tuple[float, float, float, float]
) -> xr.DataArray:
    """Load the aster data for the bounds defined in WGS84.

    .. warning:: Legacy function. now we load simply all tifs in the directory.


    :arg tifs_dir: Directory containing the ASTER data.
    :arg bounds: Bounds of the data to load in WGS84.
        (minx, miny, maxx, maxy)

    :return: Data array with the ASTER data.

    """
    tifs_dir = Path(tifs_dir)
    if not tifs_dir.exists():
        raise FileNotFoundError(f"Directory {tifs_dir} does not exist.")

    minx, miny, maxx, maxy = bounds

    aster_filenames = [
        latlon_2_aster_filename(y, x)
        for y in range(int(miny), ceil(maxy))
        for x in range(int(minx), ceil(maxx))
    ]

    # Load the aster files
    logger.info(f"Reading {aster_filenames=} from {tifs_dir=}")
    aster_array = merge_arrays(
        [rioxarray.open_rasterio(tifs_dir / f_name) for f_name in aster_filenames]
    )
    assert aster_array.rio.crs == ASTER_CRS

    return aster_array


