"""The buildings are required for the GRAMM model.

Building data is usually quite huge.
Therefore we proceed in two steps:
1. Download the building data from the an api
2. Rasterizing the raw data to the simulation raster

There is also the solution to use data which is already prepared as a tif file.
-> Choosen option for pygg, as api has bad data.

.. warning:: One might have to remove the bridges from the building data.
    The issue is that otherwise the air will not be able to flow
    under the bridges during the simulation.
"""

# Note: the code of this file was adapted already by Gerrit.
# Then coli replaced some parts.

import logging
from os import PathLike
from pathlib import Path

import fiona
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import features
from rasterio.transform import from_bounds

from pygg.grids import BasicGrid

logger = logging.getLogger(__name__)


def gpkgs_to_buildings(
    grid: BasicGrid,
    gpkgs_dir: PathLike,
    out_filepath: PathLike,
) -> np.ndarray:

    files = list(Path(gpkgs_dir).glob("*.gpkg"))
    if len(files) == 0:
        raise FileNotFoundError(f"No .gpkg directory found in {gpkgs_dir}")

    gpkgs = []
    logger.info(f"Reading {len(files)} gpkg files from {gpkgs_dir}")
    for file in files:
        logger.debug(f"Reading {file}")
        try:
            gdf = gpd.read_file(
                file,
                layer="Roof_solid",
                columns=["DACH_MAX", "DACH_MIN"],
            )
        except Exception as e:
            logger.warning(f"Could not read {file}: {e}")
            continue
        gpkgs.append(gdf)

    # Combine all GeoDataFrames into one
    gdf = gpd.GeoDataFrame(pd.concat(gpkgs, ignore_index=True))

    gdf["roof_height"] = (gdf["DACH_MAX"] + gdf["DACH_MIN"]) / 2.0

    # Raster shape
    out_shape = grid.shape

    # Arguments for the rasterization
    kwargs = dict(
        out_shape=out_shape, fill=0, transform=from_bounds(*grid.bounds, *out_shape)
    )

    logger.info(f"Rasterizing {len(gdf)} buildings to grid {grid}")
    # We do an average from the minimum and maximum heights of each shape
    burned = features.rasterize(shapes=zip(gdf.geometry, gdf["roof_height"]), **kwargs)

    # Use negative value for absolute height of buildings
    altitude = -np.round(burned, 1)
    altitude[altitude == 0] = np.nan

    write_building_heights(grid, altitude, out_filepath, mode="w")

    return out_filepath


def shapefile_to_grid(
    grid: BasicGrid,
    input_filename: PathLike,
) -> np.ndarray:
    """Convert building data from shape file to a raster on the grid.

    The shape file must contain the building information in the following columns:
    - HRELMIN: minimum height of the building
    - HRELMAX: maximum height of the building

    Parameters
    ----------
    grid:
        The grid on which the buildings are rasterized
    input_filename:
        The path to the shape file

    Returns
    -------
    heights
        The rasterized buildings heights


    """
    # Read the file
    gdf: gpd.GeoDataFrame = gpd.read_file(input_filename)

    # Project to the grid
    gdf = gdf.to_crs(grid.crs)

    # Raster shape
    out_shape = grid.shape

    # Arguments for the rasterization
    kwargs = dict(
        out_shape=out_shape, fill=0, transform=from_bounds(*grid.bounds, *out_shape)
    )

    # We do an average from the minimum and maximum heights of each shape
    burned_min = features.rasterize(shapes=zip(gdf.geometry, gdf["HRELMIN"]), **kwargs)
    burned_max = features.rasterize(shapes=zip(gdf.geometry, gdf["HRELMAX"]), **kwargs)
    return (burned_max + burned_min) / 2


def prepare_raster_buildings(
    grid: BasicGrid, input_filename: PathLike, filepath: PathLike, mode="a"
):
    """
    Prepare GRAL building file from GEO tiff (as provided by the canton of Zurich)
    """
    if not Path(input_filename).is_file():
        raise FileNotFoundError(f"Input file {input_filename} not found.")
    # Project building raster to GRAL grid
    src = rasterio.open(input_filename)
    dst = np.zeros((grid.ny, grid.nx))
    rasterio.warp.reproject(
        src.read(),
        dst,
        src_crs=src.crs,
        src_transform=src.transform,
        # No data in the raster means no building
        src_nodata=src.nodata,
        dst_nodata=np.nan,
        dst_crs=grid.crs,
        dst_transform=grid.get_transform(),
        dst_resolution=(grid.dy, grid.dx),
    )

    # Flip up-down, mask and round
    heigths = np.flipud(dst)
    heigths = np.transpose(heigths)

    heigths[heigths == 0] = np.nan
    heigths = np.round(heigths.astype(float), 1)

    # Writing the output raster for GRAL
    write_building_heights(grid, heigths, filepath, mode=mode)

    return heigths


def read_building_heights(filename, grid, mode="array") -> np.ndarray:
    """Read the file with the building heights for GRAL.

    The file contains each building, with their position and
    their height.
    You can load the data, as an array or as a list of buildings.
    this can be selected by specifying the parameter "mode"
    """
    x, y, _, h = np.loadtxt(filename, delimiter=",", unpack=True)

    if mode == "points":
        return x, y, h

    # Keeping only building within the GRAL domain
    mask = (x >= grid.xmin) & (x <= grid.xmax)
    mask &= (y >= grid.ymin) & (y <= grid.ymax)

    i, j = grid.get_index(x[mask], y[mask])

    # Filling a building array with building heights
    building_heights = np.full(grid.shape, np.nan, dtype=float)
    building_heights[i, j] = h[mask]

    return building_heights


def write_building_heights(
    grid: BasicGrid, heigths: np.ndarray, filepath: PathLike, mode="w"
) -> Path:
    """Save the heights of the buildings as the GRAL input file.

    It is used to define grid cells in the microscale model of GRAL, which are blocked. Each grid
    cell containing one (or more) of the listed coordinates in building.dat is blocked and treated
    as obstacle.

    The structure of the file is as follows:
    1st column: x-coordinate in [m]
    2nd column: y-coordinate in [m]
    3rd column: lower z-coordinate in [m] (currently not used; buildings reach always the
    ground, therefore, structures such as bridges cannot be modelled)
    4th column: height in [m] of a building. All grid cells up to this height are blocked. The
    height of the grid-cell centre determines whether a grid cell is blocked or not.
    Negative values are absolute eleveation, and positive are height above ground.
    """

    logger.info(f"Writing building heights to {filepath}")

    # Writing the output raster for GRAMM/GRAL
    xmesh, ymesh = grid.get_center_mesh()
    mask = np.isfinite(heigths)

    values = np.transpose(
        [xmesh[mask], ymesh[mask], np.zeros(mask.sum()), heigths[mask]]
    )

    filepath = Path(filepath)
    if filepath.is_dir():
        filepath = filepath / "buildings.dat"
    filepath.parent.mkdir(exist_ok=True, parents=True)

    with open(filepath, mode) as out_file:
        np.savetxt(out_file, values, fmt="%s", delimiter=", ")

    return filepath


if __name__ == "__main__":

    # Example of usage
    buildings3d_gpkgs = (
        "/capstor/store/cscs/c2sm/amrs/gg/zurich/buildings/swissbuildings3D_2019"
    )

    gpkgs = list(Path(buildings3d_gpkgs).glob("*.gdb"))

    # List layers
    layers = fiona.listlayers(gpkgs[0])
    print(layers)

    gdf = gpd.read_file(
        gpkgs[0],
        # layer="Building_solid",
        layer="Roof_solid",
        engine="fiona",
        columns=["DACH_MAX", "DACH_MIN"],
    )
    print(gdf.head())
    print(gdf)
    print(len(gdf))
    for col in gdf.columns:
        print(col, gdf[col].dtype)

    first_object_gdf = gdf.iloc[0]
    # make a grid around the first building
    grid = BasicGrid(
        xmin=first_object_gdf.geometry.bounds[0] - 100,
        xmax=first_object_gdf.geometry.bounds[2] + 100,
        ymin=first_object_gdf.geometry.bounds[1] - 100,
        ymax=first_object_gdf.geometry.bounds[3] + 100,
        nx=50,
        ny=50,
        crs=gdf.crs,
    )

    # Raster shape
    out_shape = grid.shape

    # Arguments for the rasterization
    kwargs = dict(
        out_shape=out_shape, fill=0, transform=from_bounds(*grid.bounds, *out_shape)
    )

    # We do an average from the minimum and maximum heights of each shape
    burned = features.rasterize(
        shapes=zip(gdf.iloc[[0]].geometry, gdf["DACH_MAX"].iloc[[0]]), **kwargs
    )
