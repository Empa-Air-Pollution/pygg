"""The catalogue is the collection of the winds and concentrations at the station locations.


Currently pygg can generate 3 kinds of catalogue.

* gramm winds
* gral winds (from the flow fields)
* concentration fields

The data from the catalogue for the winds is a 2-D array of dimensions:
(n_stations, n_weather_situations)
containing the wind speeds 
the data for concentration is a 3-D array of dimensions:
(n_stations, n_weather_situations, n_sourcegroups)

"""
from __future__ import annotations
from enum import Enum, auto
import logging
from pathlib import Path
from os import PathLike
import time
from typing import Callable
from pygg.outputs.geometries import read_gral_geometries_txt
from pygg.utils import Model

import xarray as xr
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from pygg.utils import fields_to_xarray
from pygg.grids import BasicGrid, GrammGrid, GralGrid
from pygg.run.utils import RunFiles
from pygg.run.gramm import GrammRunFiles
from pygg.run.gral import GralRunFiles

from pygg.load.ggeom import read_ggeom_asc

from pygg.outputs.utils import extract_at_stations, get_mask_stations_in_grid_bound
from pygg.outputs.wind import available_wind_fields, read_wind_gff, read_wind_wnd
from pygg.inputs.meteo import read_meteopgt
from pygg.outputs.concentrations import read_3d_con


class Catalogues(Enum):
    GRAMM_WINDS = auto()
    GRAL_WINDS = auto()
    GRAL_CONCS = auto()


GRAL_CATALOGUES = [Catalogues.GRAL_WINDS, Catalogues.GRAL_CONCS]
WIND_CATALOGUES = [Catalogues.GRAL_WINDS, Catalogues.GRAMM_WINDS]

MODEL_FROM_CATALOGUE: dict[Catalogues, Model] = {
    Catalogues.GRAMM_WINDS: Model.GRAMM,
    Catalogues.GRAL_WINDS: Model.GRAL,
    Catalogues.GRAL_CONCS: Model.GRAL,
}


def raise_catalogue_error(catalogue: Catalogues):
    if not isinstance(catalogue, Catalogues):
        raise TypeError(f'{catalogue=} given as input is not of type "Catalogues" ')
    raise NotImplementedError(
        f"Something was not implmemented for {catalogue=}"
        "Please check the code to understand why."
    )


def generate_catalogue(
    catalogue: Catalogues,
    run_dir: PathLike,
    df_sites: pd.DataFrame,
    weather_situations: list[int] = None,
    catalogue_nc_file: PathLike | None = None,
    files_dir: PathLike | None = None,
    source_groups: list[int] | None = None,
) -> xr.DataArray:
    """Generate the catalogue of winds from GRAL.


    GRAL generates flow fields.
    The Gral Grid for winds is starting on the lowest topography altitude.
    Flow fields in regions where buildings are located are 0.


    TODO: use the offset information from conc vs wind, because at the
    moment it is not used.

    :arg catalogue: The catalogue that should be plotted
    files_dir: alternative way to specify the directory with the files.
    :arg source_groups: For concentrations, alternatively we can specify
        only a substed of source groups that should be compouted instead of
        all the ones specified for the simulation in the grid file.
    """
    logger = logging.getLogger(f"pygg.outputs.generate_catalogue.{catalogue}")

    run_dir = Path(run_dir)

    # Read files and grids
    if catalogue in GRAL_CATALOGUES:
        files = GralRunFiles(run_dir)
        grid = GralGrid.from_gral_rundir(files.run_dir)
        if catalogue == Catalogues.GRAL_WINDS:
            files_extension = ".gff"
        elif catalogue == Catalogues.GRAL_CONCS:
            files_extension = ".con"
            if source_groups is None:
                # Read the simulated source groups
                source_groups = grid.sourcegroups
        else:
            raise_catalogue_error(catalogue)
    elif catalogue == Catalogues.GRAMM_WINDS:
        files = GrammRunFiles(run_dir)
        grid = GrammGrid.from_geb(files.grid_geb)
        files_extension = ".wnd"
    else:
        raise_catalogue_error(catalogue)

    if catalogue_nc_file is None:
        # Use the default location
        catalogue_nc_file = files.catalogue_nc

    df_meteopgt = read_meteopgt(files.meteopgt)
    if not weather_situations:
        # Take all of the weather conditions
        weather_situations = df_meteopgt.index.to_list()

    extracted_das = {}
    x = df_sites["x"]
    y = df_sites["y"]
    if catalogue in WIND_CATALOGUES:
        # Apply the offset
        x += df_sites["dx"]
        y += df_sites["dy"]

    mask = get_mask_stations_in_grid_bound(
        x,
        y,
        grid,
    )
    if not any(mask):
        raise ValueError(
            "No sites found in gral domain. Check stations locations with respect to"
            " domain and the CRS you use."
        )
    # for the altitude in the gral flow fields,
    # we need to use the information on gral geometry

    if catalogue in GRAL_CATALOGUES:
        geometry_file = files.run_dir / "GRAL_geometries.txt"
        if not geometry_file.is_file():
            # Geometry file should be found in the first weather simulation folder
            geometry_file = files.dir_simu(1) / "GRAL_geometries.txt"
        ds_geom = fields_to_xarray(
            read_gral_geometries_txt(geometry_file),
            grid,
            is_2d=True,
        )
    # Find the ground level in the gramm wind fields domain
    index_x, index_y = grid.get_index(x.loc[mask], y.loc[mask])
    selectors = {
        "x": xr.DataArray(
            index_x,
            coords={"station": df_sites.loc[mask, "id"]},
            dims="station",
        ),
        "y": xr.DataArray(
            index_y,
            coords={"station": df_sites.loc[mask, "id"]},
            dims="station",
        ),
    }

    if catalogue in GRAL_CATALOGUES:
        # Minimum altitude in the grid
        gral_min_alt = ds_geom["ahk"].min().data
        # Find the height of the ground surface that was used in simulation
        gral_surface_height = ds_geom["ahk"].isel(selectors) - gral_min_alt
        # find the gral height of the grid cell containing the station
        gral_buildings_height = ds_geom["building_heights"].isel(selectors)
        # Altutude of the ground
        gral_ground_level = gral_surface_height - gral_buildings_height
        # Make sure that sites wont be inside buildings (concentrations and winds will be 0)
        station_in_buildings = (
            df_sites.loc[mask, "inlet"] <= gral_buildings_height
        ) | (
            df_sites.loc[mask, "inlet"] + df_sites.loc[mask, "dz"]
            <= gral_buildings_height
        )
        if any(station_in_buildings):
            logger.warning(
                "Some stations have a height smaller than the building at the"
                " corresponding grid cell in gral :"
                f" {df_sites.loc[mask].loc[station_in_buildings, 'id'].to_list()}."
                " \nPlease check the data for them."
            )

    # Gramm height is the height over the ground floor # TODO make sure this is correct
    # Gral z value is the gral ground level + the elevation of the station over the ground
    if catalogue == Catalogues.GRAL_WINDS:
        z = (
            gral_ground_level.to_numpy()
            + df_sites.loc[mask, "inlet"]
            + df_sites.loc[mask, "dz"]
        )
    elif catalogue == Catalogues.GRAL_CONCS:
        # Height over the ground level (uses the slices)
        z = df_sites.loc[mask, "inlet"]
        mask_too_high = z > max(grid.slices)
        if any(mask_too_high):
            logger.warning(
                f"Some stations are over the highest slice ({max(grid.slices)}) for"
                " GRAL concentrations. Concentration will be extrapolated: "
                f"{[(id_, h) for id_, h in zip(df_sites.loc[mask].loc[mask_too_high, 'id'], z[mask_too_high])]}"
            )
    elif catalogue == Catalogues.GRAMM_WINDS:
        # GRAMM has every grid cell with a different vertical profile.
        # We bypass this issue by first reprojecting stations heights on their
        # individual height levels
        z_absolute = df_sites.loc[mask, "inlet"] + df_sites.loc[mask, "dz"]

        ds_ggeom = read_ggeom_asc(files.ggeom, grid)
        # Get geometry at stations locations
        centers_heights = ds_ggeom["zsp"].isel(selectors)
        surface_height = ds_ggeom["ah"].isel(selectors)
        relative_heights = centers_heights - surface_height
        # Project the absolute z to the shared z axis (from the grid)
        z = [
            np.interp(
                z_abs,
                relative_heights.sel(station=station).data,
                grid.zcenter,
            )
            for z_abs, station in zip(z_absolute, relative_heights["station"])
        ]

    else:
        raise_catalogue_error(catalogue)

    df_our_sites = df_sites.loc[mask].assign(z=z)

    mapping_station_locations_3d = {
        ax: xr.DataArray(
            df_our_sites[ax],
            coords={"station": df_our_sites["id"]},
            dims="station",
        )
        for ax in ["x", "y", "z"]
    }

    if catalogue in WIND_CATALOGUES:
        if files_dir is None:
            files_dir = files.run_dir
            # Find files from the simulation folder
            dict_files = available_wind_fields(
                files.run_dir, MODEL_FROM_CATALOGUE[catalogue]
            )
        else:
            # All availabe files should be at this location

            dict_files = {
                int(file.stem): file
                for file in Path(files_dir).glob(f"*{files_extension}")
            }
    elif catalogue == Catalogues.GRAL_CONCS:
        dict_files: dict[int, dict[int, Path]] = {}
        if files_dir is None:
            files_dir = run_dir
        logger.debug(f"{files_dir=}")
        logger.debug(f"{files_extension=}")
        # Use also subfolders  if someone splits the SG or weathers in different dirs
        for file in Path(files_dir).glob(f"*/*{files_extension}"):
            logger.debug(f"{file=}")
            weather_situation = int(file.stem[:5])
            sg = int(file.stem[7:9])
            # Assume the files depending on the height are in the same folder
            if weather_situation not in dict_files:
                dict_files[weather_situation] = {}
            dict_files[weather_situation][sg] = file

    # Following loop could be parallelized for speed up ?
    for situation in weather_situations:
        if situation not in dict_files.keys():
            logger.error(f"Weather condition {situation} was not found in {files_dir}")
            continue
        start = time.time()

        if catalogue == Catalogues.GRAL_WINDS:

            u, v, w = read_wind_gff(dict_files[situation])

            ds = fields_to_xarray({"U": u, "V": v, "W": w}, grid, use_cell_edges=True)

        elif catalogue == Catalogues.GRAMM_WINDS:
            wnd_file = dict_files[situation]

            u, v, w = read_wind_wnd(wnd_file)

            ds = fields_to_xarray({"U": u, "V": v, "W": w}, grid)

        elif catalogue == Catalogues.GRAL_CONCS:
            da_sgs = {}
            for sg in source_groups:
                if sg not in dict_files[situation]:
                    logger.error(f"source group {sg} not found for weather situation = {situation}")
                    continue
                da_sgs[sg] = read_3d_con(
                    dict_files[situation][sg].parent,
                    weather_situation=situation,
                    source_group=sg,
                    gral_grid=grid,
                )
            # Merget the ds
            ds = xr.concat(
                da_sgs.values(), pd.Index(da_sgs.keys(), name="source_group")
            )

        interp_kwargs = {}
        if catalogue in [Catalogues.GRAL_CONCS, Catalogues.GRAMM_WINDS]:
            #  If None, values outside the domain are extrapolated
            # For the lowest level because we don't have h=0 in the domain
            interp_kwargs["fill_value"] = None

        # Interpolates the field at the stations location
        extracted_das[situation] = ds.interp(
            mapping_station_locations_3d, kwargs=interp_kwargs
        )

        # free space by deleting the variables
        del ds
        if catalogue in WIND_CATALOGUES:
            del u, v, w

        elapsed = time.time() - start
        logger.info(f"{situation=}, {elapsed} seconds")

    return xr.concat(
        extracted_das.values(),
        pd.Index(extracted_das.keys(), name="wheather_situation"),
    )
