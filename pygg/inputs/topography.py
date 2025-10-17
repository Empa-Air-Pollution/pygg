from os import PathLike
import warnings
import rioxarray as rxr
import scipy.interpolate
import xarray as xr
from pathlib import Path
import logging
from rioxarray.merge import merge_arrays

from pygg.grids import BasicGrid
from pygg.inputs.aster import logger

logger = logging.getLogger("pygg.inputs.topography")


def _load_tif_data(
    tif_dir: PathLike,
) -> xr.DataArray:
    """Load a single tif file.

    :arg tif_dir: Path to the tif file.

    :return: Data array with the data.
    """

    tif_dir = Path(tif_dir)
    if not tif_dir.exists():
        raise FileNotFoundError(f"File {tif_dir} does not exist.")

    # Load the tif file
    logger.info(f"Reading {tif_dir=}")
    tif_files = list(tif_dir.glob("*.tif"))

    def open_no_warning(tif_file):
        # Capture the warning launched by rioxarray
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = rxr.open_rasterio(tif_file)
        return ds

    tif_array = merge_arrays([open_no_warning(tif_file) for tif_file in tif_files])

    return tif_array


def load_topo_data(tifs_dir: PathLike, grid: BasicGrid) -> xr.DataArray:
    """Load TIF data for the given grid.

    Perform interpolation from the TIF grid to the grid.

    :arg tifs_dir: Directory containing the TIF data.
    :arg grid: Grid to load the data for.

    :returns: Data array with the TIF data.
    """

    da_topo = _load_tif_data(tifs_dir)
    grid_centers = grid.get_gpd_cell_centers().to_crs(da_topo.rio.crs)
    logger.debug(f"Grid centers: {grid_centers}")

    topo_interp = scipy.interpolate.RectBivariateSpline(
        # Axis y is flipped, because it must be striclty increasing for scipy
        da_topo.x,
        da_topo.y[::-1],
        da_topo.T[:, ::-1],
    )

    # Interpolate the data
    topo_interp_data = topo_interp(grid_centers.x, grid_centers.y, grid=False)

    return xr.DataArray(
        topo_interp_data.reshape(grid.shape),
        coords={"x": grid.xcenter, "y": grid.ycenter},
        dims=["x", "y"],
    )


if __name__ == "__main__":
    da = _load_tif_data(
        "/capstor/store/cscs/c2sm/amrs/gg/zurich/topography/swissalti3d_2m"
    )
    print(da)
