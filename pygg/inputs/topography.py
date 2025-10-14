from os import PathLike
import rioxarray as rxr
import xarray as xr
from pathlib import Path
import logging
from rioxarray.merge import merge_arrays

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
    tif_array = merge_arrays(
        [rxr.open_rasterio(tif_file) for tif_file in tif_files]
    )

    return tif_array


if __name__ == "__main__":
    da = _load_tif_data("/capstor/store/cscs/c2sm/amrs/gg/zurich/topography/swissalti3d_2m")
    print(da)