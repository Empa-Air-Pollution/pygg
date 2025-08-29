import rasterio
import rioxarray as rxr
from os import PathLike
import xarray as xr
import numpy as np
from pathlib import Path

from pygg.grids import BasicGrid, GralGrid
from rasterio.enums import Resampling


def load_raster(raster_file: PathLike, grid: BasicGrid) -> xr.DataArray:
    """Load a raster file as an xarray DataArray.

    :arg raster_file: Path to the raster file.

    :return: Data array with the raster data.
        Contains 2 bands, vegetation fraction and height.
    """


    # Convert the grid to a DataArray for rasterizing
    da_grid = (
        xr.DataArray(
            data=np.ones((grid.ny, grid.nx), dtype=np.float32),
            coords={"x": ("x", grid.xcenter), "y": ("y", grid.ycenter)},
            dims=("y", "x")
        )
        .rio.set_spatial_dims(x_dim="x", y_dim="y")
        .rio.write_crs(grid.crs)
    )

    # Load the dataset to the grid domain
    da = rxr.open_rasterio(raster_file)
    da = da.rio.clip_box(minx=grid.xmin, miny=grid.ymin, maxx=grid.xmax, maxy=grid.ymax)


    # Calculate vegetation height
    # Set no data to 0 (no veg height)
    da_height = da.where(da != da.rio.nodata, other=0.0)

    # Calculate vegetation fraction
    da_fraction = xr.where(da_height > 0.0, 1.0, 0.0)
    da_fraction = da_fraction.rio.reproject_match(da_grid, resampling=Resampling.average)
    # Interpolate to the gral grid
    da_height = da_height.rio.reproject_match(da_grid, resampling=Resampling.average)

    da_combined = xr.concat([da_fraction, da_height], dim="band")
    da_combined = da_combined.assign_coords(band=["fraction", "height"])

    return da_combined


def write_vegetation_dat_file(
    vegetation_dat_file: PathLike,
    da_veg: xr.DataArray,
    trunk_height_percentage: float = 10.0, 
    leavearea_density_trunk: float = 0.1, 
    leavearea_density_crown: float = 1.25,
) -> None:
    """Write the vegetation.dat file of GRAL.

    :arg vegetation_dat_file: Path to where the vegetation.dat file will be written.
    :arg da_veg: Data array with the vegetation data.
    :arg trunk_height_percentage: Percentage of the vegetation height considered as trunk.
    :arg leavearea_density_trunk: Leaf area density in the trunk region.
    :arg leavearea_density_crown: Leaf area density in the crown region.

    """

    # Reshape to 1 dimension
    da_veg = da_veg.stack(z=("y", "x")).reset_index("z")

    constant_part = '\t'.join(
        [
            str(trunk_height_percentage),
            str(leavearea_density_trunk),
            str(leavearea_density_crown)
        ]
    )

    x, y, height, fraction = (
        da_veg["x"].values,
        da_veg["y"].values,
        da_veg.sel(band="height").values,
        da_veg.sel(band="fraction").values,
    )
    x = x.astype(str)
    y = y.astype(str)
    height = np.round(height, 2)
    fraction = np.round(fraction * 100, 1)

    mask = (height > 0) & (fraction > 0)
    x, y, height, fraction = x[mask], y[mask], height[mask], fraction[mask]

    uniques, indices = np.unique(np.column_stack([height, fraction]), axis=0, return_inverse=True)

    with open(vegetation_dat_file, "w") as f:
        # Iterate over the z dimension
        for i, (hi, fi) in enumerate(uniques):
            f.write("\t".join(["D", str(hi), constant_part, str(fi)]))
            f.write("\n")

            xs, ys =  x[indices == i], y[indices == i]
            txt = "\n".join(xs + "," + ys)
            f.write(txt)
            f.write("\n")
    

if __name__ == "__main__":

    raster_file = Path("/capstor/store/cscs/c2sm/amrs/gg/zurich/vegetation/veg_height_model/landesforstinventar-vegetationshoehenmodell_stereo_2022_2056.tif")
    grid = GralGrid.from_geb("/capstor/scratch/cscs/lconstan/gg/GRAL.geb")
    da = load_raster(raster_file, grid)

    # Save to tif
    da.rio.to_raster(
        raster_file.with_stem(raster_file.stem + "_gg_zurich")
    )

    write_vegetation_dat_file(
        raster_file.with_name("vegetation.dat"),
        da_veg=da
    )
