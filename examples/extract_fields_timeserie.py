"""This shows how to extract the fields of a GRAL run.

You have to give a timeserie and the output of match2obs (most likely simulation)
to extract the wind fields and the concentration fields.
It will then create a netcdf file with the fields at the timeserie.
"""

# %%
from pathlib import Path
import xarray as xr
import numpy as np
from pygg.outputs.wind import read_wind_gff
from pygg.grids import GralGrid
import geopandas as gpd
import pandas as pd
from pygg.outputs.geometries import read_gral_geometries_txt
from pygg.utils import fields_to_xarray

# %%
outdir = Path(
    f"/capstor/scratch/cscs/lconstan/footprints_scratch/outputs/fields_4_armin/"
)
x_hardau, y_hardau = 2680911.322, 1248390.798
x, y = (
    gpd.points_from_xy([x_hardau], [y_hardau], crs="LV95").to_crs("LV03")[0].coords.xy
)
x_hardau, y_hardau = x[0], y[0]
d = 4000  # distance from the center in all directions
# %%
zurich_path = Path("/capstor/store/cscs/c2sm/amrs/gg/zurich")
background_file = zurich_path / "background/background_2022-08-01-2024-09-02.csv"
path_match2obs = zurich_path / "match2obs/results_match2obs_best_situations_20250113.nc"
ds_match2obs = xr.open_dataset(path_match2obs)
# from 30 January 2024 12:00 to 31 January 2024 12:00?
time_slice = slice("2024-01-30T12:00:00", "2024-01-31T12:00:00")
ds_this = ds_match2obs.sel(time=time_slice)
df_background = pd.read_csv(
    background_file,
    parse_dates=["date"],
    index_col="date",
).loc[time_slice]
ds_this["background_conc"] = (("time"), df_background["background"])
ds_this.to_netcdf(
    outdir / "match2obs_timeserie_2024-01-30to_2024-01-31.nc",
)
# %%
situations = np.unique(ds_this["weather_situation"].values)
# %%
grid = GralGrid.from_geb(zurich_path / "Zurich_CO2_clean" / "GRAL.geb")

gff_files = {
    int(situation): zurich_path / "gff" / f"{situation:05d}.gff"
    for situation in situations
}
# gff_fields = {situation: read_wind_gff(gff_file) for situation, gff_file in gff_files.items()}


# %%
# Expand dim to add the wind situation as a dimension
for s in situations:
    nc_gff_file = zurich_path / "gff_nc" / f"{s:05d}gff.nc"
    if nc_gff_file.exists():
        print(f"File {nc_gff_file} already exists, skipping.")
        continue
    ds_gff = read_wind_gff(gff_files[s], as_xarray=True, grid=grid).expand_dims(
        wind_situation=[s]
    )
    ds_gff.to_netcdf(nc_gff_file, mode="w")
    del ds_gff


# %%
from pygg.outputs.concentrations import read_3d_con

source_groups = [
    1,
]
grid.slices = [2, 5, 10, 20, 30, 45, 60, 75, 100]
# Activities of the source groups
sg_time_profiles = {
    1: "ship",
    6: "light",
    7: "heavy",
    9: "public",  # Linienbusse
    11: "heating_HDD",
    12: "heating_HDD",
    14: "industry",  # KHKW (Kericht, Erdgas und Heizöl)
    15: "industry",
    17: "industry",
    18: "other",  # Gruenabfallverbrennung, HolzofenKleingarten, AbfallverbrennungHaus
    34: "light",
    35: "heating_HDD",
    36: "heating_HDD",
    37: "industry",
    44: "vegetation_forest",
    45: "vegetation_grass",
    46: "vegetation_forest",
    47: "vegetation_grass",
    # Advanced vegetation maps
    50: "Evergreen",
    51: "Deciduous",
    52: "Mixed",
    53: "Grassland",
    54: "Cropland",
    # Followings are emitted on the ground
    55: "Evergreen",
    56: "Deciduous",
    57: "Mixed",
    58: "Grassland",
    59: "Cropland",
    # Human respiration
    61: "human_home_activity",
    62: "human_activity",
    # note that the 3 following would be duplicates
    71: "heating_HDD",  # c2101_Oelheizungen
    72: "heating_HDD",  # c2102_Gasheizungen, c2105_Warmwassererzeuger, c2201_BHKW
    74: "industry",  # KHKW without josefstrasse
}
# Categories to be ignored. (usually because duplicates)
ignore = [
    # Duplicates of heating
    71,
    72,
    # KHKW with or without josefstrasse
    14,  # ignore josefstrasse (after March 2021)
    # 74,
    # Human respiration
    # 61, 62,
]
# Add the ones for which I have not craeted the profiles
ignore.extend(
    [
        # HDD
        # 11, 12, 35, 36,
        # old tree grass
        44,
        45,
        46,
        47,
        # Advanced vegetation maps
        # 50, 51, 52, 53, 54,
        # vegetation mapson the ground
        55,
        56,
        57,
        58,
        59,
    ]
)

for ws in situations:
    dss = []
    con_nc_file = zurich_path / "CO2_nc" / f"{ws:05d}_con.nc"
    if con_nc_file.exists():
        print(f"File {con_nc_file} already exists, skipping.")
        continue
    for sg in sg_time_profiles.keys():
        if sg in ignore:
            continue

        dss.append(
            read_3d_con(
                zurich_path / "CO2" / f"SG_{sg:02d}",
                weather_situation=ws,
                source_group=sg,
                gral_grid=grid,
            ).expand_dims(source_group=[sg], weather_situation=[ws])
        )
    ds = xr.concat(dss, dim="source_group")

    ds.to_netcdf(con_nc_file, mode="w")

# %%
spatial_sel_dict = {
    "x": slice(x_hardau - d, x_hardau + d),
    "y": slice(y_hardau - d, y_hardau + d),
}

# open all the created nc
ds_gff = (
    xr.open_mfdataset(
        (zurich_path / "gff_nc").glob("*.nc"),
        combine="by_coords",
    )
    .rename({"wind_situation": "weather_situation"})
    .sel(**spatial_sel_dict)
)
ds_gff
# %%
ds_con = xr.open_mfdataset(
    (zurich_path / "CO2_nc").glob("*.nc"),
    combine="by_coords",
).sel(**spatial_sel_dict)
ds_con

# %%
# Assign the category to the source groups

ds_con = ds_con.assign_coords(
    category=(
        "source_group",
        [sg_time_profiles.get(val, "unknown") for val in ds_con["source_group"].values],
    )
)

ds_con = ds_con.groupby("category").sum()
# align the category dimension to the one of df_this
ds_con = ds_con.sel(category=ds_this["category"].values)
ds_con

# %%


# %%
# Set the x values of the wind fields to the x values of the con fields
ds_gff = ds_gff.assign_coords(x=ds_con.x, y=ds_con.y)

# %%

# %%

dss_output = []
GRALUNIT_2_PPM = 0.00054545

for time in ds_this["time"]:
    weather_situations = ds_this["weather_situation"].sel(time=time)

    out_file = outdir / f"fields_{time.dt.strftime('%Y-%m-%d_%H%M').values}_hardau.nc"
    if out_file.exists():
        print(f"File {out_file} already exists, skipping.")
        continue

    ds_gff_this_ts = (
        ds_gff.sel(
            weather_situation=weather_situations,
        )
        .mean(dim="rank")
        .rename({"z": "z_wind"})
    )

    ds_this_ts = xr.Dataset(
        dict(
            conc=ds_con.sel(
                weather_situation=weather_situations,
            )
            .mean(dim="rank")
            .rename({"z": "z_concentration"})["conc"]
            # Apply the temporal scaling factor
            * ds_this["scaling_factors"].sel(time=time)
            * GRALUNIT_2_PPM  # Convert from GRAL units to PPM
        )
        | {f"{var}": ds_gff_this_ts[var] for var in ds_gff_this_ts.data_vars}
    )

    ds_this_ts.to_netcdf(out_file, mode="w")


# %%
ds_geo = read_gral_geometries_txt(
    zurich_path / "Zurich_CO2_clean/GRAL_geometries.txt", as_xarray=True, gral_grid=grid
)
print(ds_geo["ahk"].min().data)

ds_geo = ds_geo.sel(
    x=slice(x_hardau - d, x_hardau + d),
    y=slice(y_hardau - d, y_hardau + d),
)
ds_geo.to_netcdf(
    outdir / "topography_hardau.nc",
    mode="w",
)
# %%
ds_geo["ahk"].T.plot()
# %%
ds = xr.open_dataset(
    "/capstor/scratch/cscs/lconstan/footprints_scratch/outputs/fields_4_armin/fields_2024-01-30_2000_hardau.nc"
)
# %%
from matplotlib.colors import LogNorm

ds["conc"].isel(z_concentration=5).isel(category=4).plot.imshow(
    x="x",
    y="y",
    norm=LogNorm(vmin=1e-1, vmax=1e3),
)
# %%
