#%%
import logging
from pathlib import Path
from datetime import datetime
from sensorsdata import VariableNames, CarbosenseReader
from pygg.outputs.catalogue import generate_catalogue, Catalogues, Algorithm


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pygg.create_catalogue")

carbosense_dir = Path(
    "/store/c2sm/amrs/gg/zurich/measurements_data/20240522_160955_smonitor_icos_cities_data_export.zip"
)
carbosense_data = CarbosenseReader(carbosense_dir, metadata=True)

catalogue = Catalogues.GRAL_CONCS

catalogues_dir = Path("/store/c2sm/amrs/gg/zurich")


files_of_catalogue = {
    Catalogues.GRAMM_WINDS: catalogues_dir / "wndandscl",
    Catalogues.GRAL_WINDS:  catalogues_dir / "gff",
    Catalogues.GRAL_CONCS: catalogues_dir / "CO2",
}

extraction_radiuses = {
    Catalogues.GRAMM_WINDS: 1000,
    Catalogues.GRAL_WINDS: 50,
    Catalogues.GRAL_CONCS: 20,
}
# How many pixels above and below the height of the sensor to extract
# If not there, it means we use the height instead
extraction_heights_pixels = {
    Catalogues.GRAL_CONCS: 1,
}

return_cubes = True

#%%
# no height processes 

mask_no_height = (carbosense_data.df_processes['height_above_ground_sensor'].isnull() & carbosense_data.df_processes['height_above_ground_measurement'].isnull()) 
mask_var = carbosense_data.df_processes['variable'].isin(['ws', 'wd', ])
sites_missing_heights = carbosense_data.df_processes.loc[mask_no_height & mask_var, 'site'].unique()
logger.warning(f"Sites missing heights wind: {sites_missing_heights}")

# For conc is another var 
mask_no_height = (carbosense_data.df_processes['height_above_ground_measurement'].isnull())
mask_var = carbosense_data.df_processes['variable'].isin(['co2_adj_cyl'])
sites_missing_heights = carbosense_data.df_processes.loc[mask_no_height & mask_var, 'site'].unique()
logger.warning(f"Sites missing heights concs: {sites_missing_heights}")

#%%
output = generate_catalogue(
    catalogue=catalogue,
    run_dir="/store/c2sm/amrs/gg/zurich/Zurich_CO2_clean",
    df_processes=carbosense_data.get_df_for_catalogue(catalogue),
    #weather_situations=[1, 9, 100, 1000],
    files_dir=files_of_catalogue[catalogue],
    extraction_radius=extraction_radiuses[catalogue],
    extraction_heights_pixels=extraction_heights_pixels.get(catalogue, None),
    return_cubes=return_cubes,
    algorithm=Algorithm.INTERPOLATION,
    source_groups=[
        1,
        6,
        7,
        9,
        11,
        12,
        14,
        15,
        17,
        18,
        34,
        35,
        36,
        37,
        44,
        45,
        46,
        47,
        50,
        51,
        52,
        53,
        54,
        55,
        56,
        57,
        58,
        59,
        61,
        62,
        71,
        72,
        74,
    ],
)
date_str = datetime.now().strftime("%Y%m%d-%H%M%S")
# Output dir must be on scratch as sbatch is not allowed to write on /store
dir = Path("/scratch/snx3000/lconstan/")
start_name = f"{date_str}_catalogue_{catalogue.name}"
logger.info(f"Output dir is {dir}")

if return_cubes is True:
    catalogue_array, cubes = output
else:
    catalogue_array = output

# Save to nc file
nc_file = dir / f"{start_name}.nc"
catalogue_array.to_netcdf(dir / nc_file)
logger.info(f"Catalogue saved to {nc_file}")

if return_cubes is True:
    cubes_files = dir / f"{start_name}_cubes_{extraction_radiuses[catalogue]}m.nc"
    cubes.to_netcdf(dir / cubes_files)
    logger.info(f"Cubes saved to {cubes_files}")

# %%
