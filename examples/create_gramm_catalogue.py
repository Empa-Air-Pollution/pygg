
from pygg.outputs.catalogue import generate_catalogue , Catalogues
from pygg.inputs.stations import read_stations_csv

import logging

logging.basicConfig(
    level=logging.INFO
)


gff_catalogue = generate_catalogue(
    Catalogues.GRAMM_WINDS, 
    "/store/empa/em05/isuter/projects/Zurich_CO2_clean",
    df_sites = read_stations_csv(
        "/users/lconstan/gramgral/imgg/global/observationsites/all_sites.csv",
        return_LV95=False,
    ),
    #weather_situations=[1, 9, 200, 314],
    files_dir="/store/empa/em05/isuter/projects/gramm-winds-100m/wndandscl",
)
gff_catalogue.to_netcdf("/scratch/snx3000/lconstan/catalogue_gramm_winds_Zurich_CO2_clean.nc")