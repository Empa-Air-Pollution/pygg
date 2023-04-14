
from pygg.outputs.catalogue import generate_catalogue , Catalogues
from pygg.inputs.stations import read_stations_csv

import logging

logging.basicConfig(level=logging.INFO)

gral_fields = "/store/empa/em05/isuter/projects/gff/"

gff_catalogue = generate_catalogue(
    Catalogues.GRAL_WINDS, 
    "/store/empa/em05/isuter/projects/Zurich_CO2_clean",
    df_sites = read_stations_csv(
        "/users/lconstan/gramgral/imgg/global/observationsites/all_sites.csv",
        return_LV95=False,
    ),
    weather_situations=[1, 9, 200, 314],
    wind_files_dir=gral_fields,
)
gff_catalogue.to_netcdf("/scratch/snx3000/lconstan/catalogue_gral_winds_Zurich_CO2_clean.nc")