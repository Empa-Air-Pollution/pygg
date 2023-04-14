from pygg.outputs.catalogue import generate_catalogue, Catalogues
from pygg.inputs.stations import read_stations_csv
import logging

logging.basicConfig(level=logging.INFO)


gff_catalogue = generate_catalogue(
    Catalogues.GRAL_CONCS,
    "/store/empa/em05/isuter/projects/Zurich_CO2_clean",
    df_sites=read_stations_csv(
        "/users/lconstan/gramgral/imgg/global/observationsites/all_sites.csv",
        return_LV95=False,
    ),
    weather_situations=[1, 9, 200, 314],
    files_dir="/store/empa/em05/isuter/projects/con/CO2",
    source_groups=[
        1,
        7,
        11,
        14,
        17,
        34,
        36,
        44,
        46,
        61,
        71,
        74,
        6,
        9,
        12,
        15,
        18,
        35,
        37,
        45,
        47,
        62,
        72,
    ],
)
gff_catalogue.to_netcdf("/scratch/snx3000/lconstan/catalogue_gral_concs_Zurich_CO2_clean.nc")
