import logging
from pathlib import Path
from datetime import datetime
import xarray as xr
import argparse
import pandas as pd
from pygg.match2obs.configs import read_config ,add_config_arg

from pygg.outputs.catalogue import generate_catalogue, Catalogues, Algorithm

if __name__ == "__main__":
    logger = logging.getLogger("pygg.create_catalogue")
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    parser = argparse.ArgumentParser(
        description="Create the catalogue. For match2obs"
    )
    add_config_arg(parser)
    parser.add_argument(
        "--catalogue",
        type=Catalogues,
        required=True,
        help=f"Catalogue to extract. Choose between: {', '.join([cat.value for cat in Catalogues])}.",
    )


    args = parser.parse_args()

    config = read_config(args.config)
    # output directory, must be on scratch 
    output_dir = config.workdir

    ds_measurement = xr.load_dataset(config.observations.sensate_nc)


    catalogue = Catalogues(args.catalogue)
    logger.info(f"Creating catalogue {catalogue} with config: {args.config}")

    files_dir = config.extraction.files_of_catalogue[catalogue.value.lower()]
    if not files_dir.is_dir():
        raise ValueError(f"Files dir {files_dir} for catalogue {catalogue} does not exist or is not a directory. Please check the config.")


    # How many pixels above and below the height of the sensor to extract
    # If not there, it means we use the height instead

    extraction_radius = config.extraction.radiuses[catalogue]
    extraction_heights_pixels = config.extraction.extraction_heights_pixels.get(catalogue.value.lower(), None)

    return_cubes = config.extraction.return_cubes


    # define independent variables:
    source_groups = list(config.source_groups.mapping.keys())

    df_process = pd.DataFrame(
        {
            var: ds_measurement[var].values
            for var in [
                "process",
                "variable",
                "site",
                "x",
                "y",
                "lat",
                "lon",
                "altitude",
                "height_above_ground_measurement",
                "height_building",
            ]
        },
        index=ds_measurement["process"],
    )
    df_process_wind = df_process[df_process["variable"].isin(["ws"])]
    df_process_co2 = df_process[df_process["variable"].isin(["co2"])]

    get_missing_heights = lambda df: df[df["height_above_ground_measurement"].isnull()]["process"].unique()


    logger.warning(f"Processes missing heights wind: {get_missing_heights(df_process_wind)}")
    logger.warning(f"Sites missing heights concs: {get_missing_heights(df_process_co2)}")


    def get_df_for_catalogue(catalogue: Catalogues) -> pd.DataFrame:
        if catalogue == Catalogues.GRAMM_WINDS or catalogue == Catalogues.GRAL_WINDS:
            df = df_process_wind.copy()
            # Repalce ws by wind in te processes
            df["process"] = df["process"].str.replace("|ws|", "|wind|")
        elif catalogue == Catalogues.GRAL_CONCS:
            df =  df_process_co2.copy()
        else:
            raise ValueError(f"Catalogue {catalogue} not recognized.")

        df['z'] = df['height_above_ground_measurement'].fillna(2.0)

        if config.extraction.crs_conversion is not None:
            from pyproj import Transformer

            transformer = Transformer.from_crs(
                config.extraction.crs_conversion.data,
                config.extraction.crs_conversion.model, always_xy=True)

            df["x"], df["y"] = transformer.transform(df["x"].values, df["y"].values)

        return df

    output = generate_catalogue(
        catalogue=catalogue,
        run_dir=config.gg_run_dir,
        df_processes=get_df_for_catalogue(catalogue),
        weather_situations=config.extraction.weather_situations,
        files_dir=files_dir,
        extraction_radius=extraction_radius,
        extraction_heights_pixels=extraction_heights_pixels,
        return_cubes=return_cubes,
        algorithm=Algorithm.INTERPOLATION,
        source_groups=source_groups,
    )
    date_str = datetime.now().strftime("%Y%m%d-%H%M%S")
    start_name = f"{date_str}_catalogue_{catalogue.name}"
    logger.info(f"Output dir is {output_dir}")

    if return_cubes is True:
        catalogue_array, cubes = output
    else:
        catalogue_array = output

    # Save to nc file
    nc_file = output_dir / f"{start_name}.nc"
    catalogue_array.to_netcdf(output_dir / nc_file)
    logger.info(f"Catalogue saved to {nc_file}")

    if return_cubes is True:
        cubes_files = (
            output_dir
            / f"{start_name}_cubes_{extraction_radius}m_{extraction_heights_pixels}z_selected.nc"
        )
        cubes.to_netcdf(output_dir / cubes_files)
        logger.info(f"Cubes saved to {cubes_files}")

