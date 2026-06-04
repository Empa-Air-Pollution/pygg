"""
Create a time series of air density profiles
"""

from os import PathLike
import pandas as pd
import numpy as np
import xarray as xr
from enum import Enum, auto
import matplotlib.pyplot as plt
from pathlib import Path


from sensorsdata import CarbosenseReader, VariableNames

data_dir = Path("/capstor/store/cscs/c2sm/amrs/gg/zurich")


# some constants
M = 0.0289644  # Molar mass of dry air in kg/mol
R = 8.31446261815324  # Universal gas constant in J/(mol·K)
M_dry = 28.97  # molar mass of dry air (g/mol)
M_CO2 = 44.01  # molar mass of CO2 (g/mol)


def get_nabel_meteo(data_dir: PathLike, site: str = "zue") -> xr.Dataset:
    """
    Get the full timeseries for Kaserne from NABEL data.
    """
    # Read in full Zurich Kaserne data (directly from Nabel .csv file)
    df_nabel = pd.read_csv(
        data_dir / f"measurements_data/NabelNRT_fromMySQL_{site}_2022_2023.csv",
        parse_dates=["time"],
    )
    df_nabel.set_index("time", inplace=True)

    ds_nabel = xr.Dataset(
        {
            "T": (["time"], df_nabel["TEMPERATURE"] + 273.15),
            "T_C": (["time"], df_nabel["TEMPERATURE"]),
            "RH": (
                ["time"],
                df_nabel["RELATIVEHUMIDITY"] * 1e-2,
            ),  # Convert RH from % to fraction
            "P": (["time"], df_nabel["PRESSURE"] * 1e2),  # hectopascal to pascal
        },
        coords={"time": df_nabel.index},
    )

    ds_nabel_hourly = ds_nabel.resample(time="1h").mean()

    return ds_nabel_hourly


def prepare_rh_data(
    serie_rh, serie_T, serie_P
) -> xr.Dataset:
    """
    Get relative humidity and temperature, and, if availabe, pressure time series for a specific site and prepare it to required format.
    """
    # get relative humidity
    if serie_P.empty == False:  # only if pressure exists for that site
        common_index = serie_rh.index.intersection(serie_T.index).intersection(
            serie_P.index
        )
    else:
        common_index = serie_rh.index.intersection(serie_T.index)
    get_var = lambda serie: serie.loc[common_index].resample("h").mean()

    # create dataframe
    df_temp = pd.DataFrame(
        {
            "RH": get_var(serie_rh) * 1e-2,  # Convert RH from % to fraction
            "T": get_var(serie_T) + 273.15,  # Convert temperature C to Kelvin
            "T_C": get_var(serie_T),  # Keep T in C for equation below
        }
    )

    if serie_P.empty == False:  # only if pressure exists for that site
        df_temp["P"] = get_var(serie_P) * 1e2  # hectopascal to pascal

    df = pd.DataFrame(df_temp, index=common_index)

    df = df.dropna()  # Drop rows with NaN values
    # rename date index to time
    df = df.rename_axis("time")

    return df.to_xarray()


def calculate_air_density(ds: xr.Dataset) -> xr.Dataset:
    """If pressure is available, calculate the dry air density timeseries.
        rho_d = (p-p_w)*M/(R*T) 
        with p_w = saturation pressure * RH
        """
    # calculate saturation vapour pressure and dry air density (only possible if pressure is available)
    # Proceed only if pressure variable is present in the dataset
    
    if "P" not in ds:
        raise KeyError("Air density can not be calculated because pressure variable is missing")

    # August Roche Magnus (https://en.wikipedia.org/wiki/Vapour_pressure_of_water)
    # Saturation pressure in Pa
    ds["P_sat"] = 610.94 * np.exp((17.625 * ds["T_C"]) / (ds["T_C"] + 243.04))
    ds["P_w"] = ds["P_sat"] * ds["RH"]

    # Dry air density in kg/m^3
    ds["rho"] = ds["P"] * M / (R * ds["T"])  # Density in kg/m^3
    ds["rho_dry"] = (ds["P"] - ds["P_w"]) * M / (R * ds["T"])
    return ds


def create_dry_airdensity_profiles(
    data_dir: PathLike,
    save_dir: PathLike,
    ds_combined,
    z_sites: dict[str, float],
    z_min=350,
    z_max=1150,
    recreate_profile: bool = False,
):
    """
    ds_combined: dataset with relevant meteo data for the desired sites (e.g. zue and sma)
                 Used as reference to create the T-profile. 
    z_sites: dictionary with site names as keys and their altitudes as values, e.g. {'ZUE': 409, 'SMA': 556}. Should contain the same sites as ds_combined!
    z_min: altitude (in m) of lowest site in the network
    z_max: altitude (in m) of highest site in the network

    Approach: 
    1. Create a T-profile between z_min and z_max (1m steps) with df_zue.T below 409m, serie_T_sma above 556, and an linear interpolation inbetween.
    2. Calculate air density profiles.
       Use the interpolated T for the scale height, and T_zue as reference.
        rho_dry(z) = rho_dry_zue * exp(-(z-z_zue)/H)
        with scale height H = R*T(z)/(M*g)
    """
    # Get sites with min and max altitude
    site0 = min(z_sites, key=z_sites.get)  # lower site e.g. ZUE
    site1 = max(z_sites, key=z_sites.get)  # higher site e.g

    # create a T-profile between z_min and z_max (1m steps)
    # with df_zue.T below 409m, serie_T_sma above 556, and an linear interpolation inbetween
    heights = np.arange(z_min, z_max + 1, 1)  # from z_min to z_max with step 1
    
    # Create profiles: create a new xarray with the heights and time as coordinates
    def make_zero_array(time_coord, heights, name=None):
        da = xr.DataArray(
            np.zeros((len(time_coord), len(heights))),
            coords=[time_coord, heights],
            dims=["time", "heights"],
            name=name,
        )
        return da
    ds_profile = make_zero_array(ds_combined.time, heights)
    ds_profile["T"] = make_zero_array(ds_profile.time, heights)
    ds_profile["rho_dry"] = make_zero_array(ds_profile.time, heights)



    if recreate_profile:
        for time in ds_profile.time:
            # create a temperature profile interpolated between the two reference sites (site0 and site1) 
            T_zue_temp = ds_combined.sel(site=site0, time=time)["T"].values #lower site e.g. ZUE
            T_sma_temp = ds_combined.sel(site=site1, time=time)["T"].values # higher site e.g. SMA

            # interpolate temperature profile
            ds_profile["T"].loc[time] = np.interp(
                heights,  # heights for the profiles
                list(z_sites.values()),  # altitude of the two reference sites
                [T_zue_temp, T_sma_temp],
                left=T_zue_temp,  # use T_zue  for z<z_zue
                right=T_sma_temp,  # use T_sma for z>z_sma
            )
            ## TO DO: what if T_sma or T_zue is nan!!?

            # use T_zue for scale height
            # ds_profile["rho_dry"].loc[time] = ds_combined.sel(site=site0, time=time)[
            #     "rho_dry"
            # ].values * np.exp(
            #     -(heights - z_sites[site0])
            #     / (R * ds_combined.sel(site=site0, time=time)["T"].values / (M * 9.81)) # which T to use? Reference (Zue) or T at z_i?
            # )

            # use variable T for scale height:
            ds_profile["rho_dry"].loc[time] = ds_combined.sel(site=site0, time=time)[
                "rho_dry"
            ].values * np.exp(
                -(heights - z_sites[site0]) / (R * ds_profile["T"].loc[time].values / (M * 9.81))
            )
        # save as netdf
        ds_profile.to_netcdf(save_dir / f"dry_air_density_profile_{site0}_{site1}.nc")
    else:
        ds_profile = xr.open_dataset(
            data_dir / f"meteo/dry_air_density_profile_{site0}_{site1}.nc"
        )
    return ds_profile


def create_airdensity_per_site(ds_profile, site_elevations):
    """
    Create an air density profile for each site.
    ds_profile: dataset with the dry air density profile (with dimensions time and heights), created before with create_dry_airdensity_profiles()
    site_elevations: dictionary with site names as keys and their altitudes as values, e.g. {'ZUE': 409, 'SMA': 556}
    """
    rho_all_sites = xr.concat(
        [
            ds_profile["rho_dry"]
            .interp(heights=alt)  # interpolate along heights
            .assign_coords(process=int(proc))  # add process coordinate
            for proc, alt in site_elevations.items()
        ],
        dim="process",
    )
    # Make sure process coordinate is a dimension (not just a coordinate)
    rho_all_sites = rho_all_sites.rename("rho_at_process")  # rename variable
    rho_all_sites = rho_all_sites.transpose("process", "time")

    return rho_all_sites


if __name__ == "__main__":
    data_dir = Path("/capstor/store/cscs/c2sm/amrs/gg/zurich")
    carbosense_data = CarbosenseReader(
        data_dir / "measurements_data/20250724_smonitor_icos_cities_data_export"
    )

    # get data and calculateair density time series:
    serie_rh_zue = carbosense_data.timeserie_of_site('zue',
    variable=VariableNames.sensor_RH,
    )
    serie_T_zue = carbosense_data.timeserie_of_site(
        'zue',
        variable=VariableNames.T,
    )
    serie_P_zue = carbosense_data.timeserie_of_site(
        'zue',
        variable=VariableNames.sensor_P,
    )
    ds_zue = prepare_rh_data(serie_rh_zue, serie_T_zue, serie_P_zue)
    ds_zue_nabel_hourly = get_nabel_meteo(data_dir=data_dir,site="zue")
    ds_zue = ds_zue.combine_first(ds_zue_nabel_hourly)  # fill in wholes with nabel data
    ds_zue = ds_zue.sortby("time")  # keep chronological order
    # interpolate to overcome data gaps
    ds_zue = ds_zue.interpolate_na(dim="time")
    # Calculate air density
    ds_zue= calculate_air_density(ds_zue)

    # figure of Zurich Kaserne (carbosense vs. nabel data)
    fig, axs = plt.subplots(1, 1, figsize=(10, 4), layout="constrained")
    ds_zue_nabel_hourly["RH"].plot(label="nabel")
    # serie_P.plot(label='carbosense') # initial zue data
    ds_zue["RH"].plot(label="carbosense")  # initial zue data
    # ds_zue['T_C'].plot(ls=':') # combined data
    plt.legend()
    plt.title("zurich Kaserne")
    out_file = data_dir / "plots/zue_meteo/zue_nabel_RH2.png"
    fig.savefig(out_file)
    print(out_file)
