"""CLI utilities for plotting pygg outputs."""

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from fluxie.io import edit_vars_and_attributes  # type: ignore[import-not-found]
from fluxie.plots.mf_timeseries import plot_sites_list_mf, plot_sites_timeseries
from pygg.match2obs.configs import add_config_arg, read_config, Match2ObsConfig
from pygg.match2obs.observations import get_all_processes, load_observations
from pygg.plots.windroses import wind_rose_ax

logger = logging.getLogger("pygg.plots")
plt.switch_backend("agg")  # Use non-interactive backend for plotting


def _site_name_from_process(process_wind_str: str) -> str:
    """Extract site name from process string such as 'zsta|wind|ugz'."""
    site_token = process_wind_str.split("|")[0]
    return re.sub(r"_\d{8}$", "", site_token)


def _site_name_from_platform(platform_name: str) -> str:
    """Extract site name from platform string such as 'zsta_93620'."""
    return re.sub(r"_\d+$", "", platform_name)


def _plot_scaling_factors(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    for column in df.columns:
        ax.plot(df.index, df[column], label=column, alpha=0.4)
    ax.set_xlabel("Time")
    ax.set_ylabel("Scaling Factor")
    ax.set_title("Scaling Factors Over Time")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output_file = output_dir / "scaling_factors.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Wrote plot: {output_file}")


def _plot_co2_timeseries(input_file: Path, output_dir: Path) -> None:
    """Plot CO2 timeseries from match2obs output using fluxie plotting tools."""
    ds = xr.open_dataset(input_file)

    # Fix variables and attributes
    ds = edit_vars_and_attributes(
        ds,
        "pygg-match2obs",
        "h",
        "concentration",
        {},
        {},
        species="co2",
    )
    dss_fluxie = {"match2obs": ds}

    output_dir.mkdir(parents=True, exist_ok=True)

    for var in ["mf_observed", "mf_prior"]:
        fig = plot_sites_timeseries(ds_all=dss_fluxie, var=var)
        file_path = output_dir / f"co2_timeseries_{var}.png"
        # rotate the xticks
        fig.get_axes()[0].tick_params(axis="x", rotation=45)
        fig.savefig(file_path, dpi=150, bbox_inches="tight")
        logger.info(f"Wrote plot: {file_path}")
        plt.close(fig)

    fig, _ = plot_sites_list_mf(
        ds_all=dss_fluxie,
        species="co2",
        include={"mf_prior": None, "mf_observed": None, "mf_background": None},
        model_labels={"match2obs": "match2obs"},
        model_colors={"match2obs": ["tab:blue", "tab:orange"]},
        config_data={"species_info": {"co2": {"species_print": "CO2"}}},
        data_on_single_graph="sites",
    )

    output_file = output_dir / "co2_timeseries.png"
    fig.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Wrote plot: {output_file}")


def _plot_wind_roses(input_file: Path, output_dir: Path) -> None:
    """Plot observed and simulated wind roses per site from match2obs output."""
    ds = xr.open_dataset(input_file)

    required_vars = [
        "wind_dir_observed",
        "wind_speed_observed",
        "wind_dir_simulated",
        "wind_speed_simulated",
        "process_wind_str",
    ]
    missing = [var for var in required_vars if var not in ds.variables]
    if missing:
        raise ValueError(
            "Cannot plot wind roses. Missing variables in match2obs output: "
            f"{missing}"
        )

    wind_output_dir = output_dir / "wind_roses"
    wind_output_dir.mkdir(parents=True, exist_ok=True)

    process_strings = [str(value) for value in ds["process_wind_str"].values]
    process_by_site: dict[str, list[int]] = {}
    for i, process_str in enumerate(process_strings):
        site = _site_name_from_process(process_str)
        process_by_site.setdefault(site, []).append(i)

    for site, process_indices in sorted(process_by_site.items()):
        da_dir_obs = ds["wind_dir_observed"].isel(process_wind=process_indices)
        da_speed_obs = ds["wind_speed_observed"].isel(process_wind=process_indices)
        da_dir_sim = ds["wind_dir_simulated"].isel(process_wind=process_indices)
        da_speed_sim = ds["wind_speed_simulated"].isel(process_wind=process_indices)

        # Flatten over time/process and keep only valid pairs.
        obs_dir = da_dir_obs.values.reshape(-1)
        obs_speed = da_speed_obs.values.reshape(-1)
        sim_dir = da_dir_sim.values.reshape(-1)
        sim_speed = da_speed_sim.values.reshape(-1)

        mask_obs = (~(obs_dir != obs_dir)) & (~(obs_speed != obs_speed))
        mask_sim = (~(sim_dir != sim_dir)) & (~(sim_speed != sim_speed))

        fig, (ax_obs, ax_sim) = plt.subplots(
            1, 2, figsize=(12, 6), subplot_kw={"projection": "polar"}
        )
        file = wind_output_dir / f"wind_rose_{site}.png"
        if mask_obs.any():
            wind_rose_ax(
                ax=ax_obs,
                wind_dir=obs_dir[mask_obs],
                wind_speed=obs_speed[mask_obs],
            )
            ax_obs.set_title(f"Observed")

        if mask_sim.any():
            wind_rose_ax(
                ax=ax_sim,
                wind_dir=sim_dir[mask_sim],
                wind_speed=sim_speed[mask_sim],
            )
            ax_sim.set_title(f"Simulated")

        handles, labels = ax_obs.get_legend_handles_labels()
        if handles:
            ax_obs.legend(bbox_to_anchor=(1.26, 1))
        fig.suptitle(f"Wind Rose for Site: {site}")
        fig.savefig(file, dpi=150, bbox_inches="tight")
        logger.info(f"Wrote plot: {file}")
        plt.close(fig)


def _plot_stacked_timeseries_windows(
    df_sf: pd.DataFrame, ds_obs: xr.Dataset, config: Match2ObsConfig, output_dir: Path
) -> None:
    """Plot short stacked timeseries windows configured in match2obs config."""
    plotting_cfg = config.plotting.stacked_timeseries

    input_file = config.workdir / "co2_simulated.nc"
    ds = xr.open_dataset(input_file)

    stacked_dir = output_dir / "stacked_timeseries"
    stacked_dir.mkdir(parents=True, exist_ok=True)

    configured_grouping = None
    if config.sectors is not None and config.sectors.groupping is not None:
        configured_grouping = config.sectors.groupping
    sector_colors = (
        {}
        if config.sectors is None or config.sectors.colors is None
        else config.sectors.colors
    )

    all_platforms = [str(p) for p in ds["platform"].values]
    base_sites = [_site_name_from_platform(p) for p in all_platforms]

    for site in plotting_cfg.sites:
        site_indices = [
            i for i, base_site in enumerate(base_sites) if base_site == site
        ]
        if not site_indices:
            logger.warning(f"Site {site} not found in match2obs output. Skipping.")
            continue

        ds_site = ds.isel(number_of_identifier=site_indices)

        mf_sim = ds_site["mf_prior"].mean("number_of_identifier")
        mf_obs = ds_site["mf_observed"].mean("number_of_identifier")
        mf_background = ds_site["mf_background"]
        sector_series = ds_site["co2_simulated_sector"].mean("number_of_identifier")
        rho_sim = ds_site["air_density"].mean("number_of_identifier")

        for interval_name, interval in plotting_cfg.intervals.items():
            t_start = pd.Timestamp(interval.start)
            t_end = pd.Timestamp(interval.end)

            fig, axes = plt.subplots(
                4,
                1,
                sharex=True,
                figsize=(12, 11),
                gridspec_kw={"hspace": 0.0},
            )
            axes: list[plt.Axes]

            ax_total, ax_sector, ax_meteo, ax_sf = axes
            ax_rho = ax_meteo.twinx()

            mf_sim_win = mf_sim.sel(time=slice(t_start, t_end))
            mf_obs_win = mf_obs.sel(time=slice(t_start, t_end))
            mf_bg_win = mf_background.sel(time=slice(t_start, t_end))
            sector_win = sector_series.sel(time=slice(t_start, t_end))
            rho_sim_win = rho_sim.sel(time=slice(t_start, t_end))

            ax_total.plot(
                mf_sim_win["time"], mf_sim_win, label="simulated", color="tab:blue"
            )
            ax_total.plot(mf_obs_win["time"], mf_obs_win, label="observed", color="0.3")
            ax_total.plot(
                mf_bg_win["time"], mf_bg_win, label="background", color="tab:orange"
            )
            ax_total.set_ylabel("CO2 [ppm]")
            ax_total.set_title(f"{site} - {interval_name}")
            ax_total.legend()

            sector_order = [str(s) for s in sector_win["sector"].values]
            available_sectors = set(sector_order)
            groups_to_plot: dict[str, list[str]] = {}
            assigned_sectors: set[str] = set()

            if configured_grouping is not None:
                for group_name, group_members in configured_grouping.items():
                    members = [s for s in group_members if s in available_sectors]
                    if not members:
                        continue
                    groups_to_plot[group_name] = members
                    assigned_sectors.update(members)

            for sector_name in sector_order:
                if sector_name not in assigned_sectors:
                    groups_to_plot[sector_name] = [sector_name]

            for group_name, members in groups_to_plot.items():
                if not members:
                    continue
                da_group = sector_win.sel(sector=members).sum("sector")
                ax_sector.plot(
                    da_group["time"],
                    da_group,
                    label=group_name,
                    color=sector_colors.get(group_name),
                    alpha=0.85,
                )

            ax_sector.set_ylabel("CO2 contrib. [ppm]")
            ax_sector.legend(ncol=3)

            ax_rho.plot(
                rho_sim_win["time"],
                rho_sim_win,
                color="tab:purple",
                label="air density",
                alpha=0.85,
            )

            processes_t = get_all_processes(
                ds_obs,
                [f"{site}*"],
                process_name="process_t",
            )

            for process_t in processes_t:
                temperature = ds_obs["T"].sel(
                    process_t=process_t, time=slice(t_start, t_end)
                )
                if temperature.isnull().all():
                    continue
                ax_meteo.plot(
                    temperature["time"],
                    temperature,
                    label=process_t,
                    alpha=0.5,
                )

            ax_rho.set_ylabel("Air Density [kg/m³]")
            ax_meteo.set_ylabel("Temperature [°C]")
            ax_meteo.set_ylim(-10, 40)

            # Merge legends
            handles1, labels1 = ax_meteo.get_legend_handles_labels()
            handles2, labels2 = ax_rho.get_legend_handles_labels()

            ax_rho.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

            df_sf_this = df_sf.tz_localize(None).loc[t_start:t_end]
            for column in df_sf_this.columns:
                ax_sf.plot(
                    df_sf_this.index,
                    df_sf_this[column],
                    label=column,
                    alpha=0.4,
                )
            ax_sf.set_ylabel("Scaling Factor")
            ax_sf.legend(ncol=3)

            for ax in axes:
                ax.grid(True, alpha=0.3)
            axes[-1].tick_params(axis="x", rotation=45)

            output_file = stacked_dir / f"stacked_{site}_{interval_name}.png"
            fig.savefig(output_file, dpi=150, bbox_inches="tight")
            plt.close(fig)
            logger.info(f"Wrote plot: {output_file}")


def _plot_background_selection_windows(
    ds_obs: xr.Dataset, config: Match2ObsConfig, output_dir: Path
) -> None:
    """Plot CO2 and wind observations for configured background selections."""
    if config.plotting is None or config.plotting.stacked_timeseries is None:
        logger.info(
            "No plotting.stacked_timeseries config found. Skipping background selection plots."
        )
        return

    plotting_cfg = config.plotting.stacked_timeseries
    background_cfg = config.background

    ds_obs = ds_obs.sel(
        time=slice(config.observations.dt_start, config.observations.dt_end)
    )

    co2_simulated_file = config.workdir / "co2_simulated.nc"
    ds_sim = xr.open_dataset(co2_simulated_file)

    background_output_dir = output_dir / "background_selection_timeseries"
    background_output_dir.mkdir(parents=True, exist_ok=True)

    co2_processes = get_all_processes(
        ds_obs,
        background_cfg.background_processes,
        process_name="process_co2",
    )
    if background_cfg.specific_background_processes is not None:
        co2_processes += get_all_processes(
            ds_obs,
            background_cfg.specific_background_processes,
            process_name="process_co2",
        )

    if background_cfg.background_wind_processes is not None:
        wind_processes = get_all_processes(
            ds_obs,
            background_cfg.background_wind_processes,
            process_name="process_wind",
        )
    else:
        logger.warning(
            "background.background_wind_processes is not configured. Skipping background selection plots."
        )
        wind_processes = []

    mf_background = ds_sim["mf_background"]

    for interval_name, interval in plotting_cfg.intervals.items():
        fig, axes = plt.subplots(
            3,
            1,
            sharex=True,
            figsize=(12, 10),
            gridspec_kw={"hspace": 0.1},
        )

        t_start = pd.Timestamp(interval.start)
        t_end = pd.Timestamp(interval.end)

        ax_co2, ax_ws, ax_wd = axes

        # Get the data for the current time window
        ds_obs_win = ds_obs.sel(time=slice(t_start, t_end))
        mf_bg_win = mf_background.sel(time=slice(t_start, t_end))

        for co2_process in sorted(co2_processes):
            da_co2_obs = ds_obs_win["CO2"].sel(process_co2=co2_process)

            ax_co2.plot(
                da_co2_obs["time"],
                da_co2_obs,
                label=co2_process,
            )

        ax_co2.plot(
            mf_bg_win["time"],
            mf_bg_win,
            label="background used in simulation",
            color="black",
            linestyle="--",
        )
        ax_co2.set_ylabel("CO2 [ppm]")
        ax_co2.grid(True, alpha=0.3)
        ax_co2.legend()

        for wind_process in sorted(wind_processes):
            da_wind_speed = ds_obs_win["WIND_SPEED"].sel(process_wind=wind_process)
            da_wind_dir = ds_obs_win["WIND_DIR"].sel(process_wind=wind_process)

            ax_ws.plot(
                da_wind_speed["time"],
                da_wind_speed,
                label=wind_process,
            )

            ax_wd.plot(
                da_wind_dir["time"],
                da_wind_dir,
            )
        ax_ws.set_ylabel("Wind Speed [m/s]")
        ax_ws.grid(True, alpha=0.3)
        ax_ws.legend()
        ax_wd.set_ylabel("Wind Dir [deg]")
        ax_wd.grid(True, alpha=0.3)
        ax_wd.legend()
        ax_wd.tick_params(axis="x", rotation=45)

        file_name = f"background_selection_{interval_name}.png"

        output_file = background_output_dir / file_name
        fig.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Wrote plot: {output_file}")


def main() -> None:
    """Entrypoint for pygg plotting CLI."""
    parser = argparse.ArgumentParser(description="Plot pygg outputs.")

    add_config_arg(parser)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where PNG files are saved. Defaults to <workdir>/plots.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ERROR).",
    )

    args = parser.parse_args()
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=log_level,
    )

    config = read_config(args.config)
    input_file = config.workdir / "fluxie.nc"
    logger.info(f"Using match2obs output file: {input_file}")
    if not input_file.is_file():
        raise FileNotFoundError(
            f"match2obs output not found: {input_file}. Run pygg.match2obs first."
        )

    ds_obs = load_observations(config.observations)
    df_sf = pd.read_csv(
        config.workdir / "scaling_factors.csv", index_col=0, parse_dates=True
    )

    output_dir = args.output_dir or (config.workdir / "plots")
    _plot_scaling_factors(df=df_sf, output_dir=output_dir)
    _plot_background_selection_windows(
        ds_obs=ds_obs, config=config, output_dir=output_dir
    )
    _plot_stacked_timeseries_windows(
        df_sf=df_sf, ds_obs=ds_obs, config=config, output_dir=output_dir
    )
    _plot_wind_roses(input_file=input_file, output_dir=output_dir)
    _plot_co2_timeseries(input_file=input_file, output_dir=output_dir)


if __name__ == "__main__":
    main()
