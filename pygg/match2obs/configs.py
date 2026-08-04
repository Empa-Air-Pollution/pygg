import argparse
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from pygg.match2obs import Algorithm
from pygg.match2obs.background import Background, ProcessesMergeMethod
from pygg.utils import Model
from pygg.utils.yaml import safe_load


class Match2ObsStep(StrEnum):
    """Pipeline steps that can be recomputed on demand."""

    BEST_WIND_MATCHING = "bestwindmatching"
    SCALING_FACTORS = "scalingfactors"
    AIR_DENSITY = "airdensity"
    BACKGROUND = "background"
    CO2_SIMULATED = "co2simulated"


def add_config_arg(parser: argparse.ArgumentParser):
    """Add the config argument to the parser."""
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the match2obs YAML config file.",
    )


class CataloguesConfig(BaseModel):
    """Paths to catalogue files used by match2obs."""

    dir: Path
    # Optional, as it may not be available for all runs
    # Match pygg.outputs.catalogue.Catalogues attributes for easier loading
    gral_concs: str | None = None
    gral_winds: str | None = None
    gramm_winds: str | None = None


class FilterSituationsConfig(BaseModel):
    """Filters applied to weather situations."""

    radiation: dict[str, Any] = Field(default_factory=dict)
    wind: dict[str, Any] = Field(default_factory=dict)
    stability: dict[str, Any] = Field(default_factory=dict)


class WindMatchingConfig(BaseModel):
    """Configuration for wind matching."""

    n_best_situations: int = 5
    minimum_stations: int = 5
    model: Model = Model.GRAL
    algorithm: Algorithm = Algorithm.DIR_SPEED_PAPER
    algorithm_parameters: dict[str, Any] = Field(default_factory=dict)
    smoothing_window: int | None = None
    radiation_filter: bool = True
    stability_filter: bool = True
    stability_filter_distance: int = 1
    wind_filter: bool = False
    wind_filter_process: str | None = None

    @field_validator("algorithm", mode="before")
    @classmethod
    def _parse_algorithm(cls, value: Algorithm | str) -> Algorithm:
        """Accept enum values and human-friendly strings in YAML configs."""
        if isinstance(value, Algorithm):
            return value

        if isinstance(value, str):
            normalized = value.strip().upper().replace("-", "_").replace(" ", "_")
            try:
                return Algorithm[normalized]
            except KeyError as exc:
                valid_algorithms = ", ".join(a.name.lower() for a in Algorithm)
                raise ValueError(
                    "Invalid wind_matching.algorithm "
                    f"{value!r}. Valid values: {valid_algorithms}."
                ) from exc

        raise TypeError(
            "wind_matching.algorithm must be one of: "
            "Algorithm enum, algorithm name string"
        )


class ObservationsConfig(BaseModel):
    """Observation input configuration."""

    sensate_nc: Path
    dt_start: datetime | None = None
    dt_end: datetime | None = None

    stability_file: Path | None = None


class AirDensityCalculationConfig(BaseModel):
    """Settings for time-dependent air density estimation at CO2 sites."""

    air_density_processes: list[str] = Field(min_length=2)


class BackgroundConfig(BaseModel):
    """Background CO2 concentration configuration."""

    # Method to compute the background
    background_method: Background = Background.PROCESS_MEAN
    # CO2 processes to use/aggregate for the background estimation
    background_processes: list[str]
    # Wind processes to use for methods requring wind
    background_wind_processes: list[str] | None = None
    # Method used to merge multiple wind processes into one timeseries.
    background_wind_processes_merge_method: ProcessesMergeMethod = (
        ProcessesMergeMethod.MEAN
    )
    # Reference process to use for methods using wind matching
    reference_process: str | None = None
    # For methods using a specific background process
    # for example a urban background process in a city
    specific_background_processes: list[str] | None = None

    out_dir: Path | None = None


class VPRMVariable(StrEnum):
    """Variable to extract from a VPRM output file."""

    NEE = "nee"
    GEE = "gee"
    RE = "re"


class VPRMProfileConfig(BaseModel):
    """Pre-computed VPRM profile for one emission sector."""

    file: Path
    vprm_variable: VPRMVariable = VPRMVariable.NEE
    name: str | None = None


class HDDProfilesConfig(BaseModel):
    """Heating degree day profile inputs."""

    dhw_profile: str
    heating_profile: str
    temperature_processes: list[str] = Field(min_length=1)
    dhw_scaling: float
    min_heating_T: float
    inside_T: float


class HeatingProfilesConfig(BaseModel):
    """Heating profile configuration."""

    hdd: HDDProfilesConfig


class YamlProfileConfig(BaseModel):
    """Profile loaded directly from a YAML file in the profile directory."""

    yaml: str


class ObservationsProfileConfig(BaseModel):
    """Profile derived from observed process time series."""

    variable: str
    processes: list[str] = Field(min_length=1)


class ObservationsEmissionProfileConfig(BaseModel):
    """Observed profile configuration for one emission sector."""

    observations: ObservationsProfileConfig


class TimeseriesProfileConfig(BaseModel):
    """Profile derived from a timeseries file."""

    timeserie: str | Path
    interpolation_method: str = "nearest"  # Method for reindexing/interpolating the timeseries

EmissionProfileEntry = (
    YamlProfileConfig
    | HeatingProfilesConfig
    | ObservationsEmissionProfileConfig
    | VPRMProfileConfig
    | TimeseriesProfileConfig
)


class EmissionProfilesConfig(BaseModel):
    """Emission profile configuration with validated named profile entries."""

    model_config = ConfigDict(extra="allow")
    __pydantic_extra__: dict[str, EmissionProfileEntry] = Field(init=False)

    yml_dir: Path

    @property
    def named_profiles(self) -> dict[str, EmissionProfileEntry]:
        """Return additional named emission profile entries."""

        return dict(self.__pydantic_extra__ or {})


class LoggingConfig(BaseModel):
    """Logging settings for match2obs command line."""

    level: str


class CRSConversionConfig(BaseModel):
    """CRS conversion settings for match2obs command line."""

    data: str
    model: str


class ExtractionConfig(BaseModel):
    """Configuration for the catalogue extraction step."""

    return_cubes: bool = False
    extraction_heights_pixels: dict[str, int] = Field(default_factory=dict)
    radiuses: dict[str, float] = Field(default_factory=dict)
    files_of_catalogue: dict[str, Path] = Field(default_factory=dict)
    weather_situations: list[int] | None = None
    crs_conversion: CRSConversionConfig | None = None


class SourceGroupsConfig(BaseModel):
    """Configuration for the source groups to extract."""

    mapping: dict[int, str] = Field(default_factory=dict)


class SectorsConfig(BaseModel):
    """Configuration for the sectors to extract."""

    colors: dict[str, str] | None = None
    groupping: dict[str, list[str]] | None = None


class PlotIntervalConfig(BaseModel):
    """Named date interval used for plotting."""

    start: datetime
    end: datetime


class StackedTimeseriesPlotConfig(BaseModel):
    """Configuration for stacked short-timeseries plots."""

    enabled: bool = True
    sites: list[str] = Field(default_factory=list)
    intervals: dict[str, PlotIntervalConfig] = Field(default_factory=dict)


class PlottingConfig(BaseModel):
    """Optional plotting configuration for post-processing CLIs."""

    stacked_timeseries: StackedTimeseriesPlotConfig | None = None


class Match2ObsConfig(BaseModel):
    """Minimal typed config for the match2obs command line."""

    steps_to_recalculate: set[Match2ObsStep] = Field(default_factory=set)
    workdir: Path
    gg_run_dir: Path
    catalogues: CataloguesConfig
    filter_situations: FilterSituationsConfig
    wind_matching: WindMatchingConfig | None = None
    observations: ObservationsConfig
    air_density_calculation: AirDensityCalculationConfig | None = None
    background: BackgroundConfig
    emission_profiles: EmissionProfilesConfig
    logging: LoggingConfig
    extraction: ExtractionConfig
    source_groups: SourceGroupsConfig
    timezone: str = "UTC"  # Default timezone for the scaling factors
    sectors: SectorsConfig | None = None
    plotting: PlottingConfig | None = None


def read_config(config_file: Path) -> Match2ObsConfig:
    """Read and validate a match2obs YAML configuration file."""
    if not config_file.is_file():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    with config_file.open("r", encoding="utf-8") as f:
        raw_config = safe_load(f)

    if raw_config is None:
        raise ValueError(f"Config file is empty: {config_file}")
    if not isinstance(raw_config, dict):
        raise ValueError("Config root must be a mapping (YAML object).")

    try:
        return Match2ObsConfig.model_validate(raw_config)
    except ValidationError as exc:
        raise ValueError(f"Invalid match2obs config in {config_file}:\n{exc}") from exc
