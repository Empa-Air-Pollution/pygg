from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys

from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Iterable
from pygg.utils import Model


logger = logging.getLogger("pygg.run.utils")


@dataclass
class SlurmParameters:
    """Parameters for the slurm jobs (e.g. on daint).

    These are specified in the config['slurm'] (or config['daint'] for older configs).
    If not given, the simulations are run locally with bash.
    """


    account: str = "em05"
    partition: str = "normal"
    runtime: str  = "00:30:00"
    nodes: int = 1
    mem: str | None = None
    email: str | None = None




@dataclass
class RunFiles:
    """Abstract dataclass for a class that stores run files.
    
    Run files should be only inputs and outputs of the model.
    This can contain some parsed output files.
    It does not include raw input data files that have not been processed.
    The raw files should be specified in the config file.
    """

    run_dir: Path
    model: Model = field(init=False)

    dll: Path = field(init=False)
    grid_geb: Path = field(init=False)
    grid_shp: Path = field(init=False)
    crs_file: Path = field(init=False)
    meteopgt: Path = field(init=False)

    job_file: Path = field(init=False)
    log_file: Path = field(init=False)

    catalogue_nc: Path = field(init=False)

    def __post_init__(self):
        if self.run_dir is None:
            raise ValueError("run_dir is None")
        self.run_dir = Path(self.run_dir)
        self.crs_file = self.run_dir / "crs.txt"
        self.shape_dir = self.run_dir / "shape_files"
        self.shape_dir.mkdir(exist_ok=True)
        self.grid_shp = self.shape_dir / f"{self.model.value}.shp"

        self.catalogue_nc = self.run_dir / "catalogue.nc"
        self.meteopgt = self.run_dir / "meteopgt.all"

    def symlink_to(self, path: PathLike) -> None:
        """Symlink the files to a directory.

        :arg path: The directory where the files should be symlinked.
        """
        raise NotImplementedError()

    def dir_simu(self, weather_situation_id: int) -> Path:
        """Return the directory of the simulations with the given weather situation id."""
        return self.run_dir / f"{self.model.value}_{weather_situation_id:05d}"

    @property
    def outputs_nc(self) -> Path:
        """NC file containing all the output of a simulation."""
        return self.run_dir / "outputs.nc"

def define_ranges_of_weather_situations(
    weather_situations: Iterable[int],
) -> list[tuple[int, int]]:
    """Define the ranges of the weather situations based on the given weather situations.

    :arg weather_situations: The number of the weather situations to simulate.
    """
    ranges = []

    range_started = None
    for i in range(1, max(weather_situations) + 1):
        if i in weather_situations:
            if range_started is None:
                # start a range
                range_started = i
        else:
            if range_started is not None:
                # stop the range
                ranges.append((range_started, i))
                range_started = None

    # Add the last range if needed
    if range_started is not None:
        ranges.append((range_started, i + 1))

    return ranges


def distribute_ranges(
    ranges: list[tuple[int, int]], max_jobs: int = 20
) -> list[tuple[int, int]]:
    """Distribute the ranges to optimize based on the number of jobs."""
    # Sort the ranges by size
    def sort_ranges(ranges):
        return sorted(ranges, key=lambda r: r[1] - r[0], reverse=True)

    if len(ranges) >= max_jobs:
        # Already too many jobs
        # Take only the largest jobs
        return sort_ranges(ranges)[:max_jobs]

    while len(ranges) < max_jobs:
        ranges = sort_ranges(ranges)
        # split the first job (longest range)
        start, end = ranges.pop(0)
        if end - start <= 1:
            # Too small to split
            # Add back the range and return
            ranges.append((start, end))
            return ranges
        # split the range in two ranges
        mid = (start + end) // 2
        ranges.append((start, mid))
        ranges.append((mid, end))

    return ranges


def jobs_in_queue() -> list[str]:
    # get the user name
    user = os.environ["USER"]

    # call squeue returning only the name of the jobs
    squeue = subprocess.Popen(
        ["squeue", "-u", user, "-O", "name"], stdout=subprocess.PIPE
    )

    # get the output
    output = squeue.communicate()[0]

    # decode the output
    output = output.decode("utf-8")

    # split the output into lines
    output = output.split("\n")

    return output[1:-1]


def model_jobs_in_queue(model: Model) -> list[int]:
    """Return the job ids of the running model jobs."""

    prefix = f"{model.value}_"
    # Remove and convert to integers
    return [int(line[6:]) for line in jobs_in_queue() if line.startswith(prefix)]



def find_bash() -> str:
    """Return the path to a bash executable.

    On Windows, Git Bash is preferred over the WSL ``bash.exe`` in System32,
    as the job scripts use Windows paths (``C:/...``) that WSL cannot resolve.
    Git Bash is often not on PATH (e.g. in a plain or admin PowerShell).
    """
    if sys.platform != "win32":
        bash = shutil.which("bash")
        if bash is None:
            raise FileNotFoundError("Could not find 'bash' on PATH.")
        return bash

    candidates = []
    git = shutil.which("git")
    if git is not None:
        # .../Git/cmd/git.exe -> .../Git/bin/bash.exe
        candidates.append(Path(git).resolve().parent.parent / "bin" / "bash.exe")
    for env_var in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)", "LOCALAPPDATA"):
        base = os.environ.get(env_var)
        if base:
            candidates.append(Path(base) / "Git" / "bin" / "bash.exe")
            candidates.append(Path(base) / "Programs" / "Git" / "bin" / "bash.exe")
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)

    bash = shutil.which("bash")
    if bash is not None and "system32" not in bash.lower():
        return bash

    raise FileNotFoundError(
        "Could not find Git Bash (bash.exe). Install Git for Windows or add its"
        " 'bin' folder to PATH."
    )


def run_sim(job_file: Path, wait: bool = True, slurm: bool = True):
    """Run a simulation using sbatch, or locally using bash if slurm is False."""

    logger.info(f"Starting {job_file=}")

    if slurm:
        os.system(f"sbatch {'--wait' if wait else ''} {job_file}")
    else:
        process = subprocess.Popen(
            [find_bash(), job_file.name],
            cwd=job_file.parent,
            stdin=subprocess.DEVNULL,
        )
        if wait:
            process.wait()


if __name__ == "__main__":
    print(jobs_in_queue())
    print(model_jobs_in_queue(Model.GRAMM))
