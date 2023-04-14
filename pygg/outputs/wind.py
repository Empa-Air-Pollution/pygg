"""Wind files are output of the GRAMM simulation.

Each weather situation has a corresponding wind file.
The stem of the file is the weather situation id.
"""
from pathlib import Path
import struct
import zipfile
import numpy as np
from pygg.outputs.utils import get_simulated_dirs
from pygg.utils import Model


def available_wind_files(run_dir: Path, model: Model) -> list[Path]:
    """Get all the files available."""
    # list the gramm run directory for gramm simulation directories
    simu_dirs = get_simulated_dirs(run_dir, model)

    # each dir contain one or more wind files
    if model == Model.GRAMM:
        suffix = ".wnd"
    elif model == Model.GRAL:
        suffix = ".gff"
    else:
        raise NotImplementedError(
            f"Unkown model {model}. Only {Model.GRAMM} and {Model.GRAL} are known"
        )

    return [f for d in simu_dirs for f in d.iterdir() if f.suffix == suffix]


def available_wind_fields(run_dir: Path, model: Model) -> dict[int, Path]:
    """Get the fields that have been generated.

    Can be used for gramm or for gral.
    """

    # get the field number from the file name
    return dict(
        sorted({int(f.stem): f for f in available_wind_files(run_dir, model)}.items())
    )


def read_wind_wnd(wind_file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a wind.wnd file from a gramm simulation.

    This function read wind.wnd file of the format 0
    """

    with open(wind_file, "rb") as f:
        data = f.read()

    N_HEADER = 20  # header, ni,nj,nk,gridsize  -> 4*integer(4*4) + 1*float(4)
    header, nx, ny, nz, dx = struct.unpack("<iiiif", data[:N_HEADER])

    datarr = np.frombuffer(data[N_HEADER:], dtype=np.short)
    datarr = np.reshape(datarr, [nx, ny, nz, 3]) * 0.01
    u = datarr[:, :, :, 0]
    v = datarr[:, :, :, 1]
    w = datarr[:, :, :, 2]

    return u, v, w


def read_wind_gff(wind_file: Path):
    """Read a GRAL wind file.

    This operation takes time because the file is huge and it has to be unzipped.
    """
    if zipfile.is_zipfile(wind_file):
        gff = zipfile.ZipFile(wind_file, "r")

        for filename in gff.namelist():
            byte_list = gff.read(filename)
            gff.close()
    else:
        with open(wind_file, mode="rb") as binfile:
            byte_list = binfile.read()

    N_HEADER = 32
    nz, ny, nx, direction, speed, akla, dxy, header = struct.unpack(
        "iiiffifi", byte_list[:N_HEADER]
    )

    if header != -1:
        raise NotImplementedError(
            "Only one format is supported at the moment. "
            f"Expected header =-1 but {header=}. "
            "See GFFRead.cs from GRAL source code for more details."
        )
    count = (nx + 1) * (ny + 1) * (nz + 1) * 3

    data = np.frombuffer(byte_list, dtype=np.short, offset=N_HEADER, count=count)

    d = data.reshape((nx + 1, ny + 1, nz + 1, 3)) * 0.01
    u = d[:, :, :, 0]
    v = d[:, :, :, 1]
    w = d[:, :, :, 2]
    return u, v, w
