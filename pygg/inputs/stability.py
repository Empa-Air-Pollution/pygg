from os import PathLike
import pandas as pd
import numpy as np
from enum import Enum, auto
import matplotlib.pyplot as plt


class Method(Enum):
    PASQUILL_GIFFORD = auto()
    GOLDER = auto()
    PHOENICS = auto()


# some constants
z = 112.0  # altitude of Eddy covariance measurement above ground (m)
d = 8.0  # displacement height (approximation, 0.6 to 0.8 times building height)
z0 = 0.5  # roughness length

classes = ["A", "B", "C", "D", "E", "F", "G", "U"]


def calculate_stability_letter(obukov_length: np.ndarray, method: Method) -> np.ndarray:
    stability = np.full(obukov_length.shape, "A", dtype="<U1")

    if method == Method.PASQUILL_GIFFORD:
        zeta = (z - d) / obukov_length
    else:
        zeta = 1 / obukov_length

    match method:
        case Method.PASQUILL_GIFFORD:
            limits = [-2.0, -0.5, -0.1, 0.1, 0.5, 2.0]
        case Method.GOLDER:
            limits = [-0.073, -0.018, -0.003, 0.003, 0.016]
        case Method.PHOENICS:
            am = np.array([-11.4, -26.0, -123, 1, 123, 26])
            bm = np.array([0.1, 0.17, 0.3, 1, 0.3, 0.17])
            lmean = am * z0**bm
            linv = 1 / lmean
            linv[3] = 0.0
            limits = (linv[0:5] + linv[1:6]) / 2.0
        case _:
            raise ValueError(f"Unknown method: {method}")

    for i, limit in enumerate(limits):

        stability = np.where(zeta > limit, classes[i + 1], stability)

    stability[~np.isfinite(zeta)] = "U"  # Nan values get to unknown

    return stability


def load_eddy_flux_file(
    eddyflux_file: PathLike,
    quality: int = 0,
) -> pd.DataFrame:
    """

    Quality: if 0, high quality only, 1, moderate and 2 is low quality
    """
    df = pd.read_csv(
        eddyflux_file, parse_dates=["timeseries"], usecols=["timeseries", "L", "qc_H"]
    )
    df.loc[df["qc_H"] > quality, "L"] = np.nan
    df = df.set_index("timeseries").resample("h").mean()
    return df


if __name__ == "__main__":

    import matplotlib.ticker as ticker

    plt.switch_backend("agg")

    file = "/capstor/store/cscs/c2sm/amrs/gg/zurich/flux_hardau/Hardau_Flux_data_2025_08_from_stavros.csv"

    df = load_eddy_flux_file(file, quality=1)
    df["stability_class"] = calculate_stability_letter(
        df["L"].values, method=Method.PHOENICS
    )

    # Get the season
    df["season"] = df.index.month % 12 // 3
    my_seas = ["MAM", "JJA", "SON", "DJF"]
    seas_tit = ["(a) Spring", "(b) Summer", "(c) Autumn", "(d) Winter"]

    fig, axs = plt.subplots(1, 4, figsize=(10, 4), layout="constrained", sharey=True)

    for i in range(4):
        counts = np.zeros((len(classes), 24))
        season = my_seas[i]
        season_title = seas_tit[i]
        ax = axs[i]

        df_this = df[df["season"] == i]

        # loop over hours and fill array
        for i in range(24):
            df_hour = df_this.loc[df_this.index.hour == i + 1]

            for j, lab in enumerate(classes):
                counts[j, i] = len(df_hour[df_hour["stability_class"] == lab])

        ax.stackplot(range(1, 25), counts / counts.sum(axis=0), labels=classes)

        ax.set_title("")
        ax.set_title(season_title, loc="left")
        ax.xaxis.label.set_size(14)
        ax.yaxis.label.set_size(14)

    ax.legend(loc="upper right")
    axs[0].set_ylabel(f"Probability density", fontsize=14)
    for i, ax in enumerate(axs.flatten()):
        if i != 0:
            ax.set_ylabel("")
        ax.set_xlabel("Hour (UTC)")
        # set minor xticks every 3 hours and major ticks every 6 hours
        ax.xaxis.set_major_locator(ticker.MultipleLocator(6))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(3))
    out_file = (
        "/capstor/store/cscs/c2sm/amrs/gg/zurich/flux_hardau/stability_classes.png"
    )
    fig.savefig(out_file)
    print(out_file)
