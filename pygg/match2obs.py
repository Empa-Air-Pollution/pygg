"""Algorithms to match simulations to observations.

The goal is to find which weather situation corresponds to which time
base on weather observations.

Problems is that we have biases sometimes in the data.

The match 2 obs was initally described in the paper, section 2.2
https://www.sciencedirect.com/science/article/pii/S1352231017301620?via%3Dihub 

"""
from __future__ import annotations
import numpy as np
import xarray as xr
import scipy.signal


def calculate_score(
    simulated_values: xr.Dataset,
    observed_values: xr.Dataset,
    min_obs_speed: float = 2.0,
):
    """Calculate the match 2 obs score based on the algorithm developed by A. Berchet et al. .

    The simulated value is a mapping containing a arrays of size (n_weather_situtations, n_stations).
    the mapping contains the u and v velocities at the stations.

    The observed values is also a mapping and contains the same as simulated values but
    the arrays have size (n_measurements_times, n_stations)

    The returned scores have shape (n_measurements_times, n_weather_situtations) and
    contain the calculated score for all the weather situations at a given time.

    Scores are proportional to the difference between the observed values and 
    the simulated values. 

    This function does currently not perform any smoothing on the scores.
    """

    # Check the dimensions of the arrays such that they have the correct dims
    assert "time" in observed_values.dims
    assert "station" in observed_values.dims
    assert "station" in simulated_values.dims
    assert "wheather_situation" in simulated_values.dims

    # Mean value of the measurments for each station results in size (n_stations)
    mean_u_obs = observed_values["U"].mean(dim="time")
    mean_v_obs = observed_values["V"].mean(dim="time")

    # distance between the mean speed vector and the absolute value
    # root the the mean squared deviation from the mean speed
    std_weights = np.sqrt(
        (
            (observed_values["U"] - mean_u_obs) ** 2
            + (observed_values["V"] - mean_v_obs) ** 2
        ).mean(axis=0)
    )

    # Make the score for each observation for each weather situation and station
    scores = (observed_values["U"] - simulated_values["U"]) ** 2 + (
        observed_values["V"] - simulated_values["V"]
    ) ** 2

    # Speed can be obtained trought trigonometry
    obs_speed = np.sqrt(observed_values["U"] ** 2 + observed_values["V"] ** 2)
    # Clip for whathever reason I don't know, TODO: figure out why
    obs_speed = np.clip(obs_speed, min_obs_speed, None)

    # Scale score with the observed speed and the diference from mean
    weights = obs_speed * std_weights
    scores /= weights

    # Average the score over the stations
    scores = scores.mean(dim="station")

    return scores


def smooth_scoring(scores: xr.DataArray | np.ndarray, smooth_window: int = 3):
    """Smooth the scores using an exponential rolling window.

    Scores must be a 2d array of shape (n_observations, n_weather_situations).
    """

    smooth_weights = np.exp(
        -np.abs(np.arange(-smooth_window, smooth_window + 1.0)) / smooth_window
    )

    smoothed_scores = scipy.signal.convolve(
        scores, smooth_weights.reshape((-1, 1)), mode="same"
    )

    if isinstance(scores, xr.DataArray):
        # apply the same dimensions as scores  to smoothed_scores
        smoothed_scores = xr.DataArray(smoothed_scores, coords=scores.coords)

    return smoothed_scores


if __name__ == "__main__":
    # The following is a simple test of the match2obs function
    # n_stations = 3
    # n_weathers = 2
    # n_times = 4
    scores = calculate_score(
        simulated_values={
            "U": np.array(
                [
                    [0.12, 0.21, 0.31],
                    [0.13, 0.25, 0.32],
                ]
            ),
            "V": np.array(
                [
                    [0.11, 0.21, 0.32],
                    [0.12, 0.21, 0.31],
                ]
            ),
        },
        observed_values={
            "U": np.array(
                [
                    [0.1, 0.2, 0.3],
                    [0.12, 0.2, 0.3],
                    [0.13, 0.2, 0.3],
                    [0.14, 0.2, 0.3],
                ]
            ),
            "V": np.array(
                [
                    [0.1, 0.2, 0.3],
                    [0.11, 0.2, 0.3],
                    [0.12, 0.2, 0.3],
                    [0.13, 0.2, 0.3],
                ]
            ),
        },
    )
    print(scores)

    smoothed_scores = smooth_scoring(scores, smooth_window=1)

    import matplotlib.pyplot as plt

    plt.plot(scores)
    plt.plot(smoothed_scores)
