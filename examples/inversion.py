import xarray as xr
import pandas as pd
import datetime
import numpy as np


def run_inversion(obs, sim, time1, time2, station_err, emission_err, 
    time_dependent_x = False,
    time_dependent_station_err = False,
    optimize_background = False, 
    include_prior_correlation = False,
    is_background_category = None,
    tau = 1 ):
    """Algorithm for the inversion of the emissions using the Kalman filter
    obs: observed data, already selected for desired optimization period, xarray with time and site coordinates
    sim: simulated data, already selected for desired optimization period, xarray with time, site and category coordinates
    time1: start time for the inversion
    time2: end time for the inversion
    station_err : array with the uncertainty of the stations, one value for each site(not yet squared). 
                  If time_dependent_station_err = True, it should be a dataset containing a different error per month. 
    emission_err: Squared uncertainty of the emissions
    time_dependent_x: If True, the state vector x is time-dependent (e.g. for each day of the year)
    time_dependent_station_err: If True, the station error is time-dependent (e.g. for each month)
    include_prior_correlation: If True, the off-diagonal elements of the covariance matrix B are adapted for all time steps (for each category)
    optimize_background: If True, the off-diagonal elements of the covariance matrix B are adapted for background-categories only (not really useful, but in case that required)
    is_background_category: Array with boolean values, True if the category is a background category, False otherwise
    tau : 1 # correlation lenghts in days
    """

    # Get the dimensions
    nbr_categories = sim.shape[0]
    nbr_times = sim.shape[1]
    nbr_sites = sim.shape[2]
    
    ## ---------------- y_obs ----------------------##
    # observation vector y_obs:
    # make a 1D vector with all sites stacked one after the other, for all selected times
    ds_y_obs = obs.stack(all_sites_and_times=("site", "time"))
    y_obs = ds_y_obs.values  # 1xm vector, s1d1, s1d2, ..., s1dn, s2d1, s2d2, ... s2dn, ... (s= station, d=day)
    #dont use nans
    mask_nan = ~np.isnan(y_obs)
    y_obs = y_obs[mask_nan] # 1xm 
    print("y_obs shape:")
    print(y_obs.shape)

    ## ---------------- H ----------------------##
    # simulation matrix H:
    # If we optimize for chunks of e.g. 1 week, there is no time dependency in the state vector and we have only one column per category (case 2). 
    # However, if we use a time-dependent state vector (e.g. optimize for each day of the year), we need to construct a different H matrix, 
    # with values only in the corresponding day-column and zeros otherwise (case 1).

    # case 1: time-dependent state vector
    if time_dependent_x:
        # Initialize the H matrix
        H = np.zeros((nbr_times * nbr_sites, nbr_categories * nbr_times))
        # Fill the H matrix
        for c in range(nbr_categories):
            for t in range(nbr_times):
                for s in range(nbr_sites):
                    H[s * nbr_times + t, c * nbr_times + t] = sim[c, t, s] # categories and time vs. site and time

    else:
        # case 2: no time-dependency in the state vector, just categories
        # make a matrix with all sites and times stacked one after the other, for all categories as columns:
        ds_H = sim.stack(all_sites_and_times=("site", "time")).T
        H = ds_H.values  # n x m matrix

    #if optimize_background:
        # set the values that are not part of the specific day-column to zero??
        
    # remove for each category the rows with nans
    H = H[mask_nan,:]
    
    print("H shape:")
    print(H.shape)

    ## ---------------- x_a ----------------------##
    ## A priori state vector
    # Should contain only 1s, as we use our simulations (derived from the given inventory) as a priori state
    # This is the vector x_a in the Bayesian inversion
    x_a = np.ones(H.shape[1])  # n x 1 vector

    print("x_a shape:")
    print(x_a.shape)

    ## ---------------- R ----------------------##
    # Error covariance matrix model-observation error covariance matrix R (or observational error covariance matrix S_obs)
    # We assume that the error is given by the station statistics (crmse of obs-sim)

    # Get a vector with repeated crmse for each station and time step.
    # For each station, use a constant crmse for all time steps
    if time_dependent_station_err:
        # Construct the array with repeated site errors depending on the month
        errs_per_time_and_site = construct_monthly_site_error_array(station_err, obs)[mask_nan] 
    else:
        errs_per_time_and_site = np.stack(
            [np.repeat(r, len(obs.time)) for r in station_err], axis=0
        ).flatten()[mask_nan]  #  m x m matrix with m = len(time)xlen(sites), mask station and times with nan

    # The matrix should have for each station the crmse of that station (same for each time step)
    R = np.diag(np.ones(H.shape[0]) * errs_per_time_and_site**2)

    # if seasonal_errors: # use seasonal obs-sim statistics

    ## ---------------- B ----------------------##
    # Define the emission uncertainty error covariance matrix B (apriori error covariance matrix S_a)
    B = np.diag(emission_err)
    if include_prior_correlation or optimize_background:
        # set the off-diagonal elements of the covariance matrix B
        # Be sure to only consider correlations within each category-block
        block_size = B.shape[0] // nbr_categories

        for block in range(nbr_categories): # for each category block
            start = block * block_size
            end = start + block_size
            for i in range(start, end):
                for j in range(start, end):
                    if optimize_background and (is_background_category[i] == False or is_background_category[j] == False): 
                            # only adapt the elements for the background, not for other categories
                            continue
                    else:
                        if i == j:
                            #B[i, j] = 0.01**2 # diagonal elements (should already be set before)
                            continue
                        else:
                            dT = abs(i-j) # time difference in days
                            B[i, j] = B[i,i] * B[j,j] * np.exp(-dT/tau) # off-diagonal elements
        
        # # faster version (should be the same)
        # for block in range(nbr_categories):  # for each category block
        #     start = block * block_size
        #     end = start + block_size
        #     indices = np.arange(start, end)
            
        #     if optimize_background and (is_background_category[i] == False or is_background_category[j] == False): 
        #             # only adapt the elements for the background, not for other categories
        #             continue
        #     else:
        #         #mask = np.ones((block_size, block_size), dtype=bool)
            
        #         dT = np.abs(indices[:, None] - indices[None, :])
        #         B_block = B[start:end, start:end]

        #         mask = np.ones((B_block.shape[0],B_block.shape[1]), dtype=bool)
        #         np.fill_diagonal(mask, False) # set all diagonals to False, to only adapt off_diagonal elements

        #         # Calculate the off-diagonal elements using np.outer
        #         full_correl = (B_block.diagonal() * B_block.diagonal()) * np.exp(-dT/tau)
                
        #         # Apply the mask to off-diagonal elements only
        #         #mask_off_diag = mask & (np.eye(block_size) == 0)
        #         B_block[mask] = full_correl[mask]
        #         B[start:end, start:end] = B_block

    ## ---------------- Kalman filter ----------------------##
    ## Apply the Kalman filter
    # The Kalman filter is applied in the following way:
    # x = x_a + K * (y_obs - H * x_a)
    # K = B * H^T * (H * B * H^T + R)^-1
    # State covariance matrix P = (I - K * H) * B
    # The Kalman filter is applied for each time step separately
    # I is the identity matrix
    #print(f"\n Run the Kalman filter for {time1} to {time2}")
    K = (B @ H.T) @ np.linalg.inv(H @ B @ H.T + R)  ## Apply the Kalman filter

    x = x_a + K @ (y_obs - H @ x_a)

    # State covariance matrix:
    P = (np.eye(H.shape[1]) - K @ H) @ B

    return x, K, P, y_obs, H, R, B


    

def construct_monthly_site_error_array(site_error, obs):
    '''
    # Function to construct the array with repeated site errors for different months
    '''
    # Get the number of sites and time steps
    num_sites = len(obs.site)
    num_time_steps = len(obs.time)
    
    # Initialize an empty list to store the repeated site errors
    repeated_site_errors = []
    
    # Iterate over each site
    for site in obs.site.values:
        
        # Create an array to store the repeated site error for the current site
        repeated_site_err = np.zeros(num_time_steps)
        
        # Iterate over each time step
        for i in range(num_time_steps):
            # Get the month for the current time step
            month = obs.time.dt.month.values[i]
            
            # Get the site error for the current month
            repeated_site_err[i] = site_error.sel(site=site, month=month).values
        
        # Append the repeated site error to the list
        repeated_site_errors.append(repeated_site_err)
    
    # Flatten the list of repeated site errors into a single array
    repeated_site_errors_array = np.concatenate(repeated_site_errors)
    
    return repeated_site_errors_array

