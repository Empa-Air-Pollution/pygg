# Notes concerning analyses by leob
Track some checks and changes. To see the file history, please use git. 

## Match2obs

### Selection of weather situations

#### Match2obs properties
* Min. number of best available wind sensors for match2obs: set to 5 (`MIN_STATIONS = 5`) according to May et al. 2024 for Zurich (noting changed) 
* Number of best weather situations to be averaged: set to 5 (`N_BEST_SITUATIONS = 5`) to be consistent with May et al. 2024 (before it was also =5, but treated differently (.sel instead of .isel) so that 6 best situations were selected!)
* Filter situations after finding the best score: 
    * Rad-filter makes sense (caution: we have to allow also slightly negative values!): allow only radiation that is allowed in each stability class
    * Wind-filter (exclude wind speeds that are not allowed in a specific stability class): not used because of 2 reasons: 
        * Difficult to know which wind should be used as a reference (which station)
        * At different stations, the observed and simulated the windspeed is often lower than the background wind assumed for a specific situation, so it makes no sense to exclude all of them

#### Wind differences
* Wind differences between observations ans simulations: the wind-direction agrees better for higher weather situation ids (=larger wind speed), but the wind-speed agrees then less good (which makes sense):  
![](./readme_figs/wind_diff_sim_obs_forWS.png) 
(figure done in check_weather_situations_leob.ipynb)

#### Number of stations used in match2obs
Number of stations used in match2obs before the sensor-data update (new metadata for sensors and thus more sensors are used) using MIN_STATIONS=5:  
![](./readme_figs/match2obs_nbrStations_used.png)



### Improvement of Match2obs
Did the match2obs improve after changing the wind-direction mistakes (wrong simulated wind direction by 180deg)  
(figures done in match2obs_leob.ipynb)

1. CO2-concentrations at Zürich Kaserne station (zue), a selected period by eye. => seems to improve!

Before change             |  After change
:-------------------------:|:-------------------------:
![](./readme_figs/concs_zue_match2obs_old.png)  |  ![](./readme_figs/concs_zue_match2obs_new.png)

2. CO2-concentrations at Badenerstrasse (zbas) => seems to improve when low values, but peaks not always!

Before change             |  After change
:-------------------------:|:-------------------------:
![](./readme_figs/zbas_winter_oldmatch2obs.png)  |  ![](./readme_figs/zbas_winter.png)

3. CO2-concentrations depending on wind direction at Wollishofen (zhwh) ("concentration wind rose" (it should be ppm, not m/s!))

**Observations at ZHWH**

<img src="./readme_figs/conc_windrose_obs_zhwh.png"  style="width:400px;"/>

Sim. before change        |  Sim. after change
:-------------------------:|:-------------------------:
![](./readme_figs/conc_windrose_sim_old_zhwh.png) |  ![](./readme_figs/conc_windrose_sim_new_zhwh.png) 