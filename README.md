# GRAMM-GRAL Python package

Python package for pre- and post- processing of GRAMM-GRAL model.

The current name is pygg, but this might change in the future.

## Running  

Running gral-gramm requires many steps.

* preprocessing the inputs 
* running GRAMM 
* preprocessing GRAL emissions (using emiproc)
* running GRAL 

### Selected weather situations  
Choose only a subset of weather siutations of interest. This can be specified in the 
config.yaml.

### All weather situations

The two models need to run on all the different weather situations. 
Hopefully this is possible to run everything by running  pygg using the same config.yaml repeatedly. 
The script will check which input data was already generated. Then it will check which GRAMM situations are already simulated and prepare the ones that are not, and launch them.
One simply has to figure out how many are left to simulate and continue to lauch the script to simulate the remaining ones.
Same applies for the gral simulations. They can be started only after the gram simulations have finished. pygg will also start the simulations that are missing in the same way. 

### Only running GRAL 

If you want to run different GRAL scenarios, you can specify teh run_dir being the old gramm simulation and specify the gral_run_dir for your new simulation. Make sure you don't overwrite GRAMM files from the old simulation.


## Installation

Run the following command in the root directory of the repository:

```bash
pip install -e .
```

### Dotnet on daint

We have a version of dotnet on daint, maintained by ??? someone at Empa: 

```/apps/empa/dotnet```

We don't have acces to the dotnet SDK which is required to compile the models, so we need to build them on our personal laptops before and then copy them to daint. 

### GRAMM 

1. Install the dotnet SDK on your laptop https://dotnet.microsoft.com/en-us/download. Make sure you install the same version as available on daint.
2. Clone or download a version from https://github.com/GralDispersionModel/GRAMM
3. Open the 'src' folder in VS code
4. Run the build task *self contained exe linux*
    - (Ctrl + Shift + B) and then select the task
    - The tasks are defined in the .vscode/tasks.json file
5. Copy the the full folder with the executable to daint
    - executables are found in subfolders of bin/Release/
    - you can adapt the following command `scp -r path_from_your_computer/bin/Release/net6.0/linux-x64 daint:path_on_daint`


### GRAL

This is the same as GRAMM but the code is hosted on another repository.

## Limitations

### Not implemented features from GRAL 

The following things are not supported in pygg.

* tunnels 
* transient mode (only steady-state is supported)
* surface rougness for each cell (see file RoughnessLengthsGral.dat )
* vegetation (file Vegetation.dat and file VegetationDepoFactor.txt)

* emissions specific to a weather situation, currenlty only supports same inventory for all GRAL runs.

* specificities for PM simulations (this needs to be jointly implemented with emiproc gral module)


### Bridges in GRAL 

Currently bridges cannot be modeled with GRAL as we cannot model buildings 
having holes in them. This is a problem for bridges, as they have holes and 
the air can flow under the bridge.

If one day it should be possible, the file creation for buildings must be
adapted to accound for the small heights.
Currently one has to mannually remove the bridges from the dataset.



### Meteo 
For GRAL there exists multiple ways for providing meteo data.

In this project we choose to use only the meteogpt.dat file.

But as the previous implementation contained sonic and inputz, we 
kept the python files inside this reopository.