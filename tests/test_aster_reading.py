
from pygg.inputs.aster import _load_topo_data
from pygg.inputs.topography import load_topo_data
from pygg.test_utils.grids import  ZH_GRID_LV95
from pygg.test_utils import TestPaths


def test_load_topo_data():
    arr = _load_topo_data(TestPaths.ASTER, (9, 45, 10, 46))

def test_aster_for_grid():
    aster = load_topo_data(TestPaths.ASTER, ZH_GRID_LV95)



