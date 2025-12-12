from amiga import Amiga, Plant
from scenic.simulators.mujoco.model import Ground, Hill
from scenic.simulators.mujoco.simulator import MujocoSimulator

param timestep = 0.01

simulator MujocoSimulator(base_xml_file='amiga_base.xml', use_viewer=True)

hill_y = Range(-3, 3)

hill1 = new Hill at (10, hill_y, 0), 
    with height Range(0.1, 0.6), 
    with spread 6.0,              
    with width Range(15, 25), 
    with length Range(15, 25),
    facing Range(0, 360) deg

new Ground at (0, 0, 0),
    with width 50,
    with length 50,
    with gridSize 50,
    with terrain (hill1,)

ego = new Amiga at (3, 0, 0.5)