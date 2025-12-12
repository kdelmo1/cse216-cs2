from amiga import Amiga, Plant
from scenic.simulators.mujoco.model import Ground, Hill, Terrain
from scenic.simulators.mujoco.simulator import MujocoSimulator
from scenic.simulators.mujoco.sensors import MujocoRGBSensor, MujocoSSSensor

simulator MujocoSimulator(base_xml_file='amiga_base.xml', use_viewer=True)

behavior FailDriving():
    while True:
        self.motor_commands = [3.0, 3.0, 3.0, 3.0]
        wait

hill1 = new Hill at (0, 0, 0), with height 0.9, with spread 1.0, with width 4, with length 4

new Ground at (0, 0, 0),
    with width 30,
    with length 30,
    with terrain (hill1,),

ego = new Amiga at (-5, 0, 0)
ego.behavior = FailDriving()

terminate after 25 seconds