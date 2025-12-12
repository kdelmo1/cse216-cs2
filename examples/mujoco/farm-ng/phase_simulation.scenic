from amiga import Amiga, Plant
from scenic.simulators.mujoco.model import Ground, Hill, Terrain
from scenic.simulators.mujoco.simulator import MujocoSimulator
from scenic.simulators.mujoco.sensors import MujocoRGBSensor, MujocoSSSensor

param timestep = 0.01

simulator MujocoSimulator(base_xml_file='amiga_base.xml', use_viewer=True)

hill1 = new Hill at (3, 0, 0), with height 2, with spread 0.3, with width 6, with length 6

new Ground at (0, 0, 0),
    with width 20,
    with length 20,
    with gridSize 50,
    with terrain (hill1,)

ego = new Amiga at (-5, 0, 0.5),
    with sensors {
        "rgb_camera": MujocoRGBSensor(
            offset=(4.0, 0, 1.5),    
            width=640,               
            height=480,              
            attributes={"fovy": 60}
        )
    }

behavior SimpleDriving():
    while True:
        self.motor_commands = [2.5, 2.5, 2.5, 2.5]
        wait

ego.behavior = SimpleDriving()
terminate after 15 seconds