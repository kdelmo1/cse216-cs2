import numpy as np
import pickle
import mujoco
from stable_baselines3 import PPO
from scipy.spatial.transform import Rotation
from amiga import Amiga

class AmigaRL(Amiga):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.policy_loaded = False
        self.step_count = 0
        
        try:
            self.controller = PPO.load("amiga_policy_refined.zip", device="cpu")
            print("✓ PPO Policy Loaded Successfully!")
            self.policy_loaded = True
        except Exception as e:
            print(f"✗ Error loading policy: {e}")
            self.controller = None

        self.obs_mean = None
        self.obs_var = None
        self.epsilon = 1e-8
        
        if self.policy_loaded:
            try:
                with open("vec_normalize_refined.pkl", "rb") as f:
                    vec_normalize = pickle.load(f)
                self.obs_mean = vec_normalize.obs_rms.mean
                self.obs_var = vec_normalize.obs_rms.var
                print("✓ Normalization stats loaded!")
            except Exception as e:
                print(f"✗ Normalization failed: {e}")
                self.policy_loaded = False

    def _get_obs(self, model, data):
        try:
            body_name = f"frame_{self.instance_id}"
            body_id = model.body(body_name).id
            
            # Orientation
            quat = data.xquat[body_id]
            r = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
            yaw, pitch, roll = r.as_euler('zyx')

            # Position
            pos = data.xpos[body_id] 

            # Velocity
            vel = data.cvel[body_id]
            speed = np.linalg.norm(vel[3:6])
            
            # Normalized Distance to Goal
            dist_to_goal = 30.0 - pos[0]
            normalized_dist = dist_to_goal / 30.0
           
            obs = np.array([roll, pitch, yaw, pos[1], speed, normalized_dist], dtype=np.float32)
            
            # Debug first few steps
            if self.step_count < 3:
                print(f"[{self.step_count}] Pos: ({pos[0]:.1f}, {pos[1]:.1f}), Yaw: {yaw:.2f}, Speed: {speed:.2f}")
            
            return obs
            
        except Exception as e:
            return np.zeros(6, dtype=np.float32)

    def control(self, model, data):
        self.step_count += 1
        
        # Fallback if no policy
        if not self.policy_loaded or not self.controller:
            scale = 3.0
            self.target_velocities = (scale, scale, scale, scale)
            super().control(model, data)
            return

        yaw = raw_obs[2]
        if abs(yaw) > 2.5: 
            raw_obs[2] = 0.0
            invert_throttle = True
            if self.step_count == 1:
                print("⚠ Robot spawned backwards - inverting controls")
        else:
            invert_throttle = False
        
        # Normalize
        if self.obs_mean is not None:
            obs = np.clip(
                (raw_obs - self.obs_mean) / np.sqrt(self.obs_var + self.epsilon),
                -10.0, 10.0
            )
        else:
            obs = raw_obs

        try:
            action, _ = self.controller.predict(obs, deterministic=True)
            
            throttle = float(action[0])
            turn = float(action[1])
            
            if invert_throttle:
                throttle = -throttle
            
            scale = 0.5
            
            left_speed = (throttle + turn) * scale
            right_speed = (throttle - turn) * scale
            
            left_speed = np.clip(left_speed, -5.0, 5.0)
            right_speed = np.clip(right_speed, -5.0, 5.0)
            
            if self.step_count < 3:
                print(f"  Action: throttle={throttle:.2f}, turn={turn:.2f} -> L={left_speed:.2f}, R={right_speed:.2f}")
            
            self.target_velocities = (left_speed, left_speed, right_speed, right_speed)
            
        except Exception as e:
            print(f"Control error: {e}")
            self.target_velocities = (3.0, 3.0, 3.0, 3.0)
        
        super().control(model, data)