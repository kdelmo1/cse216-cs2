import gymnasium as gym
import scenic
import numpy as np
import os
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from scenic.simulators.mujoco.simulator import MujocoSimulator
from scenic.gym.envs.scenic_gym import ScenicGymEnv

# --- CONFIGURATION ---
SCENARIO_FILE = "amiga_terrain.scenic" 
OLD_POLICY = "amiga_policy.zip"         
OLD_STATS = "vec_normalize.pkl"        
NEW_POLICY = "amiga_policy_refined"
TIMESTEPS = 100_000                  

def make_env():
    # OBS SPACE: 6 dimensions [Roll, Pitch, Yaw, Y, Speed, Dist_to_Goal]
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
    
    # ACT SPACE: 2 dimensions [Throttle, Turn]
    act_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)

    scenario = scenic.scenarioFromFile(SCENARIO_FILE)
    
    simulator = MujocoSimulator(use_viewer=False)

    env = ScenicGymEnv(
        scenario=scenario,
        simulator=simulator,
        observation_space=obs_space,
        action_space=act_space,
        max_steps=1000 
    )
    return Monitor(env)

if __name__ == "__main__":
    # 1. Create environment.
    env = DummyVecEnv([make_env])
    
    # 2. Load normalization statistics.
    if os.path.exists(OLD_STATS):
        print(f"Loading normalization stats from {OLD_STATS}...")
        env = VecNormalize.load(OLD_STATS, env)
        env.training = True
        env.norm_reward = True
    else:
        print("Warning: No normalization stats found. Starting fresh (might take longer).")
        env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.)

    # 3. Load policy.
    if os.path.exists(OLD_POLICY):
        print(f"Loading existing policy {OLD_POLICY} for fine-tuning...")
        model = PPO.load(OLD_POLICY, env=env, device="auto")
        
        # 4. Train.
        print(f"Starting Fine-Tuning for {TIMESTEPS} steps...")
        model.learn(total_timesteps=TIMESTEPS, reset_num_timesteps=False)
    else:
        print("No policy found! Training from scratch (Set TIMESTEPS higher if needed).")
        model = PPO("MlpPolicy", env, verbose=1)
        model.learn(total_timesteps=TIMESTEPS)

    # 5. Save policy.
    model.save(NEW_POLICY)
    env.save("vec_normalize_refined.pkl")
    
    print(f"✓ Success! Saved '{NEW_POLICY}.zip' and 'vec_normalize_refined.pkl'")