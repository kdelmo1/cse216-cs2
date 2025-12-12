import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from scenic.simulators.mujoco.simulator import MujocoSimulator
from scenic.gym.envs.scenic_gym import ScenicGymEnv
import scenic
from gymnasium import spaces

def run_evaluation(num_episodes=50):
    # 1. Load Scenario (uses amiga_terrain.scenic)
    scenario = scenic.scenarioFromFile("amiga_terrain.scenic")
    
    # 2. Define Spaces
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32)
    act_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
    
    # 3. Setup Simulator
    simulator = MujocoSimulator(use_viewer=False)
    
    def make_env():
        return ScenicGymEnv(
            scenario=scenario,
            simulator=simulator,
            observation_space=obs_space,
            action_space=act_space,
            max_steps=1500
        )
    
    env = DummyVecEnv([make_env])

    print("Loading normalization stats...")
    env = VecNormalize.load("vec_normalize_refined.pkl", env)
    env.training = False 
    env.norm_reward = False

    print("Loading refined policy...")
    model = PPO.load("amiga_policy_refined", device="cpu")
    
    results = []
    print(f"Starting evaluation over {num_episodes} episodes...")

    for i in range(num_episodes):
        obs = env.reset()
        
        # Extract hill height from scenario
        current_hill_height = 0.0
        internal_env = env.envs[0]
        
        if hasattr(internal_env, 'scene') and internal_env.scene:
            for obj in internal_env.scene.objects:
                if type(obj).__name__ == 'Hill':
                    current_hill_height = getattr(obj, 'height', 0.0)
                    break
        
        min_dist = 100.0
        max_x = 0.0
        flipped = False
        
        for step in range(1500):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = env.step(action)
            
            info = infos[0]
            dist = info.get('distance_to_goal', 30.0)
            current_x = 30.0 - dist
            
            # Check if flipped (from info)
            pitch = info.get('pitch', 0)
            roll = info.get('roll', 0)
            if abs(pitch) > 1.3 or abs(roll) > 1.3:
                flipped = True
            
            if dist < min_dist: 
                min_dist = dist
            if current_x > max_x:
                max_x = current_x
            
            if dones[0]:
                break
        
        # Success if reached 20m
        is_success = 1 if min_dist < 10.0 else 0
        
        status = "FLIP" if flipped else ("SUCCESS" if is_success else "FAIL")
        print(f"Run {i+1:2d}/{num_episodes}: Hill={current_hill_height:.2f}m | MaxX={max_x:.1f}m | Dist={min_dist:.1f}m | {status}")
        
        results.append({
            "Hill_Height": current_hill_height,
            "Success": is_success,
            "Min_Distance": min_dist,
            "Max_X_Reached": max_x,
            "Flipped": 1 if flipped else 0
        })

    env.close()
    return pd.DataFrame(results)

if __name__ == "__main__":
    df = run_evaluation(num_episodes=50)
    
    # Print summary statistics
    print("\n=== EVALUATION SUMMARY ===")
    print(f"Total Success Rate: {df['Success'].mean()*100:.1f}%")
    print(f"Flip Rate: {df['Flipped'].mean()*100:.1f}%")
    print(f"Average Distance to Goal: {df['Min_Distance'].mean():.2f}m")
    print(f"Average Max X Reached: {df['Max_X_Reached'].mean():.2f}m")
    print(f"Best Run: {df['Max_X_Reached'].max():.2f}m")
    
    # Create visualization
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
    
    # Plot 1: Success vs Hill Height
    colors = ['green' if s else 'red' for s in df['Success']]
    markers = ['X' if f else 'o' for f in df['Flipped']]  # X for flipped
    
    for i, (h, s, c, m) in enumerate(zip(df['Hill_Height'], df['Success'], colors, markers)):
        ax1.scatter(h, s, c=c, marker=m, s=100, alpha=0.6, edgecolors='black')
    
    # Add dummy points for legend
    ax1.scatter([], [], c='red', marker='o', s=100, label='Failed', edgecolors='black')
    ax1.scatter([], [], c='green', marker='o', s=100, label='Success', edgecolors='black')
    ax1.scatter([], [], c='gray', marker='X', s=100, label='Flipped', edgecolors='black')
    
    ax1.set_title("Terrain Traversability Analysis", fontsize=14, fontweight='bold')
    ax1.set_xlabel("Hill Height (meters)", fontsize=12)
    ax1.set_ylabel("Success (1=Yes, 0=No)", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Distance Reached vs Hill Height
    colors2 = ['red' if f else ('green' if s else 'orange') 
               for f, s in zip(df['Flipped'], df['Success'])]
    ax2.scatter(df['Hill_Height'], df['Max_X_Reached'], 
                c=colors2, s=100, alpha=0.6, edgecolors='black')
    ax2.axhline(y=20.0, color='blue', linestyle='--', 
                label='Success Threshold', alpha=0.5)
    ax2.set_title("Distance Achieved vs Terrain", fontsize=14, fontweight='bold')
    ax2.set_xlabel("Hill Height (meters)", fontsize=12)
    ax2.set_ylabel("Max Distance Reached (m)", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: Failure Mode Analysis
    failure_modes = df.groupby('Hill_Height').agg({
        'Success': 'mean',
        'Flipped': 'mean'
    }).reset_index()
    
    ax3.plot(failure_modes['Hill_Height'], 
             failure_modes['Success'], 
             'o-', label='Success Rate', linewidth=2, markersize=8)
    ax3.plot(failure_modes['Hill_Height'], 
             1 - failure_modes['Flipped'], 
             's-', label='Stability (1-Flip Rate)', linewidth=2, markersize=8)
    ax3.set_title("Performance & Stability", fontsize=14, fontweight='bold')
    ax3.set_xlabel("Hill Height (meters)", fontsize=12)
    ax3.set_ylabel("Rate", fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_ylim([0, 1.1])
    
    plt.tight_layout()
    plt.savefig("terrain_analysis_results.png", dpi=300)
    print("\n✓ Graph saved to terrain_analysis_results.png")
    
    # Save data for reference
    df.to_csv("evaluation_results.csv", index=False)
    print("✓ Data saved to evaluation_results.csv")