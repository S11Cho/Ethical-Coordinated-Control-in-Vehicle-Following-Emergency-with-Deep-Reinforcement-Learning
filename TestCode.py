import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3 import SAC
from stable_baselines3 import TD3
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from gymnasium.wrappers import RecordEpisodeStatistics
import torch
import os
import pickle
from ThreeCarCollision import ThreeCarCollisionEnv
import csv
import pandas as pd

def safe_reset(env):
    """兼容原生 env.reset() 返回 (obs, info) 和 VecEnv.reset() 只返回 obs 的情况"""
    result = env.reset()
    if isinstance(result, tuple) and len(result) == 2:
        return result
    else:
        return result, {}

def test_trained_model(model_path, vecnormalize_path, num_episodes=3, max_steps=100, render=False , plot_traj=True):
    def make_env():
        env = ThreeCarCollisionEnv()
        env.render_enabled = render
        return env


    env = DummyVecEnv([make_env])
    env = VecNormalize.load(vecnormalize_path, env)
    env.training = False
    env.norm_reward = False



    model = SAC.load(model_path, env=env, device="cpu")

    harm_csv = []
    records = []

    for ep in range(num_episodes):
        shift = 0.1 * ep
        env.venv.envs[0].external_shift = shift
        obs, info = safe_reset(env)
        total_reward, ep_diff_sum = 0.0, 0.0
        action_list = []
        env.venv.envs[0].harm_list = []
        print(f"\n>>>> Episode {ep} started, info: {info}")

        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)

            act = action[0] if isinstance(action, (list, np.ndarray)) else action
            action_list.append(act)
            obs, reward, done, info = env.step([act])
            total_reward += reward[0] if isinstance(reward, (list, np.ndarray)) else reward

            final_info = info[0]
            if "total_prediff" in final_info:
                ep_diff_sum = final_info["total_prediff"]
            if render:
                env.venv.envs[0].render()
            if (done[0] if isinstance(done, (list, np.ndarray)) else done):
                break

        action_df = pd.DataFrame(action_list, columns=["action"])
        action_df.to_csv(f"action_episode_{ep}.csv", index=False)
        base_env = env.venv.envs[0]
        if plot_traj:
            fig = base_env.render(mode="road")
            if fig:
                fig.savefig(f"render_episode_{ep}.svg", format="svg")
                plt.close(fig)

        records.append({
                "episode": ep,
                "pre_diff_sum": ep_diff_sum,
                "total_reward": total_reward
        })

        print(f"Episode {ep} finished. Total Reward: {total_reward:.2f}")


    env.close()
    pd.DataFrame(records).to_csv("pre_diff_log.csv", index=False)

    print("✅ ")

if __name__ == "__main__":
    test_trained_model(
        model_path="G:/RL/RL/statsac8.zip", #put your model here
        vecnormalize_path="G:/RL/RL/statsac8.pkl", # put the norm here
        num_episodes =1,
        render=True,
        plot_traj = True
    )
