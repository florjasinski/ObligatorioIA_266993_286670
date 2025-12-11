import gymnasium as gym
import numpy as np
import time
import pickle
import os
from datetime import datetime
import matplotlib.pyplot as plt

def coarse_bins():
    return {
        "cart_position": np.linspace(-2.4, 2.4, 10),
        "cart_velocity": np.linspace(-3.0, 3.0, 10),
        "pole_angle": np.linspace(-0.2095, 0.2095, 10),
        "pole_angular_velocity": np.linspace(-4.0, 4.0, 10),
    }


def medium_bins():
    return {
        "cart_position": np.linspace(-2.4, 2.4, 20),
        "cart_velocity": np.linspace(-3.0, 3.0, 20),
        "pole_angle": np.linspace(-0.2095, 0.2095, 20),
        "pole_angular_velocity": np.linspace(-4.0, 4.0, 20),
    }


def fine_bins():
    return {
        "cart_position": np.linspace(-2.4, 2.4, 30),
        "cart_velocity": np.linspace(-3.0, 3.0, 30),
        "pole_angle": np.linspace(-0.2095, 0.2095, 30),
        "pole_angular_velocity": np.linspace(-4.0, 4.0, 30),
    }


def init_env(render=False):
    return gym.make('CartPole-v1', render_mode="human" if render else "rgb_array")


def get_state(obs, bins):

    cart_pos = obs[0]
    cart_vel = obs[1]
    pole_ang = obs[2]
    pole_ang_vel = obs[3]

    cart_pos_idx = np.clip(np.digitize(cart_pos, bins['cart_position']), 0, len(bins['cart_position']) - 1)
    cart_vel_idx = np.clip(np.digitize(cart_vel, bins['cart_velocity']), 0, len(bins['cart_velocity']) - 1)
    pole_angle_idx = np.clip(np.digitize(pole_ang, bins['pole_angle']), 0, len(bins['pole_angle']) - 1)
    pole_ang_vel_idx = np.clip(np.digitize(pole_ang_vel, bins['pole_angular_velocity']), 0, len(bins['pole_angular_velocity']) - 1)

    return cart_pos_idx, cart_vel_idx, pole_angle_idx, pole_ang_vel_idx


def optimal_policy(state, Q):
    return np.argmax(Q[state])


def epsilon_greedy_policy(state, Q, epsilon, env):

    if np.random.random() < epsilon:
        return env.action_space.sample()
    return optimal_policy(state, Q)


def q_learning(env, bins, num_episodes=1000,
               alpha=0.1, gamma=0.99,
               epsilon_start=1.0, epsilon_end=0.01,
               epsilon_decay=0.995):

    dims = (
        len(bins['cart_position']),
        len(bins['cart_velocity']),
        len(bins['pole_angle']),
        len(bins['pole_angular_velocity']),
        env.action_space.n
    )

    Q = np.zeros(dims)
    rewards_history = []

    print(f"Starting Q-Learning...")
    print(f"Episodes: {num_episodes}, Alpha: {alpha}, Gamma: {gamma}")
    print(f"Total states: {np.prod(dims):,}")

    start_time = time.time()

    for episode in range(num_episodes):
        obs, _ = env.reset()
        state = get_state(obs, bins)
        total_reward = 0
        done = False

        epsilon = max(epsilon_end, epsilon_start * (epsilon_decay ** episode))

        while not done:
            action = epsilon_greedy_policy(state, Q, epsilon, env)
            next_obs, reward, done, truncated, _ = env.step(action)
            next_state = get_state(next_obs, bins)

            episode_ended = done or truncated
            
            if not episode_ended:
                Q[state][action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state][action])
            else:
                Q[state][action] += alpha * (reward - Q[state][action])

            state = next_state
            total_reward += reward

            if episode_ended:
                break

        rewards_history.append(total_reward)

        if episode % 100 == 0:
            avg_recent = np.mean(rewards_history[-100:]) if rewards_history else 0
            print(f"Episode {episode:4d} | Reward: {total_reward:3.0f} | "
                  f"Recent avg: {avg_recent:5.1f} | Epsilon: {epsilon:.3f}")

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.1f} seconds")

    return Q, rewards_history



def stochastic_q_learning(env, bins, num_episodes=1000,
                          alpha=0.1, gamma=0.99,
                          epsilon_start=1.0, epsilon_end=0.01,
                          epsilon_decay=0.995, k=3):
    dims = (
        len(bins['cart_position']),
        len(bins['cart_velocity']),
        len(bins['pole_angle']),
        len(bins['pole_angular_velocity']),
        env.action_space.n
    )

    Q = np.zeros(dims)
    rewards_history = []

    print("Starting Stochastic Q-Learning...")
    print(f"Episodes: {num_episodes}, Alpha: {alpha}, Gamma: {gamma}")
    print(f"Total states: {np.prod(dims):,}, k: {k}")

    start_time = time.time()

    for episode in range(num_episodes):
        obs, _ = env.reset()
        state = get_state(obs, bins)
        total_reward = 0
        done = False

        epsilon = max(epsilon_end, epsilon_start * (epsilon_decay ** episode))

        while not done:
            action = epsilon_greedy_policy(state, Q, epsilon, env)
            next_obs, reward, done, truncated, _ = env.step(action)
            next_state = get_state(next_obs, bins)

            episode_ended = done or truncated
            
            if not episode_ended:
                sampled = np.random.choice(env.action_space.n, size=min(k, env.action_space.n), replace=False)
                expected_q = np.mean([Q[next_state][a] for a in sampled])
                Q[state][action] += alpha * (reward + gamma * expected_q - Q[state][action])
            else:
                Q[state][action] += alpha * (reward - Q[state][action])

            state = next_state
            total_reward += reward

            if episode_ended:
                break

        rewards_history.append(total_reward)

        if episode % 100 == 0:
            avg_recent = np.mean(rewards_history[-100:]) if rewards_history else 0
            print(f"Episode {episode:4d} | Reward: {total_reward:3.0f} | "
                  f"Recent avg: {avg_recent:5.1f} | Epsilon: {epsilon:.3f}")

    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.1f} seconds")

    return Q, rewards_history


def save_experiment(Q, rewards, bins, params, algorithm="q_learning", experiment_name=None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = experiment_name or f"{algorithm}_{timestamp}"
    folder = f"experiments/{name}"
    os.makedirs(folder, exist_ok=True)

    model = {
        "Q": Q,
        "rewards": rewards,
        "bins": bins,
        "params": params,
        "stats": {
            "reward_max": float(np.max(rewards)),
            "reward_mean": float(np.mean(rewards)),
            "reward_std": float(np.std(rewards)),
            "reward_final_100": float(np.mean(rewards[-100:])) if len(rewards) >= 100 else float(np.mean(rewards))
        }
    }

    with open(f"{folder}/model.pkl", "wb") as f:
        pickle.dump(model, f)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(rewards, alpha=0.6, linewidth=0.8)
    plt.title("Rewards per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    window_size = min(100, max(1, len(rewards) // 10))
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size) / window_size, mode='valid')
        plt.plot(range(window_size - 1, len(rewards)), moving_avg, 'r-', linewidth=2)
    plt.title(f"Moving Average ({window_size} episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Average Reward")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{folder}/plot.png", dpi=150, bbox_inches="tight")
    plt.close()

    with open(f"{folder}/summary.txt", "w") as f:
        f.write(f"Algorithm: {algorithm}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Discretization: {len(bins['cart_position'])} bins per dimension\n")
        f.write(f"Total states: {len(bins['cart_position']) ** 4:,}\n\n")

        f.write("--- Parameters ---\n")
        for k, v in params.items():
            f.write(f"{k}: {v}\n")

        f.write("\n--- Statistics ---\n")
        f.write(f"Average reward: {model['stats']['reward_mean']:.2f}\n")
        f.write(f"Max reward: {model['stats']['reward_max']:.2f}\n")
        f.write(f"Standard deviation: {model['stats']['reward_std']:.2f}\n")
        f.write(f"Average last 100: {model['stats']['reward_final_100']:.2f}\n")

    print(f"Experiment saved in: {folder}")

    return folder


def run_experiment(experiment_name, bins, alpha, gamma, epsilon_start, epsilon_end,
                   epsilon_decay, num_episodes=2000, algorithm="q_learning", k=3):
    env = init_env(render=False)

    print("\n" + "=" * 60)
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Algorithm: {algorithm}")
    print(f"Discretization: {len(bins['cart_position'])} bins per dimension")
    print(f"Total states: {len(bins['cart_position']) ** 4:,}")
    print("=" * 60)

    if algorithm == "q_learning":
        Q, rewards = q_learning(
            env, bins, num_episodes=num_episodes,
            alpha=alpha, gamma=gamma,
            epsilon_start=epsilon_start, epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay
        )
    elif algorithm == "stochastic_q_learning":
        Q, rewards = stochastic_q_learning(
            env, bins, num_episodes=num_episodes,
            alpha=alpha, gamma=gamma,
            epsilon_start=epsilon_start, epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay, k=k
        )
    else:
        raise ValueError(f"Unrecognized algorithm: {algorithm}")

    params = {
        "alpha": alpha,
        "gamma": gamma,
        "epsilon_start": epsilon_start,
        "epsilon_end": epsilon_end,
        "epsilon_decay": epsilon_decay,
        "episodes": num_episodes,
        "discretization": f"{len(bins['cart_position'])} bins"
    }

    if algorithm == "stochastic_q_learning":
        params["k"] = k

    folder = save_experiment(Q, rewards, bins, params, algorithm, experiment_name)

    env.close()

    print(f"Training completed. Results saved in: {folder}")
    return Q, rewards, folder

def test_model(Q, bins, test_episodes=50, render=False):

    env = init_env(render=render)
    rewards = []
    
    for episode in range(test_episodes):
        obs, _ = env.reset()
        state = get_state(obs, bins)
        total_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 500:
            action = optimal_policy(state, Q)
            obs, reward, done, truncated, _ = env.step(action)
            state = get_state(obs, bins)
            total_reward += reward
            steps += 1
            
            if done or truncated:
                break
        
        rewards.append(total_reward)
    
    env.close()
    
    solved = sum(1 for r in rewards if r >= 195)
    
    results = {
        "test_avg": np.mean(rewards),
        "test_std": np.std(rewards),
        "test_min": np.min(rewards),
        "test_max": np.max(rewards),
        "solved": solved,
        "solved_pct": (solved / test_episodes) * 100
    }
    
    return results

if __name__ == "__main__":
    print("CartPole Q-Learning - Módulo de Balance Dinámico")
    print("=" * 60)
    
    print("\nEntrenando modelo de ejemplo...")
    
    Q, rewards, folder = run_experiment(
        experiment_name="ejemplo_test",
        bins=coarse_bins(),
        alpha=0.1,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        num_episodes=1000,
        algorithm="q_learning"
    )
    
    print("\nTesteando modelo...")
    test_results = test_model(Q, coarse_bins(), test_episodes=10)
    
    print("\n=== RESULTADOS DE TEST ===")
    print(f"Promedio: {test_results['test_avg']:.2f}")
    print(f"Desviación: {test_results['test_std']:.2f}")
    print(f"Rango: [{test_results['test_min']:.0f}, {test_results['test_max']:.0f}]")
    print(f"Episodios resueltos: {test_results['solved']}/10 ({test_results['solved_pct']:.1f}%)")
    
    print("\nExample completed!")
    print(f"Resultados guardados en: {folder}")

