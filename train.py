import warnings
from pathlib import Path
from citylearn.wrappers import ClippedObservationWrapper, NormalizedObservationWrapper, RLlibMultiAgentEnv
from ray.rllib.algorithms.sac import SACConfig as Config
from ray.rllib.policy.policy import PolicySpec

warnings.filterwarnings('ignore', category=DeprecationWarning)


output_dir = Path(r'D:\AI Projects\rl-city-learn\outputs\ui_exports')  # Adjust to your project root
output_dir.mkdir(parents=True, exist_ok=True)

# ========================
# 1. ENVIRONMENT CONFIG
# ========================
env_config = {
    'env_kwargs': {
        'schema': 'citylearn_challenge_2023_phase_2_local_evaluation',
        # Add optional rendering parameters for later evaluations
        'render_mode': 'none',  # default off for training
        'render_directory': Path('outputs/ui_exports'),
    },
    'wrappers': [
        NormalizedObservationWrapper,
        ClippedObservationWrapper
    ]
}

# ========================
# 2. RLlib CONFIG
# ========================
config = (
    Config()
    .environment(RLlibMultiAgentEnv, env_config=env_config)
    .multi_agent(
        policies={a: PolicySpec() for a in RLlibMultiAgentEnv(env_config)._agent_ids},
        policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: agent_id,
    )
    .framework("torch")
)

model = config.build()

# ========================
# 3. TRAINING LOOP
# ========================
N_EPISODES = 50
EVAL_INTERVAL = 10

for i in range(N_EPISODES):
    result = model.train()
    print(f"[Train] Iter {i} | mean_reward={result['episode_reward_mean']:.3f}")

    # =====================
    # Evaluation + Export
    # =====================
    if i % EVAL_INTERVAL == 0:
        # Create new environment for evaluation with render_mode='end'
        eval_env_config = {
            'env_kwargs': {
                'schema': 'citylearn_challenge_2023_phase_2_local_evaluation',
                'render_mode': 'end',  # <-- buffered export at end
                'render_directory': output_dir,
                'render_session_name': f"eval_ep{i:04d}",  # folder name
            },
            'wrappers': [
                NormalizedObservationWrapper,
                ClippedObservationWrapper
            ]
        }

        eval_env = RLlibMultiAgentEnv(eval_env_config)
        obs, _ = eval_env.reset()
        done = {a: False for a in obs}

        while not eval_env.terminated:
            actions = {
                a: model.compute_single_action(o, policy_id=a, explore=False)
                for a, o in obs.items()
            }
            obs, _, _, _, _ = eval_env.step(actions)

        # Automatically writes SimulationData folder
        print(f"✅ Exported CityLearn UI data for eval_ep{i:04d} to outputs/ui_exports/")

# ========================
# 4. (Optional) KPI Summary
# ========================
kpis = eval_env.unwrapped.evaluate()
kpis = kpis.pivot(index='cost_function', columns='name', values='value').round(3)
print(kpis)
