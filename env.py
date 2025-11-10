from citylearn.agents.base import BaselineAgent as Agent
from citylearn.citylearn import CityLearnEnv
import pandas as pd  # For displaying KPIs nicely

env = CityLearnEnv(
    schema='citylearn_challenge_2023_phase_2_local_evaluation',
    central_agent=True  # Use centralized control for simplicity
)

# Initialize the baseline agent (applies no control actions)
agent = Agent(env)

# Reset the environment to start a new episode
observations, _ = env.reset()

# Run the simulation step-by-step until the episode ends
terminated = False
while not terminated:
    # Get actions from the agent (zeros for baseline)
    actions = agent.predict(observations)
    # Step the environment
    observations, reward, terminated, truncated, info = env.step(actions)
    terminated = terminated or truncated  # End if either flag is set

# Evaluate and print key performance indicators (KPIs)
kpis = env.evaluate()
kpis = kpis.pivot(index='cost_function', columns='name', values='value').round(3)
kpis = kpis.dropna(how='all')
print(kpis)