"""Step a batch of OvercookedV2 kitchens from JaxMARL."""

import jax
import jax.numpy as jnp
import jaxmarl


def main() -> None:
    env = jaxmarl.make(
        "overcooked_v2",
        layout="cramped_room_v2",
        agent_view_size=1,
    )
    num_envs = 32
    key = jax.random.PRNGKey(0)
    reset_keys = jax.random.split(key, num_envs)
    obs, state = jax.jit(jax.vmap(env.reset))(reset_keys)

    def one_step(carry, _):
        rng, env_state = carry
        rng, action_key = jax.random.split(rng)
        action_keys = jax.random.split(action_key, num_envs)
        actions = jax.vmap(
            lambda k: {
                agent: jax.random.randint(k, (), 0, env.num_actions)
                for agent in env.agents
            }
        )(action_keys)
        step_keys = jax.random.split(rng, num_envs)
        next_obs, next_state, rewards, dones, infos = jax.vmap(env.step)(
            step_keys, env_state, actions
        )
        delivery = rewards["agent_0"]
        return (rng, next_state), (delivery, dones["__all__"], next_obs["agent_0"])

    (_, final_state), (deliveries, dones, last_obs) = jax.lax.scan(
        one_step, (key, state), None, length=20
    )
    deliveries, dones, last_obs = jax.block_until_ready((deliveries, dones, last_obs))

    print(f"jax {jax.__version__}")
    print(f"backend {jax.default_backend()} devices {jax.devices()}")
    print(f"layout cramped_room_v2  view 1  envs {num_envs}")
    print(f"agents {env.agents}  actions {env.num_actions}")
    print(f"obs {tuple(obs['agent_0'].shape)}  step {int(final_state.step[0])}")
    print(f"delivery sum {float(jnp.sum(deliveries)):.0f}  dones {int(jnp.sum(dones))}")
    print(f"last obs {tuple(last_obs.shape)}")


if __name__ == "__main__":
    main()
