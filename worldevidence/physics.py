"""FetchPush dynamics in Gymnasium Robotics and MuJoCo."""
import numpy as np
import gymnasium as gym
import gymnasium_robotics
import mujoco
from .protocol import ENV_ID, HORIZON, quantize, control

gym.register_envs(gymnasium_robotics)

class FetchWorld:
    def __init__(self, mass, friction):
        self.env = gym.make(ENV_ID, max_episode_steps=128)
        self.base = self.env.unwrapped
        self.model, self.data = self.base.model, self.base.data
        m = self.model
        body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object0")
        geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object0")
        table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table0")
        if min(body, geom, table) < 0:
            raise RuntimeError("Unexpected Fetch asset names")
        table_geoms = np.flatnonzero(m.geom_bodyid == table)
        if len(table_geoms) != 1:
            raise RuntimeError("Unexpected Fetch table geometry")
        self.object_geom, self.table_geom = geom, int(table_geoms[0])
        self.robot_geoms = {i for i in range(m.ngeom)
                            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                                                  int(m.geom_bodyid[i])) or '').startswith('robot0:')}
        if not self.robot_geoms:
            raise RuntimeError('No robot geometries identified in Fetch asset')
        old_mass = float(m.body_mass[body])
        m.body_mass[body] = mass
        m.body_inertia[body] *= mass/old_mass
        # Equal sliding friction on both contact surfaces; avoids max-mixing
        # masking low-friction interventions. This changes object/table friction,
        # not an isolated universal material coefficient.
        m.geom_friction[[geom, self.table_geom],0] = friction
        mujoco.mj_setConst(m, self.data)
        if not np.isclose(m.body_mass[body], mass):
            raise RuntimeError("Mass intervention failed")
        if not np.allclose(m.geom_friction[[geom,self.table_geom],0], friction):
            raise RuntimeError("Friction intervention failed")
        self.parameters = np.array([m.body_mass[body],
                                    m.geom_friction[geom,0]], dtype=np.float64)

    def close(self):
        self.env.close()

    def rollout(self, seed, plan):
        # Reset the environment and replay the full action sequence.
        obs, _ = self.env.reset(seed=int(seed))
        q0 = quantize(obs)
        qs, acts = [q0], []
        raw = [np.asarray(obs["observation"][:6], dtype=np.float64).copy()]
        contacts, friction = [], []
        for t in range(HORIZON):
            a = control(plan, t, q0, qs[-1])
            obs, _, terminated, truncated, _ = self.env.step(a)
            if terminated or truncated:
                raise RuntimeError("Unexpected early episode end")
            qs.append(quantize(obs))
            acts.append(a.copy())
            raw.append(np.asarray(obs["observation"][:6], dtype=np.float64).copy())
            count = 0
            coeff = []
            for j in range(self.data.ncon):
                c = self.data.contact[j]
                pair = {int(c.geom1), int(c.geom2)}
                if self.object_geom in pair and bool(pair & self.robot_geoms):
                    count += 1
                if pair == {self.object_geom, self.table_geom}:
                    coeff.append(float(c.friction[0]))
            contacts.append(count)
            friction.append(np.mean(coeff) if coeff else np.nan)
        return {"q":np.stack(qs), "a":np.stack(acts), "raw":np.stack(raw),
                "contact":np.array(contacts), "contact_friction":np.array(friction)}
