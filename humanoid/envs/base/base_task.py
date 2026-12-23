"""Isaac Lab PhysX state and control for the Pi task."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.utils.terrain import build_scene
from humanoid.utils.math import torch_rand_float


class BaseTask:
    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        self.device = self.sim_device = sim_device
        self.headless = headless
        self.num_envs=cfg.env.num_envs  # 环境数量
        self.num_obs=cfg.env.num_observations
        self.num_privileged_obs=cfg.env.num_privileged_obs
        self.num_actions=cfg.env.num_actions

        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)

        # 分配缓冲区
        self.obs_buf=torch.zeros(
            self.num_envs,self.num_obs,device=self.device,dtype=torch.float
        )
        self.rew_buf=torch.zeros(
            self.num_envs,device=self.device,dtype=torch.float
        )
        self.neg_reward_buf=torch.zeros(
            self.num_envs,device=self.device,dtype=torch.float
        )
        self.pos_reward_buf=torch.zeros(
            self.num_envs,device=self.device,dtype=torch.float
        )
        self.reset_buf=torch.ones(
            self.num_envs,device=self.device,dtype=torch.long
        )
        self.episode_length_buf=torch.zeros(
            self.num_envs,device=self.device,dtype=torch.long
        )
        self.time_out_buf=torch.zeros(
            self.num_envs,device=self.device,dtype=torch.bool
        )
        # 起始随机步态
        self.random_half_phase=torch.pi*torch.randint(
            0,2,(1,self.num_envs),device=self.device,dtype=torch.long
        )

        if self.num_privileged_obs is not None:
            self.privileged_obs_buf=torch.zeros(
                self.num_envs,self.num_privileged_obs,device=self.device,dtype=torch.float
            )
        else:
            self.privileged_obs_buf=None

        self.extras={}

        self.create_sim()

    def get_observations(self):
        return self.obs_buf
    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def create_sim(self):
        cfg = self.cfg
        source = Path(cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR))
        from isaaclab.sim.utils.stage import get_current_stage_id
        import omni.physics.tensors as tensors

        self.world, self.scene = build_scene(source, cfg, self.device)
        self.custom_origins = False
        # Lab 3 uses Warp internally. Share the same PhysX stage with the Torch PPO loop.
        self.sim_view = tensors.create_simulation_view("torch", stage_id=get_current_stage_id())
        self.robots = self.sim_view.create_articulation_view("/World/envs/env_*/Pi/Geometry/base_link")
        n = self.num_envs
        if self.robots.count != n:
            raise RuntimeError(f"Expected {n} articulations, found {self.robots.count}")
        meta = self.robots.shared_metatype
        parts = ("hip_pitch", "hip_roll", "thigh", "calf", "ankle_pitch", "ankle_roll")
        names = [f"{side}_{part}" for side in ("l", "r") for part in parts]
        self.dof_names = [name + "_joint" for name in names]
        bodies = ["base_link"] + [name + "_link" for name in names]
        self.num_dof = self.num_dofs = len(self.dof_names)
        self.num_bodies = len(bodies)
        if set(meta.dof_names) != set(self.dof_names) or set(meta.link_names) != set(bodies):
            raise ValueError(f"Unexpected Pi articulation: {meta.dof_names}, {meta.link_names}")

        def indices(values):
            return torch.tensor(values, dtype=torch.long, device=self.device)
        self.from_sim = indices([meta.dof_names.index(name) for name in self.dof_names])
        self.to_sim = self.from_sim.argsort()
        self.link_order = indices([meta.link_names.index(name) for name in bodies])
        self.all_ids = torch.arange(n, dtype=torch.int32, device=self.device)
        self.feet_indices = indices([i for i,b in enumerate(bodies) if cfg.asset.foot_name in b])
        self.knee_indices = indices([i for i,b in enumerate(bodies) if cfg.asset.knee_name in b])
        self.penalised_contact_indices = indices([bodies.index(b) for b in cfg.asset.penalize_contacts_on])
        self.termination_contact_indices = indices([bodies.index(b) for b in cfg.asset.terminate_after_contacts_on])
        # USD nests each leg under its parent joints. Build expressions from
        # the first robot, then map PhysX sensor order to the policy body order.
        from pxr import Usd, UsdPhysics
        first = self.robots.prim_paths[0]
        paths = {prim.GetName(): str(prim.GetPath())[len(first):]
                 for prim in Usd.PrimRange(self.scene.stage.GetPrimAtPath(first))
                 if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
        sensors = [path + paths[b] for path in self.robots.prim_paths for b in bodies]
        self.contacts = self.sim_view.create_rigid_contact_view(sensors)
        sensor = {path: i for i, path in enumerate(self.contacts.sensor_paths)}
        self.contact_order = indices([sensor[path] for path in sensors])
        # PhysX does not guarantee lexicographic view ordering.
        by_path = {path: i for i, path in enumerate(self.scene.env_prim_paths)}
        order = indices([by_path[path.split("/Pi/")[0]] for path in self.robots.prim_paths])
        self.env_origins = self.scene.env_origins[order]
        init = cfg.init_state
        self.base_init_state = torch.tensor(init.pos+init.rot+init.lin_vel+init.ang_vel, device=self.device)
        limits = {j.get("name"):j.find("limit") for j in ET.parse(source).findall("joint")}
        def limit(key):
            return torch.tensor([float(limits[j].get(key)) for j in self.dof_names], device=self.device)
        self.torque_limits = limit("effort") * cfg.safety.torque_limit
        self.dof_vel_limits = limit("velocity") * cfg.safety.vel_limit
        self.dof_pos_limits = torch.stack((limit("lower"),limit("upper")),1) * cfg.safety.pos_limit
        ids = self.all_ids.cpu()
        # PD is evaluated explicitly by LeggedRobot at every physics step.
        zeros = torch.zeros((n,self.num_dof))
        self.robots.set_dof_stiffnesses(zeros, ids)
        self.robots.set_dof_dampings(zeros, ids)
        self._randomize_properties(ids, meta.link_names.index("base_link"))
        print("PhysX ready:", n, "robots,", len(sensor), "contact sensors,", self.device, flush=True)

    def _randomize_properties(self, ids, base):
        dr = self.cfg.domain_rand
        n = self.num_envs
        materials = self.robots.get_material_properties().clone()
        if dr.randomize_friction:
            buckets = torch.randint(0, 256, (n, 1))
            self.friction_coeffs = torch_rand_float(*dr.friction_range, (256, 1), device="cpu")[buckets]
            materials[:, :, :2] = self.friction_coeffs
            self.robots.set_material_properties(materials, ids)
        else:
            self.friction_coeffs = materials[:, :1, :1]
        masses = self.robots.get_masses().clone()
        if dr.randomize_base_mass:
            inertia = self.robots.get_inertias().clone()
            original = masses[:, base].clone()
            masses[:, base] += torch.tensor(np.random.uniform(*dr.added_mass_range, size=n), dtype=masses.dtype)
            inertia[:, base] *= (masses[:, base]/original).unsqueeze(1)
            self.robots.set_masses(masses, ids)
            self.robots.set_inertias(inertia, ids)
        self.actual_base_mass = masses[:,base]
        # Original trainer leaves both privileged observation slots at zero.
        self.env_frictions = torch.zeros(n, 1, device=self.device)
        self.body_mass = torch.zeros_like(self.env_frictions)

    def _read_joints(self):
        self.dof_pos.copy_(self.robots.get_dof_positions()[:, self.from_sim])
        self.dof_vel.copy_(self.robots.get_dof_velocities()[:, self.from_sim])

    def _read_bodies(self):
        self.root_states[:, :7] = self.robots.get_root_transforms()
        self.root_states[:, 7:] = self.robots.get_root_velocities()
        self.rigid_state[:, :, :7] = self.robots.get_link_transforms()[:, self.link_order]
        self.rigid_state[:, :, 7:] = self.robots.get_link_velocities()[:, self.link_order]
        forces = self.contacts.get_net_contact_forces(self.cfg.sim.dt)
        self.contact_forces.copy_(forces[self.contact_order].view_as(self.contact_forces))

    def set_camera(self, position, target):
        # Lab centers the entire grid, so aim at the first environment.
        origin = self.env_origins[0].cpu().numpy()
        self.world.set_camera_view(tuple(origin + position), tuple(origin + target))

    def render(self):
        if not self.headless:
            self.world.render()
