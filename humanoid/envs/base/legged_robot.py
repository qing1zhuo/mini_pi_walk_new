# self.root_states：机器人根刚体（base_link）的状态，本项目形状为 [num_envs, 13]。
# 第 0 维为环境索引；第 1 维为以下 13 个状态分量（索引从 0 开始）：
# 索引  分量  含义                                      单位
#   0   x     世界坐标系中的 x 位置                     m
#   1   y     世界坐标系中的 y 位置                     m
#   2   z     世界坐标系中的 z 位置（竖直向上）         m
#   3   qx    姿态四元数的 x 分量                      无量纲
#   4   qy    姿态四元数的 y 分量                      无量纲
#   5   qz    姿态四元数的 z 分量                      无量纲
#   6   qw    姿态四元数的 w 分量                      无量纲
#   7   vx    世界坐标系中的 x 方向线速度              m/s
#   8   vy    世界坐标系中的 y 方向线速度              m/s
#   9   vz    世界坐标系中的 z 方向线速度              m/s
#  10   wx    世界坐标系中的角速度 x 分量              rad/s
#  11   wy    世界坐标系中的角速度 y 分量              rad/s
#  12   wz    世界坐标系中的角速度 z 分量              rad/s
# 分组切片：位置 [:, 0:3]，姿态 [:, 3:7]，线速度 [:, 7:10]，角速度 [:, 10:13]。
# 四元数顺序为 [x, y, z, w]，表示机身相对于世界坐标系的姿态，不是欧拉角。
# base_lin_vel / base_ang_vel 通过 quat_rotate_inverse 转为机身坐标系中的速度。
# z 是世界坐标系高度，不一定等于离地高度；角速度分量一般不等于欧拉角变化率。
# 关节角度和关节速度另存于 dof_pos / dof_vel，不包含在这 13 维中。


import os 
import numpy as np

from collections import deque

import torch

from humanoid import LEGGED_GYM_ROOT_DIR
from humanoid.envs.base.base_task import BaseTask

from humanoid.utils.math import *
from humanoid.utils.helpers import *
from .legged_robot_config import LeggedRobotCfg

def get_euler_xyz_tensor(quat):
    r,p,w=get_euler_xyz(quat)
    euler_xyz=torch.stack((r,p,w),dim=1)
    euler_xyz[euler_xyz>np.pi]-=2*np.pi
    return euler_xyz

class LeggedRobot(BaseTask):
    def __init__(
        self,
        cfg:LeggedRobotCfg,         # 机器人环境配置
        sim_params,physics_engine,  # 仿真参数与物理引擎
        sim_device,
        headless
    ):
        self.cfg=cfg
        self.sim_params=sim_params
        self.height_samples=None
        self.debug_viz=False
        self.init_done=False

        self._parse_cfg(self.cfg)
        super().__init__(self.cfg,sim_params,physics_engine,sim_device,headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos,self.cfg.viewer.lookat)

        # 创建仿真以取得关节、刚体和接触力张量
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done=True

    def step(self,actions):
        clip_actions=self.cfg.normalization.clip_actions
        self.actions=torch.clip(
            actions,-clip_actions,clip_actions
        ).to(self.device)

        self.render()

        for _ in range(self.cfg.control.decimation):
            # 根据动作计算关节
            self.torques=self._compute_torques(self.actions).view(self.torques.shape)
            self.robots.set_dof_actuation_forces(self.torques[:, self.to_sim], self.all_ids)
            self.world.step(render=False)
            self._read_joints()
        self.post_physics_step()

        clip_obs=self.cfg.normalization.clip_observations
        self.obs_buf=torch.clip(self.obs_buf,-clip_obs,clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf=torch.clip(self.privileged_obs_buf,-clip_obs,clip_obs)
        
        return self.obs_buf,self.privileged_obs_buf,self.rew_buf,self.reset_buf,self.extras

    def reset(self):
        # 重置所有环境，并送入零动作并走两步，返回初始观测
        self.reset_idx(torch.arange(self.num_envs,device=self.device))
        obs,privileged_obs,_,_,_=self.step(torch.zeros(self.num_envs,self.num_actions,device=self.device,requires_grad=False))
        return obs,privileged_obs

    def post_physics_step(self):
        self._read_bodies()
        self.episode_length_buf+=1
        self.common_step_counter+=1

        # 奖世界坐标系的重力速度转换为机器人自身坐标系
        self.base_quat[:]=self.root_states[:,3:7]
        self.base_lin_vel[:]=quat_rotate_inverse(self.base_quat,self.root_states[:,7:10])
        self.base_ang_vel[:]=quat_rotate_inverse(self.base_quat,self.root_states[:,10:13])
        self.projected_gravity[:]=quat_rotate_inverse(self.base_quat,self.gravity_vec)
        self.base_euler_xyz=get_euler_xyz_tensor(self.base_quat)

        # 更新速度指令、地形高度、根节点速度扰动等等
        self._post_physics_step_callback()

        # 先判断是否终止并计算奖励
        self.check_termination()
        self.compute_reward()
        # 获取终止的环境的编号
        env_ids=self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        # 计算最新状态的观测
        self.compute_observations()


        # 保存上一时刻的状态
        self.last_last_actions[:]=torch.clone(self.last_actions[:])
        self.last_actions[:]=self.actions[:]
        self.last_dof_vel[:]=self.dof_vel[:] 
        self.last_root_vel[:]=self.root_states[:,7:13]
        self.last_rigid_state[:]=self.rigid_state[:]

    def check_termination(self):
        # 对于环境中需要检测的刚体，找出接触力大于1的，则该环境reset
        self.reset_buf=torch.any(
            torch.norm(self.contact_forces[:,self.termination_contact_indices,:],dim=-1)>1.,
            dim=1
        )
        # 计算超时buf, 并加入重置buf
        self.time_out_buf=self.episode_length_buf>self.max_episode_length
        self.reset_buf|=self.time_out_buf

    def reset_idx(self,env_ids):
        if len(env_ids)==0:
            return
        # 若启用课程学习，则按照表现调整地形难度和速度指令范围
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # 若启用指令课程且达一定步数
        if self.cfg.commands.curriculum and (self.common_step_counter% self.max_episode_length==0):
            self.update_command_curriculum(env_ids)

        # 重置关键和根状态，重新采样指令
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)

        # 清零动作
        self.last_last_actions[env_ids]=0.0     
        self.actions[env_ids]=0.0               # 动作清零
        self.last_actions[env_ids]=0.0          # 上一刻动作清零
        self.last_rigid_state[env_ids]=0.0      # 上一刻刚体状态
        self.last_dof_vel[env_ids]=0.0          # 上一刻关节速度
        self.feet_air_time[env_ids]=0.0         # 脚滞空时间
        self.episode_length_buf[env_ids]=0.0    # 轨迹长度
        self.reset_buf[env_ids]=1.0             # 把对应环境reset标记
        self.random_half_phase[0,env_ids]=torch.pi*torch.randint(0,2,(len(env_ids),),device=self.device)

        # 记录reward
        if getattr(self,"record_eval_rewards",False):
            self.eval_episode_ids=env_ids.clone()
            self.eval_episode_rewards={
                key:values[env_ids].clone() for key,values in self.episode_sums.items()
            }
        # 记录episode
        self.extras['episode']={}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_"+key]=torch.mean(self.episode_sums[key][env_ids])/self.max_episode_length_s
            self.episode_sums[key][env_ids]=0.
        # 记录地形trimesh和指令课程情况
        if self.cfg.terrain.mesh_type=="trimesh":
            self.extras["episode"]["terrain_level"]=torch.mean(self.terrain_levels.float())
        if self.cfg.commands.curriculum:
            self.extras["episode"]['max_command_x']=self.command_ranges["lin_vel_x"][1]
        # 记录是否超时
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"]=self.time_out_buf
        # 环境重置后，重新计算各种速度
        self.base_quat[env_ids]=self.root_states[env_ids,3:7]
        self.base_euler_xyz=get_euler_xyz_tensor(self.base_quat)
        self.projected_gravity[env_ids]=quat_rotate_inverse(self.base_quat[env_ids],self.gravity_vec[env_ids])

    def compute_reward(self):
        self.rew_buf[:]=0.

        for i in range(len(self.reward_functions)):
            # 取出该项奖励名字，并计算该项奖励
            name=self.reward_names[i]
            rew=self.reward_functions[i]()*self.reward_scales[name]
            self.rew_buf+=rew
            self.episode_sums[name]+=rew

        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:]=torch.clip(self.rew_buf[:],min=0.)

        # 计算终止奖励
        if "termination" in self.reward_scales:
            rew=self._reward_termination()*self.reward_scales["termination"]
            self.rew_buf+=rew
            self.episode_sums["termination"]+=rew

    def _post_physics_step_callback(self):
        env_ids=(self.episode_length_buf%int(self.cfg.commands.resampling_time/self.dt)==0).nonzero(as_tuple=False).flatten()
        self._resample_commands(env_ids)

        # 朝向模式下，把目标朝向与当前朝向之差转为偏航角速度
        if self.cfg.commands.heading_command:
            forward=quat_apply(self.base_quat,self.forward_vec)
            heading=torch.atan2(forward[:,1],forward[:,0])
            self.commands[:,2]=torch.clip(0.5*wrap_to_pi(self.commands[:,3]-heading),-1.,1,)

        # 崎岖模式下，额外采样周围地面高度
        if self.cfg.terrain.measure_heights:
            self.measured_heights=self._get_heights()

        # 定期改变机器人根节点速度
        if self.cfg.domain_rand.push_robots and (self.common_step_counter%self.cfg.domain_rand.push_interval==0): # TODO PR
            self._push_robots()

    def _resample_commands(self,env_ids):
        self.commands[env_ids,0]=torch_rand_float(self.command_ranges["lin_vel_x"][0],self.command_ranges["lin_vel_x"][1],(len(env_ids),1),device=self.device).squeeze(1)
        self.commands[env_ids,1]=torch_rand_float(self.command_ranges["lin_vel_y"][0],self.command_ranges["lin_vel_y"][1],(len(env_ids),1),device=self.device).squeeze(1)

        if self.cfg.commands.heading_command:
            self.commands[env_ids,3]=torch_rand_float(self.command_ranges["heading"][0],self.command_ranges["heading"][1],(len(env_ids),1),device=self.device).squeeze(1)
        else:
            self.commands[env_ids,2]=torch_rand_float(self.command_ranges["ang_vel_yaw"][0],self.command_ranges["ang_vel_yaw"][1],(len(env_ids),1),device=self.device).squeeze(1)

        self.commands[env_ids,:2]*=(torch.norm(self.commands[env_ids,:2],dim=1)>self.cfg.commands.lin_vel_dead_limit).unsqueeze(1)

    def _compute_torques(self,actions):
        """将动作解释为关节目标角偏移，经 PD 控制并裁剪后返回力矩。"""
        # 目标关节角 = 默认角 + 动作缩放；PD 力矩再按关节上限裁剪
        actions_scaled=actions*self.cfg.control.action_scale
        p_gains=self.p_gains
        d_gains=self.d_gains
        torques=p_gains*(actions_scaled+self.default_dof_pos-self.dof_pos)-d_gains*self.dof_vel

        return torch.clip(torques,-self.torque_limits,self.torque_limits)

    def _reset_dofs(self,env_ids):
        """将指定环境的关节位置设为默认角 ±0.1 rad，速度清零。"""
        # 关节位置在默认角附近扰动，速度清零，再写回 Isaac Gym
        self.dof_pos[env_ids]=self.default_dof_pos+torch_rand_float(-0.1,0.1,(len(env_ids),self.num_dof),device=self.device)
        self.dof_vel[env_ids]=0.

        ids = env_ids.int()
        self.robots.set_dof_positions(self.dof_pos[:, self.to_sim], ids)
        self.robots.set_dof_velocities(self.dof_vel[:, self.to_sim], ids)

    def _reset_root_states(self,env_ids):
        """将指定环境的根节点放回出生点；复杂地形上随机偏移 XY。
        按各环境的地形原点放置机器人；复杂地形上再随机偏移 XY"""
        self.root_states[env_ids]=self.base_init_state
        self.root_states[env_ids,:3]+=self.env_origins[env_ids]
        if self.custom_origins:
            self.root_states[env_ids,:2]+=torch_rand_float(-1.0,1.0,(len(env_ids),2),device=self.device)

        if self.cfg.asset.fix_base_link:
            self.root_states[env_ids,7:13]=0.0
            self.root_states[env_ids,2]+=1.8
        # else:
        #     self.root_states[env_ids, 7:13] = torch_rand_float(-0.05, 0.05, (len(env_ids), 6), device=self.device)

        ids = env_ids.int()
        self.robots.set_root_transforms(self.root_states[:, :7].contiguous(), ids)
        self.robots.set_root_velocities(self.root_states[:, 7:].contiguous(), ids)

    def _update_terrain_curriculum(self,env_ids):
        if not self.init_done:
            return 
        distance=torch.norm(self.root_states[env_ids,:2]-self.env_origins[env_ids,:2],dim=1)

        move_up=distance>self.terrain.env_length/2
        move_down=(distance<torch.norm(self.commands[env_ids,:2],dim=1)*self.max_episode_length_s*0.5) & ~move_up
        self.terrain_levels[env_ids]+=1*move_up-1*move_down

        # 超过最高等级时随机回到某个等级，同时更新环境出生位置
        self.terrain_levels[env_ids]=torch.where(
            self.terrain_levels[env_ids]>=self.max_terrain_level,
            torch.randint_like(self.terrain_levels[env_ids],self.max_terrain_level),
            torch.clip(self.terrain_levels[env_ids],0)
        )
        self.env_origins[env_ids]=self.terrain_origins[self.terrain_levels[env_ids],self.terrain_types[env_ids]]

    def update_command_curriculum(self,env_ids):
        if torch.mean(self.episode_sums["tracking_lin_vel"][env_ids])/self.max_episode_length>0.8*self.reward_scales["tracking_lin_vel"]:
            self.command_ranges["lin_vel_x"][0]=np.clip(self.command_ranges["lin_vel_x"][0]-0.5,-self.cfg.commands.max_curriculum,0.)
            self.command_ranges["lin_vel_x"][1]=np.clip(self.command_ranges["lin_vel_x"][1]+0.5, 0., self.cfg.commands.max_curriculum,)
    def _init_buffers(self):
        self.dof_pos = torch.empty(self.num_envs, self.num_dof, device=self.device)
        self.dof_vel = torch.empty_like(self.dof_pos)
        self.root_states = torch.empty(self.num_envs, 13, device=self.device)
        self.rigid_state = torch.empty(self.num_envs, self.num_bodies, 13, device=self.device)
        self.contact_forces = torch.zeros(self.num_envs, self.num_bodies, 3, device=self.device)
        self._read_joints()
        self._read_bodies()
        self.base_quat = self.root_states[:, 3:7]
        self.base_euler_xyz = get_euler_xyz_tensor(self.base_quat)
        self.common_step_counter = 0
        self.extras = {}
        self.noise_scale_vec = self._get_noise_scale_vec(self.cfg)
        self.gravity_vec = to_torch([0., 0., -1.], device=self.device).repeat((self.num_envs, 1))
        self.forward_vec = to_torch([1., 0., 0.], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.p_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.d_gains = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_last_actions = torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        self.last_rigid_state = torch.zeros_like(self.rigid_state)
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])
        self.commands = torch.zeros(self.num_envs, self.cfg.commands.num_commands, dtype=torch.float, device=self.device, requires_grad=False) # x vel, y vel, yaw vel, heading
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel], device=self.device, requires_grad=False,) # TODO change this
        self.feet_air_time = torch.zeros(self.num_envs, self.feet_indices.shape[0], dtype=torch.float, device=self.device, requires_grad=False)
        self.last_contacts = torch.zeros(self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False)
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.base_pos = self.root_states[:, 0:3]
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.measured_heights = 0

        # 按关节名称匹配配置中的默认角度、PD 刚度和阻尼
        self.default_dof_pos = torch.zeros(self.num_dof, dtype=torch.float, device=self.device, requires_grad=False)
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            # print(name)
            self.default_dof_pos[i] = self.cfg.init_state.default_joint_angles[name]
            found = False
            for dof_name in self.cfg.control.stiffness.keys():

                if dof_name in name:
                    self.p_gains[:, i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[:, i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[:, i] = 0.
                self.d_gains[:, i] = 0.
                print(f"PD gain of joint {name} were not defined, setting them to zero")
        

        self.rand_push_force = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.rand_push_torque = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        self.default_joint_pd_target = self.default_dof_pos.clone()
        # Actor 与 Critic 分别保存多帧观测历史，供具体环境拼接输入
        self.obs_history = deque(maxlen=self.cfg.env.frame_stack)
        self.critic_history = deque(maxlen=self.cfg.env.c_frame_stack)
        for _ in range(self.cfg.env.frame_stack):
            self.obs_history.append(torch.zeros(
                self.num_envs, self.cfg.env.num_single_obs, dtype=torch.float, device=self.device))
        for _ in range(self.cfg.env.c_frame_stack):
            self.critic_history.append(torch.zeros(
                self.num_envs, self.cfg.env.single_num_privileged_obs, dtype=torch.float, device=self.device))

    def _prepare_reward_function(self):
        for key in list(self.reward_scales.keys()):
            scale=self.reward_scales[key]
            if scale==0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key]*=self.dt
            
        self.reward_functions=[]
        self.reward_names=[]
        for name,scale in self.reward_scales.items():
            if name=="termination":
                continue
            self.reward_names.append(name)
            name='_reward_'+name
            self.reward_functions.append(getattr(self,name))

        self.episode_sums={
            name:torch.zeros(self.num_envs,dtype=torch.float,device=self.device,requires_grad=False) for name in self.reward_scales.keys()
        }

    def _parse_cfg(self, cfg):
        # 一个策略步长 = 物理步长 × decimation；据此换算回合和扰动间隔
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        if self.cfg.terrain.mesh_type not in ['heightfield', 'trimesh']:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)
