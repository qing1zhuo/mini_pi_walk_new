# mini_pi_walk_isaaclab_linux

Linux 无头训练副本，目标环境为 IsaacLab-Arena 的 Python 3.12、Isaac Sim 6.1.0.0 和 Isaac Lab 17.0.2。默认不创建界面，不录制视频，W&B 默认禁用。保留原始 PPO、Transformer、训练配置与 Pi 平地任务。更换物理引擎后不能保证轨迹与 Isaac Gym 一致。

[环境与静态检查](docs/1.%20environment.md) · [训练、续训和评测](docs/2.%20train_eval.md) · [导出验证](docs/3.%20deploy.md)

- `humanoid/__init__.py` 使用 AppLauncher 启动无头 Kit。
- `humanoid/utils/terrain.py` 导入 URDF，通过 InteractiveScene 放置环境并用 Lab 的 USD 复制接口分发机器人。
- `humanoid/envs/base/base_task.py` 将 PhysX 张量映射到原策略关节顺序，读取接触力并应用随机化。
- `humanoid/envs/base/legged_robot.py` 每毫秒计算一次力矩，每十步更新策略。
- `humanoid/envs/pai/` 包含任务和参数，`humanoid/algo/` 包含训练器和策略网络。

未指定 `--num_envs` 时训练沿用 4096 个环境。尚未实测目标环境的显存占用，首次测试请显式指定 `--num_envs 4`。本地源码包只包含代码、机器人资源和文档，不含虚拟环境、历史模型和训练日志。
