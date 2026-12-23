import os
import copy
import torch
import numpy as np
import random

import argparse

from humanoid import LEGGED_GYM_ENVS_DIR,LEGGED_GYM_ROOT_DIR, video_parser

def class_to_dict(obj)->dict:
    # 如果对象中没有字典，直接返回
    if not hasattr(obj,"__dict__"):
        return obj

    result={}
    # 把对象作为dir遍历key
    for key in dir(obj):
        # 如果key用'_'开头，直接跳过
        if key.startswith('_'):
            continue

        element=[]
        # 获取key对应的value
        val=getattr(obj,key)
        # 如果value是list, 将其中元素放进element
        if isinstance(val,list):
            for item in val:
                element.append(class_to_dict(item))
        # 若value不是，递归处理
        else:
            element=class_to_dict(val)
        
        result[key]=element

    return result

def update_class_from_dict(obj, dict):
    # 遍历字典中的属性名和新值
    for key, val in dict.items():
        # 读取现有属性；不存在则得到 None
        attr = getattr(obj, key, None)

        # 如果现有属性是一个类，就递归更新这个类内部的属性
        if isinstance(attr, type):
            update_class_from_dict(attr, val)
        else:
            # 否则直接设置属性，通常也可以新增不存在的属性
            setattr(obj, key, val)

    return  # 返回 None，修改已经直接作用于 obj

def set_seed(seed):
    if seed==-1:
        seed=np.random.randint(0,10000)
    print("Setting seed: {}".format(seed))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"]=str(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_load_path(root,load_run=-1,checkpoint=-1):
    try:
        # runs 为root下的文件列表
        runs=os.listdir(root)
        runs.sort()
        # 移除exported，仅保留pt
        if "exported" in runs:
            runs.remove("exported")
        last_run=os.path.join(root,runs[-1])
    except:
        raise ValueError("No runs in this directory: "+root)

    if load_run==-1:
        load_run=last_run
    else:
        load_run=os.path.join(root,load_run)

    if checkpoint==-1:
        models=[file for file in os.listdir(load_run) if "model" in file]
        models.sort(key=lambda m:"{0:0>15}".format(m))
        model=models[-1]
    else:
        model="model_{}.pt".format(checkpoint)

    load_path=os.path.join(load_run,model)
    return load_path

def update_cfg_from_args(env_cfg,train_cfg,args):
    if env_cfg is not None:
        if args.num_envs is not None:
            env_cfg.env.num_envs=args.num_envs
    
    if train_cfg is not None:
        if args.seed is not None:
            train_cfg.seed=args.seed
        if args.max_iterations is not None:
            train_cfg.runner.max_iterations=args.max_iterations
        if args.resume:
            train_cfg.runner.resume=args.resume
        if args.experiment_name is not None:
            train_cfg.runner.experiment_name=args.experiment_name
        if args.run_name is not None:
            train_cfg.runner.run_name=args.run_name
        if args.load_run is not None:
            train_cfg.runner.load_run=args.load_run
        if args.checkpoint is not None:
            train_cfg.runner.checkpoint=args.checkpoint
    
    return env_cfg,train_cfg

def get_args(*, evaluation=False):
    custom_parameters = [
        {
            "name": "--task",
            "type": str,
            "default": "pai_ppo",
            "help": "Resume training or start testing from a checkpoint. Overrides config file if provided.",
        },
        {
            "name": "--resume",
            "action": "store_true",
            "default": False,
            "help": "Resume training from a checkpoint",
        },
        {
            "name": "--experiment_name",
            "type": str,
            "help": "Name of the experiment to run or load. Overrides config file if provided.",
        },
        {
            "name": "--run_name",
            "type": str,
            "help": "Name of the run. Overrides config file if provided.",
            "default": "v1",
        },
        {
            "name": "--load_run",
            "type": str,
            "help": "Name of the run to load when resume=True. If -1: will load the last run. Overrides config file if provided.",
        },
        {
            "name": "--checkpoint",
            "type": int,
            "help": "Saved model checkpoint number. If -1: will load the last checkpoint. Overrides config file if provided.",
        },
        {
            "name": "--headless",
            "action": "store_true",
            "default": True,
            "help": "Headless server mode (always enabled)",
        },
        {
            "name": "--horovod",
            "action": "store_true",
            "default": False,
            "help": "Use horovod for multi-gpu training",
        },
        {
            "name": "--rl_device",
            "type": str,
            "default": "cuda:0",
            "help": "Device used by the RL algorithm, (cpu, gpu, cuda:0, cuda:1 etc..)",
        },
        {
            "name": "--num_envs",
            "type": int,
            "help": "Number of environments to create. Overrides config file if provided.",
        },
        {
            "name": "--seed",
            "type": int,
            "help": "Random seed. Overrides config file if provided.",
        },
        {
            "name": "--max_iterations",
            "type": int,
            "help": "Maximum number of training iterations. Overrides config file if provided.",
        },
    ]

    parser = argparse.ArgumentParser(description="Pi PPO on Isaac Lab", allow_abbrev=False,
                                     parents=[video_parser()] if evaluation else [])
    for spec in custom_parameters:
        parser.add_argument(spec.pop("name"), **spec)
    parser.add_argument("--sim_device", choices=["cuda:0", "cpu"], default="cuda:0")
    parser.add_argument("--graphics_device_id", type=int, default=0)
    if evaluation:
        parser.add_argument("--export", action=argparse.BooleanOptionalAction, default=True,
                            help="Export TorchScript and ONNX policies during play")
    args = parser.parse_args()
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args.load_run == "-1":
        args.load_run = -1
    return args


def export_policy_as_jit(actor_critic,path):
    os.makedirs(path,exist_ok=True)
    path=os.path.join(path,"policy_torch.pt")
    model=copy.deepcopy(actor_critic).to("cpu")
    dummy_input=torch.randn(1,705)
    trace_script_module=torch.jit.trace(model,dummy_input)
    trace_script_module.save(path)

def export_policy_to_onnx(actor_critic,path):
    os.makedirs(path,exist_ok=True)
    model_path=os.path.join(path,"policy_onnx.onnx")
    model=copy.deepcopy(actor_critic).to("cpu")
    model.eval()

    batch_size=1
    num_observations=705
    dummy_input=torch.randn(batch_size,num_observations)

    torch.onnx.export(
        model,
        dummy_input,
        model_path,
        export_params=True,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output']
    )
    print(f"模型已导出为 ONNX 格式，保存路径：{model_path}")