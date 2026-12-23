from humanoid import start_simulation


def train(args):
    from humanoid.envs import task_registry
    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)
    ppo_runner.learn(num_learning_iterations=train_cfg.runner.max_iterations, init_at_random_ep_len=True)

if __name__ == '__main__':
    app = start_simulation()
    try:
        from humanoid.utils.helpers import get_args
        train(get_args())
        print("Training completed", flush=True)
    except BaseException as exc:
        import traceback
        if not isinstance(exc, SystemExit) or exc.code:
            traceback.print_exc()
            app.close(skip_cleanup=True, exit_code=1)
        raise
    finally:
        app.close()
