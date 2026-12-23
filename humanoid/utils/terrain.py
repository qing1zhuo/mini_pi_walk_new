"""Build the flat PhysX scene from the original Pi URDF."""
import hashlib
from pathlib import Path

import torch
from isaaclab import cloner
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade


def robot_usd(source, cfg):
    digest = hashlib.sha256(source.read_bytes())
    for mesh in sorted((source.parent.parent / "meshes").glob("*")):
        if mesh.is_file():
            digest.update(mesh.read_bytes())
    digest.update(str((cfg.asset.fix_base_link, cfg.asset.self_collisions)).encode())
    folder = source.parent.parent / "usd" / digest.hexdigest()[:12]
    result = folder / source.stem / (source.stem + ".usda")
    if not result.exists():
        import omni.kit.app
        manager = omni.kit.app.get_app().get_extension_manager()
        manager.set_extension_enabled_immediate("isaacsim.asset.importer.urdf", True)
        from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
        folder.mkdir(parents=True, exist_ok=True)
        config = URDFImporterConfig(
            urdf_path=str(source), usd_path=str(folder),
            fix_base=cfg.asset.fix_base_link,
            allow_self_collision=not cfg.asset.self_collisions,
            override_joint_stiffness=0.0, override_joint_damping=0.0,
        )
        result = Path(URDFImporter(config=config).import_urdf())
    return result


def build_scene(source, cfg, device):
    if cfg.terrain.mesh_type != "plane" or cfg.terrain.measure_heights:
        raise ValueError("The Pi Isaac Lab task requires plane terrain without height samples")
    path = robot_usd(source, cfg)
    dt, params = cfg.sim.dt, cfg.sim.physx
    physics = PhysxCfg(solver_type=params.solver_type,
                       bounce_threshold_velocity=params.bounce_threshold_velocity)
    sim = SimulationContext(SimulationCfg(dt=dt, device=device, gravity=tuple(cfg.sim.gravity),
                                          render_interval=cfg.control.decimation, physics=physics))
    scene = InteractiveScene(InteractiveSceneCfg(num_envs=cfg.env.num_envs,
                                                env_spacing=cfg.env.env_spacing))
    stage = scene.stage

    plane = UsdGeom.Plane.Define(stage, "/World/Ground")
    plane.CreateAxisAttr("Z")
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
    mat = UsdShade.Material.Define(stage, "/World/FloorMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    physics.CreateStaticFrictionAttr(cfg.terrain.static_friction)
    physics.CreateDynamicFrictionAttr(cfg.terrain.dynamic_friction)
    physics.CreateRestitutionAttr(cfg.terrain.restitution)
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(mat, materialPurpose="physics")

    # Author a single template. Lab replicates it and filters inter-environment contacts.
    robot = UsdGeom.Xform.Define(stage, scene.env_prim_paths[0] + "/Pi").GetPrim()
    robot.GetReferences().AddReference(path.as_posix())
    UsdGeom.XformCommonAPI(robot).SetTranslate(Gf.Vec3d(*cfg.init_state.pos))
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            art.CreateSolverPositionIterationCountAttr(params.num_position_iterations)
            art.CreateSolverVelocityIterationCountAttr(params.num_velocity_iterations)
            art.CreateEnabledSelfCollisionsAttr(not cfg.asset.self_collisions)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateLinearDampingAttr(cfg.asset.linear_damping)
            body.CreateAngularDampingAttr(cfg.asset.angular_damping)
            body.CreateMaxDepenetrationVelocityAttr(params.max_depenetration_velocity)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(params.contact_offset)
            collision.CreateRestOffsetAttr(params.rest_offset)
    # InteractiveScene has already placed the environment roots on a grid.
    # Replicate only the robot so the grid transform is not applied twice.
    cloner.usd_replicate(
        stage, [str(robot.GetPath())], [scene.cloner_cfg.clone_template + "/Pi"],
        torch.arange(scene.num_envs, device=scene.device),
    )
    scene.filter_collisions(global_prim_paths=["/World/Ground"])
    sim.reset()
    return sim, scene
