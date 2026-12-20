"""Episode -> Isaac Lab InteractiveScene (Isaac Lab 2.3.2 / Isaac Sim 5.1).

Usage (after AppLauncher):
    sim = make_sim(ep)
    built = build_scene(ep, sim)        # spawns, authors joints, creates contact sensors
    sim.reset()                         # physics handles come alive here
    reset_robots(built)                 # articulations start at their configured init_state
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import PhysxCfg, RenderCfg, SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from pxr import Usd, UsdPhysics

from ...core.layout import Body, Episode, Joint
from ...core.spec import load_common
from . import usd as U
from .robots import robot_cfg

ENV_NS = "/World/envs/env_0"
REGEX_NS = "{ENV_REGEX_NS}"            # substituted by InteractiveScene for cfgs set on the scene cfg
SENSOR_NS = "/World/envs/env_.*"       # sensors are created by hand after the scene -> no substitution

# PhysX contact filtering is only guaranteed between rigid bodies: a static collider that a
# sensor lists as a partner (e.g. the Table) is spawned as a kinematic rigid body instead.
STATIC_PARTNERS_AS_KINEMATIC = True


@configclass
class _SceneCfg(InteractiveSceneCfg):
    pass


@dataclass
class BuiltScene:
    scene: InteractiveScene
    ep: Episode
    objects: dict[str, str] = field(default_factory=dict)       # body name -> scene key (RigidObject)
    chains: dict[str, str] = field(default_factory=dict)        # chain name -> scene key (collection)
    robots: dict[str, str] = field(default_factory=dict)        # log prefix -> scene key (Articulation)
    sensors: dict[str, list[str]] = field(default_factory=dict) # sensor -> expanded partner names
    scripted: set[str] = field(default_factory=set)             # logged but not controllable
    robot_links: dict[str, list[str]] = field(default_factory=dict)


def make_sim(ep: Episode, device: str = "cpu") -> SimulationContext:
    s = ep.sim
    cfg = SimulationCfg(dt=float(s["dt"]), device=device, render_interval=max(1, int(round(0.02 / s["dt"]))),
                        physx=PhysxCfg(solver_type=1, min_position_iteration_count=int(s["pos_iters"]),
                                       min_velocity_iteration_count=int(s["vel_iters"])),
                        # DLAA keeps fine markings in the small observation cameras at native resolution. Without
                        # translucency a material with an opacity below 1 (glass, plastic strips) is not drawn at all.
                        render=RenderCfg(antialiasing_mode="DLAA", enable_translucency=True))
    return SimulationContext(cfg)


def _key(name: str) -> str:
    return "obj_" + re.sub(r"\W", "_", name)


def _materials(b: Body):
    vis = sim_utils.PreviewSurfaceCfg(diffuse_color=b.color or (0.6, 0.6, 0.6), opacity=float(b.opacity),
                                      emissive_color=(b.color or (1, 1, 1)) if b.meta.get("emissive") else (0.0, 0.0, 0.0))
    phys = None
    if b.friction is not None:
        phys = sim_utils.RigidBodyMaterialCfg(static_friction=b.friction[0], dynamic_friction=b.friction[1],
                                              restitution=float(b.restitution or 0.0))
    return vis, phys


def _primitive_spawn(b: Body, collide: bool, rigid_props=None, mass=None, contact=False):
    shape = b.parts[0].shape
    vis, phys = _materials(b)
    common = dict(visual_material=vis)
    if collide:
        c = load_common()["sim_defaults"]
        common.update(collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=c["contact_offset"],
                                                                       rest_offset=c["rest_offset"]),
                      physics_material=phys)
    if rigid_props is not None:
        common.update(rigid_props=rigid_props, mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                      activate_contact_sensors=contact)
    if shape.type == "box":
        return sim_utils.CuboidCfg(size=tuple(shape.size), **common)
    if shape.type == "cylinder":
        return sim_utils.CylinderCfg(radius=shape.radius, height=shape.height, axis=shape.axis, **common)
    if shape.type == "capsule":
        return sim_utils.CapsuleCfg(radius=shape.radius, height=shape.height, axis=shape.axis, **common)
    if shape.type == "sphere":
        return sim_utils.SphereCfg(radius=shape.radius, **common)
    raise ValueError(shape.type)


def _rigid_props(ep: Episode, kinematic: bool):
    return sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=kinematic,
                                            solver_position_iteration_count=int(ep.sim["pos_iters"]),
                                            solver_velocity_iteration_count=int(ep.sim["vel_iters"]))


def build_scene(ep: Episode, sim: SimulationContext, control_mode: str = "ik") -> BuiltScene:
    if control_mode != "ik":
        raise ValueError(f"unknown control mode {control_mode!r}; the robot is driven by TCP pose targets ('ik')")
    floor_z = load_common()["frames"][ep.frame]["floor_z"]
    cfg = _SceneCfg(num_envs=1, env_spacing=5.0, replicate_physics=False)
    # Floor collider, floor, lights and backdrop come from the episode's set (set_usd.build_environment).
    cfg.robot = robot_cfg(ep.robot, ep.robot_bases[0], "Robot", ep.robot_start_joints)
    built_robots = {"robot": "robot"}

    scripted = set()
    for h in ep.hooks:
        if h.type == "partner_transfer":
            q = h.params["initial"] if "initial" in h.params else h.params["targets"][0]
            initial = {f"panda_joint{i}": v for i, v in enumerate(q[:7], 1)}
            initial["panda_finger_joint.*"] = q[7]
            cfg.robot_peer = robot_cfg("franka", h.params["base"], "Robot_peer", initial)
            built_robots["robot_peer"] = "robot_peer"
            scripted.add("robot_peer")

    partners = {p for s in ep.sensors for p in s.partners}
    children: dict[str, list[Body]] = {}
    for b in ep.bodies:
        if b.kind == "visual" and b.meta.get("parent"):
            children.setdefault(b.meta["parent"], []).append(b)

    objects = {}
    for b in ep.bodies:
        if b.kind == "visual" and b.meta.get("parent"):
            continue
        prim = f"{REGEX_NS}/{b.name}"
        init_r = RigidObjectCfg.InitialStateCfg(pos=tuple(b.pos), rot=tuple(b.quat))
        init_a = AssetBaseCfg.InitialStateCfg(pos=tuple(b.pos), rot=tuple(b.quat))
        kind = b.kind
        if kind == "static" and STATIC_PARTNERS_AS_KINEMATIC and b.name in partners:
            kind = "kinematic"
        if kind == "visual":
            # A printed frame needs all four strokes. A primitive spawn only uses parts[0].
            spawn = (sim_utils.UsdFileCfg(usd_path=U.write_compound_usd(b, dynamic=False))
                     if b.is_compound else _primitive_spawn(b, collide=False))
            setattr(cfg, _key(b.name), AssetBaseCfg(prim_path=prim, spawn=spawn, init_state=init_a))
            continue
        compound = b.is_compound or b.name in children
        if kind == "static":
            spawn = (sim_utils.UsdFileCfg(usd_path=U.write_compound_usd(b, children.get(b.name, []), dynamic=False))
                     if compound else _primitive_spawn(b, collide=True))
            setattr(cfg, _key(b.name), AssetBaseCfg(prim_path=prim, spawn=spawn, init_state=init_a))
            continue
        rp = _rigid_props(ep, kinematic=(kind == "kinematic"))
        mass = float(b.mass or 1.0)
        if compound:
            spawn = sim_utils.UsdFileCfg(usd_path=U.write_compound_usd(b, children.get(b.name, []), dynamic=True),
                                         rigid_props=rp, mass_props=sim_utils.MassPropertiesCfg(mass=mass),
                                         activate_contact_sensors=b.contact_sensor)
        else:
            spawn = _primitive_spawn(b, collide=True, rigid_props=rp, mass=mass, contact=b.contact_sensor)
        setattr(cfg, _key(b.name), RigidObjectCfg(prim_path=prim, spawn=spawn, init_state=init_r))
        objects[b.name] = _key(b.name)

    chains = {}
    c = load_common()["sim_defaults"]
    for ch in ep.chains:
        segs = {}
        for i, name in enumerate(ch.segment_names()):
            center, q, L = U.segment_pose(ch.nodes[i], ch.nodes[i + 1])
            segs[name] = RigidObjectCfg(
                prim_path=f"{REGEX_NS}/{name}",
                spawn=sim_utils.CapsuleCfg(
                    radius=ch.radius, height=max(L - 2 * ch.radius, 1e-3), axis="Z",
                    rigid_props=_rigid_props(ep, False), mass_props=sim_utils.MassPropertiesCfg(mass=ch.segment_mass),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=c["contact_offset"],
                                                                     rest_offset=c["rest_offset"]),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=ch.friction[0],
                                                                    dynamic_friction=ch.friction[1]),
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=tuple(ch.meta.get("color", (0.95, 0.75, 0.10))))),   # Chain.meta["color"]
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(center), rot=tuple(q)))
        setattr(cfg, f"chain_{ch.name}", RigidObjectCollectionCfg(rigid_objects=segs))
        chains[ch.name] = f"chain_{ch.name}"

    scene = InteractiveScene(cfg)
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    for body in ep.bodies:
        if "details" in body.meta:
            U.add_details(stage, f"{ENV_NS}/{body.name}", body)
    from . import set_usd
    set_usd.build_environment(stage, ep, floor_z)
    for body in ep.bodies:                                           # finishes / textures (visual only)
        if any(body.meta.get(k) for k in ("material", "part_materials", "camera_only")):
            set_usd.dress_body(stage, f"{ENV_NS}/{body.name}", body)
    built = BuiltScene(scene=scene, ep=ep, objects=objects, chains=chains, robots=built_robots, scripted=scripted)
    built.robot_links = {pre: _robot_links(stage, f"{ENV_NS}/{key.capitalize()}") for pre, key in built.robots.items()}
    _author_joints(ep, stage)
    _make_sensors(built)
    return built


def reset_robots(built: BuiltScene) -> None:
    """Put every articulation at its configured initial state and hold it there.

    ``sim.reset()`` / ``scene.reset()`` do not write ``init_state`` into PhysX: without this the
    robot starts from the USD's authored joint values (Franka fingers ~closed, arm off its home
    pose) and then visibly moves toward the PD targets during the first ~0.2 s.
    """
    sc = built.scene
    for key in built.robots.values():
        r = sc[key]
        root = r.data.default_root_state.clone()
        root[:, :3] += sc.env_origins
        r.write_root_pose_to_sim(root[:, :7])
        r.write_root_velocity_to_sim(root[:, 7:])
        q, qd = r.data.default_joint_pos.clone(), r.data.default_joint_vel.clone()
        r.write_joint_state_to_sim(q, qd)
        r.set_joint_position_target(q)
        r.set_joint_velocity_target(torch.zeros_like(qd))
        r.reset()
    sc.write_data_to_sim()


def reset_objects(built: BuiltScene) -> None:
    """Put every object and cable segment back at its sampled spawn pose, at rest.

    Between ``sim.reset()`` and ``reset_robots()`` PhysX steps the robots in their USD default
    pose, which can sweep through objects in front of them. Call this after ``reset_robots()`` and before the presettle.
    """
    sc = built.scene
    for name, key in built.objects.items():
        o = sc[key]
        st = o.data.default_root_state.clone()
        st[:, :3] += sc.env_origins
        o.write_root_pose_to_sim(st[:, :7])
        # PhysX derives velocities from kinematic targets and rejects direct writes
        # for kinematics, including static sensor partners promoted at spawn.
        if built.ep.body(name).kind == "rigid":
            o.write_root_velocity_to_sim(torch.zeros_like(st[:, 7:]))
        o.reset()
    for key in built.chains.values():
        c = sc[key]
        st = c.data.default_object_state.clone()                     # (envs, segments, 13)
        st[..., :3] += sc.env_origins[:, None, :]
        c.write_object_pose_to_sim(st[..., :7])
        c.write_object_velocity_to_sim(torch.zeros_like(st[..., 7:]))
        c.reset()
    sc.write_data_to_sim()


def _robot_links(stage, root: str) -> list[str]:
    """Names of all rigid links under the robot prim (expands "robot/*" sensor partners)."""
    prim = stage.GetPrimAtPath(root)
    if not prim.IsValid():
        raise RuntimeError(f"robot prim {root} not found on stage")
    return [p.GetName() for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def _body_path(name: str) -> str:
    return f"{ENV_NS}/{name}"


def _author_joints(ep: Episode, stage) -> None:
    poses = {b.name: (b.pos, b.quat) for b in ep.bodies}
    for ch in ep.chains:
        for i, name in enumerate(ch.segment_names()):
            c, q, _ = U.segment_pose(ch.nodes[i], ch.nodes[i + 1])
            poses[name] = (c, q)
    for j in ep.joints:
        U.add_joint(stage, f"{ENV_NS}/Joints/{j.name}", j, _body_path(j.body0) if j.body0 else None,
                    _body_path(j.body1), poses.get(j.body0), poses[j.body1])
    for ch in ep.chains:
        segs = ch.segment_names()
        links = [(ch.top_attach, segs[0], ch.nodes[0])]
        links += [(segs[i], segs[i + 1], ch.nodes[i + 1]) for i in range(len(segs) - 1)]
        links += [(segs[-1], ch.bottom_attach, ch.nodes[-1])]
        for k, (a, b, node) in enumerate(links):
            if b is None:                                          # bottom anchored to the world
                a, b = None, a
            jt = Joint(f"{ch.name}_j{k:02d}", "spherical", a, b, anchor=node,
                       stiffness=ch.joint_stiffness, damping=ch.joint_damping)
            U.add_joint(stage, f"{ENV_NS}/Joints/{jt.name}", jt, _body_path(a) if a else None, _body_path(b),
                        poses.get(a), poses[b])


def _expand(partners: list[str], robot_links: dict[str, list[str]]) -> list[str]:
    explicit = set(partners)
    out = []
    for p in partners:
        if p.endswith("/*"):
            pre = p[:-2]
            out += [f"{pre}/{ln}" for ln in robot_links.get(pre, []) if f"{pre}/{ln}" not in explicit]
        else:
            out.append(p)
    return list(dict.fromkeys(out))


def _prim_expr(ref: str) -> str:
    if ref.startswith("robot"):
        pre, link = ref.split("/", 1)
        return f"{SENSOR_NS}/{pre.capitalize()}/{link}"
    return f"{SENSOR_NS}/{ref}"


def _make_sensors(built: BuiltScene) -> None:
    for s in built.ep.sensors:
        partners = _expand(s.partners, built.robot_links)
        cfg = ContactSensorCfg(prim_path=_prim_expr(s.body), update_period=0.0, history_length=1,
                               filter_prim_paths_expr=[_prim_expr(p) for p in partners])
        built.scene.sensors[s.name] = ContactSensor(cfg)            # initialised on sim.reset()
        built.sensors[s.name] = partners
