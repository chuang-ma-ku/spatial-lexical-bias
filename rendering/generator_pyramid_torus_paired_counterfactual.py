#!/usr/bin/env python3
"""Paired counterfactual generator for the pyramid–torus OUTDOOR synthetic dataset.

Adapted from generator_dog_sphere_paired_counterfactual.py. The structural
flow (PairedCounterfactualSystem class, scene loop, CSV output, camera/lighting
setup) is preserved verbatim so downstream consumers can ingest the
output identically.

The only changes from dog_sphere_outdoor:
  - Anchor object: bright yellow #FAE905 **TORUS** (instead of imported dog mesh)
  - Mobile object: teal-green #07BA8C **4-SIDED PYRAMID** (instead of red sphere)
  - Ground: procedural **DARK WET SAND** material (instead of grass)
  - World: procedural **SEA + SKY** gradient (instead of HDRI environment)
  - Material palette: bright yellow + teal green + dark wet sand + sea/sky
    (none of these overlap with cube_sphere / dog_sphere / dog_outdoor)

The function names `create_wood_brown_material`,
`create_metallic_silver_material` and `setup_hdri_world` are legacy names
kept from the dog-sphere generator; they now return the bright-yellow torus
shader, the teal-green pyramid shader, and a procedural sea+sky world
background respectively.

Always outdoor. No indoor branch.

This dataset is intentionally OOD relative to the 6 case-selection datasets:
  - Object identity disjoint: no sphere, no cube, no dog
  - Shape geometry disjoint: torus (loop) + pyramid (4-sided), versus
    cube (axis-aligned box) + sphere (uniform curve) + dog (mesh).
  - Ground disjoint: sand (procedural), versus checkered indoor (cube/dog) or
    grass outdoor (dog_outdoor).
"""

import argparse
import csv
import math
import os
import random
import sys
from pathlib import Path

import bpy
import mathutils
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ASSETS_DIR = REPO_ROOT / "assets"
QUESTION = "What is the spatial relationship between the teal green pyramid and the yellow torus?"
RELATION_ORDER = ("left", "right", "front", "behind")


# ----- Procedural sand material (no asset dependency) -----
def create_sand_material(name):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.cycles.displacement_method = "BOTH"
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_mapping = nodes.new(type="ShaderNodeMapping")
    node_noise_fine = nodes.new(type="ShaderNodeTexNoise")
    node_noise_coarse = nodes.new(type="ShaderNodeTexNoise")
    node_ramp = nodes.new(type="ShaderNodeValToRGB")
    node_bump = nodes.new(type="ShaderNodeBump")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    # Dark / wet-beach sand. Significantly darker than the previous warm-tan
    # palette so the saturated yellow torus and teal-green pyramid don't have
    # to compete with a bright sandy ground.
    node_mapping.inputs[3].default_value = (3.0, 3.0, 3.0)
    node_noise_fine.inputs["Scale"].default_value = 30.0
    node_noise_fine.inputs["Detail"].default_value = 8.0
    node_noise_fine.inputs["Roughness"].default_value = 0.6
    node_noise_coarse.inputs["Scale"].default_value = 4.0
    node_noise_coarse.inputs["Detail"].default_value = 4.0
    node_ramp.color_ramp.elements[0].color = (0.18, 0.13, 0.07, 1.0)   # dark wet sand
    node_ramp.color_ramp.elements[1].color = (0.32, 0.24, 0.14, 1.0)   # mid wet sand
    node_bump.inputs["Strength"].default_value = 0.25

    node_bsdf.inputs["Roughness"].default_value = 0.9
    if "Metallic" in node_bsdf.inputs:
        node_bsdf.inputs["Metallic"].default_value = 0.0

    links.new(node_tex_coord.outputs["UV"], node_mapping.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_noise_fine.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_noise_coarse.inputs["Vector"])
    links.new(node_noise_coarse.outputs["Fac"], node_ramp.inputs["Fac"])
    links.new(node_ramp.outputs["Color"], node_bsdf.inputs["Base Color"])
    links.new(node_noise_fine.outputs["Fac"], node_bump.inputs["Height"])
    links.new(node_bump.outputs["Normal"], node_bsdf.inputs["Normal"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    return mat


# ----- Saturated yellow (for torus anchor) -----
# Flat saturated yellow #FAE905 (sRGB 250,233,5). Linear-sRGB equivalents
# computed via the standard sRGB EOTF so the rendered color matches the hex.
# Subtle surface noise gives a non-CG matte-plastic look.
# Function name retained to minimize diff downstream.
def create_wood_brown_material():
    mat = bpy.data.materials.new(name="YellowFAE905")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_noise = nodes.new(type="ShaderNodeTexNoise")
    node_bump = nodes.new(type="ShaderNodeBump")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    node_noise.inputs["Scale"].default_value = 18.0
    node_noise.inputs["Detail"].default_value = 6.0
    node_bump.inputs["Strength"].default_value = 0.04

    # #FAE905 sRGB → linear: (0.9559, 0.8227, 0.0015)
    node_bsdf.inputs["Base Color"].default_value = (0.9559, 0.8227, 0.0015, 1.0)
    if "Metallic" in node_bsdf.inputs:
        node_bsdf.inputs["Metallic"].default_value = 0.0
    node_bsdf.inputs["Roughness"].default_value = 0.45
    if "Specular" in node_bsdf.inputs:
        node_bsdf.inputs["Specular"].default_value = 0.35

    links.new(node_tex_coord.outputs["Generated"], node_noise.inputs["Vector"])
    links.new(node_noise.outputs["Fac"], node_bump.inputs["Height"])
    links.new(node_bump.outputs["Normal"], node_bsdf.inputs["Normal"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    return mat


# ----- Teal green (for pyramid mobile) -----
# Flat teal/lake-green #07BA8C (sRGB 7,186,140). Linear-sRGB equivalents
# computed via the standard sRGB EOTF so the rendered color matches the hex.
# Function name retained to minimize diff downstream.
def create_metallic_silver_material():
    mat = bpy.data.materials.new(name="Teal07BA8C")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_noise = nodes.new(type="ShaderNodeTexNoise")
    node_bump = nodes.new(type="ShaderNodeBump")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    node_noise.inputs["Scale"].default_value = 18.0
    node_noise.inputs["Detail"].default_value = 6.0
    node_bump.inputs["Strength"].default_value = 0.04

    # #07BA8C sRGB → linear: (0.0021, 0.4936, 0.2603)
    node_bsdf.inputs["Base Color"].default_value = (0.0021, 0.4936, 0.2603, 1.0)
    if "Metallic" in node_bsdf.inputs:
        node_bsdf.inputs["Metallic"].default_value = 0.0
    node_bsdf.inputs["Roughness"].default_value = 0.45
    if "Specular" in node_bsdf.inputs:
        node_bsdf.inputs["Specular"].default_value = 0.35

    links.new(node_tex_coord.outputs["Generated"], node_noise.inputs["Vector"])
    links.new(node_noise.outputs["Fac"], node_bump.inputs["Height"])
    links.new(node_bump.outputs["Normal"], node_bsdf.inputs["Normal"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    return mat


# ----- Procedural sea+sky world (replaces HDRI) -----
# Drives a gradient on the world background using the view-direction Z so
# rays pointing below the horizon read as ocean blue and rays pointing above
# read as sky. Three-stop ColorRamp:
#   Z=-1 (downward / ocean depths) → deep navy
#   Z= 0 (horizon)                  → mid teal-blue
#   Z=+1 (zenith)                   → light sky blue
# `hdri_path` and `rotation` are kept in the signature for caller compatibility
# but are unused.
def setup_hdri_world(hdri_path=None, rotation=0.0, strength=1.0):
    world = bpy.context.scene.world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    node_geom    = nodes.new(type="ShaderNodeNewGeometry")   # gives world-space view ray Normal
    node_sepxyz  = nodes.new(type="ShaderNodeSeparateXYZ")
    node_maprange = nodes.new(type="ShaderNodeMapRange")     # remap Z from [-1,1] to [0,1]
    node_ramp    = nodes.new(type="ShaderNodeValToRGB")
    node_background = nodes.new(type="ShaderNodeBackground")
    node_output  = nodes.new(type="ShaderNodeOutputWorld")

    node_maprange.inputs["From Min"].default_value = -1.0
    node_maprange.inputs["From Max"].default_value =  1.0
    node_maprange.inputs["To Min"].default_value   =  0.0
    node_maprange.inputs["To Max"].default_value   =  1.0
    node_maprange.clamp = True

    ramp = node_ramp.color_ramp
    # Start with two default stops then add a middle one (Blender API quirk).
    ramp.elements[0].position = 0.0
    ramp.elements[0].color    = (0.005, 0.020, 0.060, 1.0)   # deep navy / sea depth
    ramp.elements[1].position = 1.0
    ramp.elements[1].color    = (0.18, 0.42, 0.72, 1.0)      # bright sky blue
    mid = ramp.elements.new(position=0.50)                   # horizon
    mid.color = (0.05, 0.28, 0.45, 1.0)                      # mid teal-blue ocean+horizon
    # Sharper sea/horizon transition just below mid for crisper horizon line
    sea_edge = ramp.elements.new(position=0.48)
    sea_edge.color = (0.02, 0.12, 0.30, 1.0)                 # ocean surface

    node_background.inputs["Strength"].default_value = strength

    links.new(node_geom.outputs["Normal"], node_sepxyz.inputs["Vector"])
    links.new(node_sepxyz.outputs["Z"], node_maprange.inputs["Value"])
    links.new(node_maprange.outputs["Result"], node_ramp.inputs["Fac"])
    links.new(node_ramp.outputs["Color"], node_background.inputs["Color"])
    links.new(node_background.outputs["Background"], node_output.inputs["Surface"])

    # Procedural background alone doesn't light the scene strongly enough.
    # Add a sun lamp to give crisp shadows from the upper-right (matches the
    # sea+sky compositing).
    bpy.ops.object.light_add(type="SUN", location=(2.0, -1.5, 4.0))
    sun = bpy.context.active_object
    sun.data.energy = 4.0
    sun.data.angle = math.radians(2.0)
    sun.rotation_euler = (math.radians(45), math.radians(20), math.radians(30))


# ----- Outdoor sand ground (replaces grass) -----
def create_outdoor_sand_scene():
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
    floor = bpy.context.active_object
    floor.name = "SandGround"

    subdivision = floor.modifiers.new(name="Subdivision", type="SUBSURF")
    subdivision.subdivision_type = "SIMPLE"
    subdivision.levels = 4
    subdivision.render_levels = 5
    floor.cycles.use_adaptive_subdivision = True
    floor.cycles.dicing_rate = 1.0

    sand_mat = create_sand_material("SandMaterial")
    floor.data.materials.append(sand_mat)
    bpy.ops.object.shade_smooth()


# ----- GPU enable (reuse from dog_sphere) -----
def try_enable_cycles_gpu():
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen_backend = None
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            devices = getattr(prefs, "devices", [])
            gpu_devices = [dev for dev in devices if getattr(dev, "type", "") in {"CUDA", "OPTIX", "HIP", "ONEAPI", "METAL"}]
            if gpu_devices:
                for dev in devices:
                    dev.use = getattr(dev, "type", "") != "CPU"
                bpy.context.scene.cycles.device = "GPU"
                chosen_backend = backend
                break
        except Exception as exc:
            print(f"⚠️ GPU backend {backend} unavailable: {exc}")
    if chosen_backend is None:
        bpy.context.scene.cycles.device = "CPU"
        print("⚠️ Falling back to CPU rendering")
    else:
        print(f"✅ Using Cycles GPU backend: {chosen_backend}")
    return chosen_backend


# ----- Paired-counterfactual sampler (verbatim from dog_sphere) -----
class PairedCounterfactualSystem:
    def __init__(
        self,
        x_range,
        y_range,
        fixed_distance=1.6,
        floor_surface_z=-1.0,
        num_scenes=50,
        scene_start=0,
        seed=42,
    ):
        self.x_range = x_range
        self.y_range = y_range
        self.fixed_distance = fixed_distance
        self.floor_surface_z = floor_surface_z
        self.num_scenes = num_scenes
        self.scene_start = scene_start
        self.seed = seed
        np.random.seed(seed)

        self.safe_margin = 0.1
        self.safe_x_range = (x_range[0] + self.safe_margin, x_range[1] - self.safe_margin)
        self.safe_y_range = (y_range[0] + self.safe_margin, y_range[1] - self.safe_margin)
        self.anchor_x_range = (
            self.safe_x_range[0] + self.fixed_distance,
            self.safe_x_range[1] - self.fixed_distance,
        )
        self.anchor_y_range = (
            self.safe_y_range[0] + self.fixed_distance,
            self.safe_y_range[1] - self.fixed_distance,
        )

    def sample_anchor(self, scene_id):
        rng = random.Random(self.seed + scene_id)
        return (
            rng.uniform(self.anchor_x_range[0], self.anchor_x_range[1]),
            rng.uniform(self.anchor_y_range[0], self.anchor_y_range[1]),
        )

    def generate_scene_variants(self):
        rows = []
        for local_scene_idx in range(self.num_scenes):
            scene_id = self.scene_start + local_scene_idx
            anchor_x, anchor_y = self.sample_anchor(scene_id)
            anchor = (anchor_x, anchor_y, self.floor_surface_z)
            variants = {
                "left":   (anchor_x - self.fixed_distance, anchor_y, self.floor_surface_z),
                "right":  (anchor_x + self.fixed_distance, anchor_y, self.floor_surface_z),
                "front":  (anchor_x, anchor_y - self.fixed_distance, self.floor_surface_z),
                "behind": (anchor_x, anchor_y + self.fixed_distance, self.floor_surface_z),
            }
            for variant_idx, answer in enumerate(RELATION_ORDER):
                mobile_pos = variants[answer]
                relation_type = "left_right" if answer in {"left", "right"} else "front_behind"
                depth_diff = anchor_y - mobile_pos[1] if answer in {"front", "behind"} else ""
                rows.append(
                    {
                        "scene_id": scene_id,
                        "variant_idx": variant_idx,
                        "answer": answer,
                        "relation_type": relation_type,
                        "distance": self.fixed_distance,
                        "anchor_position": anchor,        # torus position
                        "mobile_position": mobile_pos,    # pyramid position
                        "anchor_x": anchor_x,
                        "anchor_y": anchor_y,
                        "depth_diff": depth_diff,
                        "id": f"scene{scene_id:03d}_{answer}_d{self.fixed_distance:.1f}",
                    }
                )
        return rows


def place_objects_at_positions(
    mobile_pos, anchor_pos, torus_radius, torus_minor_radius,
    pyramid_radius, pyramid_height, wood_mat, silver_mat,
):
    """Build the scene: a brown wood TORUS at anchor_pos, a silver metallic
    4-sided PYRAMID (Blender cone with 4 vertices) at mobile_pos. Fresh objects
    each call so the previous variant doesn't leak in."""
    objects_to_remove = []
    for obj in bpy.data.objects:
        if obj.name in {"WoodTorus", "SilverPyramid"}:
            objects_to_remove.append(obj)
    for obj in objects_to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)

    # ---- Torus anchor: lay it flat on the ground ----
    torus_center_z = anchor_pos[2] + torus_minor_radius   # so torus sits on floor
    bpy.ops.mesh.primitive_torus_add(
        major_radius=torus_radius,
        minor_radius=torus_minor_radius,
        major_segments=48,
        minor_segments=24,
        location=(anchor_pos[0], anchor_pos[1], torus_center_z),
    )
    torus = bpy.context.active_object
    torus.name = "WoodTorus"
    for poly in torus.data.polygons:
        poly.use_smooth = True
    torus.data.materials.append(wood_mat)

    # ---- Pyramid mobile: 4-sided cone, base on the ground ----
    pyramid_center_z = mobile_pos[2] + pyramid_height / 2
    bpy.ops.mesh.primitive_cone_add(
        vertices=4,
        radius1=pyramid_radius,
        radius2=0.0,
        depth=pyramid_height,
        location=(mobile_pos[0], mobile_pos[1], pyramid_center_z),
    )
    pyramid = bpy.context.active_object
    pyramid.name = "SilverPyramid"
    # 4-sided pyramid keeps flat shading by default — leave as is for crisp facets
    pyramid.data.materials.append(silver_mat)


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, default="", help="output root")
    parser.add_argument("--hdri", type=str, default=str(ASSETS_DIR / "delta_2_4k.exr"),
                        help="HDRI EXR path for outdoor world lighting")
    parser.add_argument("--resolution", type=int, default=336)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--torus_radius", type=float, default=0.35,
                        help="torus major radius (overall ring size)")
    parser.add_argument("--torus_minor_radius", type=float, default=0.10,
                        help="torus minor radius (tube thickness)")
    parser.add_argument("--pyramid_radius", type=float, default=0.30,
                        help="pyramid base half-width")
    parser.add_argument("--pyramid_height", type=float, default=0.60,
                        help="pyramid height (apex above base)")
    parser.add_argument("--num_scenes", type=int, default=50)
    parser.add_argument("--scene_start", type=int, default=0)
    parser.add_argument("--fixed_distance", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_mode", action="store_true")
    return parser.parse_args(argv)


def setup_scene(args):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material)

    # Always outdoor (sand ground + HDRI world)
    create_outdoor_sand_scene()
    setup_hdri_world(Path(args.hdri), rotation=math.radians(60), strength=1.4)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 28
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = (0, -3.8, 2.2)
    floor_surface_z = -1.0
    scene_center = mathutils.Vector((0, 0, floor_surface_z + 0.3))
    cam_pos = mathutils.Vector(cam.location)
    direction = scene_center - cam_pos
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    try_enable_cycles_gpu()

    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    scene.view_settings.view_transform = "Filmic"
    # Scene is now lit by a sun lamp + procedural sea/sky (no HDRI). The
    # earlier -0.5 stop trimmed HDRI overbrights — no longer needed.
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.1

    wood_mat = create_wood_brown_material()
    silver_mat = create_metallic_silver_material()
    return scene, wood_mat, silver_mat


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    if args.outdir:
        out_dir = Path(args.outdir).resolve()
    else:
        out_dir = REPO_ROOT / "output" / "pyramid_torus_outdoor_paired"
    if args.test_mode:
        args.num_scenes = min(args.num_scenes, 2)
        args.samples = min(args.samples, 16)

    img_dir = out_dir / "images"
    csv_path = out_dir / "track_info.csv"
    img_dir.mkdir(parents=True, exist_ok=True)

    print("🎯 Pyramid–torus OUTDOOR paired counterfactual generation")
    print(f"  out_dir       : {out_dir}")
    print(f"  num_scenes    : {args.num_scenes}")
    print(f"  scene_start   : {args.scene_start}")
    print(f"  fixed_dist    : {args.fixed_distance}")
    print(f"  samples       : {args.samples}")
    print(f"  resolution    : {args.resolution}")
    print(f"  torus radius  : major={args.torus_radius}, minor={args.torus_minor_radius}")
    print(f"  pyramid       : radius={args.pyramid_radius}, height={args.pyramid_height}")

    scene, wood_mat, silver_mat = setup_scene(args)
    sample_system = PairedCounterfactualSystem(
        x_range=(-1.5, 1.5),
        y_range=(-1.5, 1.5),
        fixed_distance=args.fixed_distance,
        floor_surface_z=-1.0,
        num_scenes=args.num_scenes,
        scene_start=args.scene_start,
        seed=args.seed,
    )
    rows = sample_system.generate_scene_variants()

    records = []
    for idx, sample in enumerate(rows):
        print(
            f"render {idx + 1:3d}/{len(rows)} | scene {sample['scene_id']:03d} | {sample['answer']:>6s} | "
            f"pyramid({sample['mobile_position'][0]:+.2f},{sample['mobile_position'][1]:+.2f}) "
            f"torus({sample['anchor_position'][0]:+.2f},{sample['anchor_position'][1]:+.2f})"
        )
        place_objects_at_positions(
            sample["mobile_position"],
            sample["anchor_position"],
            args.torus_radius,
            args.torus_minor_radius,
            args.pyramid_radius,
            args.pyramid_height,
            wood_mat,
            silver_mat,
        )

        img_name = f"paired_{idx:06d}_{sample['id']}.png"
        img_path = img_dir / img_name
        scene.render.filepath = str(img_path)
        bpy.ops.render.render(write_still=True)

        records.append(
            {
                "img_id": img_name,
                "frame_idx": idx,
                "scene_id": sample["scene_id"],
                "variant_idx": sample["variant_idx"],
                "x_S": sample["mobile_position"][0],
                "y_S": sample["mobile_position"][1],
                "x_A": sample["anchor_position"][0],
                "y_A": sample["anchor_position"][1],
                "anchor_x": sample["anchor_x"],
                "anchor_y": sample["anchor_y"],
                "answer": sample["answer"],
                "question": QUESTION,
                "relation_type": sample["relation_type"],
                "distance": sample["distance"],
                "depth_diff": sample["depth_diff"],
                "paired_group": f"scene_{sample['scene_id']:03d}",
            }
        )

    fieldnames = [
        "img_id",
        "frame_idx",
        "scene_id",
        "variant_idx",
        "x_S",
        "y_S",
        "x_A",
        "y_A",
        "anchor_x",
        "anchor_y",
        "answer",
        "question",
        "relation_type",
        "distance",
        "depth_diff",
        "paired_group",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    print("\n" + "=" * 60)
    print("✅ Pyramid–torus outdoor paired counterfactual generation complete")
    print(f"  rendered images : {len(records)}")
    print(f"  output dir      : {out_dir}")
    print(f"  csv             : {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
