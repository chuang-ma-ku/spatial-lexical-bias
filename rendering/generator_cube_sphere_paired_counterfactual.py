#!/usr/bin/env python3
"""Paired counterfactual generator for the cube-sphere synthetic dataset.

This script is adapted from the original local Blender generator under
``data/generator_cube_sphere_raw.py``. The key change is sampling by scene and
rendering four counterfactual variants per scene:

- left
- right
- front
- behind

Within each scene, camera, lighting, material, anchor-object identity, and
background stay fixed. Only the sphere position changes.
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
DEFAULT_OUTDIR = REPO_ROOT / "output" / "cube_sphere_raw_paired"

QUESTION = "What is the spatial relationship between the red metallic sphere and the blue metallic cube?"
RELATION_ORDER = ("left", "right", "front", "behind")


def create_checkered_material(name, color1, color2, scale):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_mapping = nodes.new(type="ShaderNodeMapping")
    node_tex_checker = nodes.new(type="ShaderNodeTexChecker")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    node_mapping.inputs[3].default_value = (scale, scale, scale)
    node_tex_checker.inputs[1].default_value = color1
    node_tex_checker.inputs[2].default_value = color2
    node_bsdf.inputs["Roughness"].default_value = 0.8

    links.new(node_tex_coord.outputs["UV"], node_mapping.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_tex_checker.inputs["Vector"])
    links.new(node_tex_checker.outputs["Color"], node_bsdf.inputs["Base Color"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    return mat


def create_simple_material(name, color):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    node_principled = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")
    mat.node_tree.links.new(node_principled.outputs["BSDF"], node_output.inputs["Surface"])
    node_principled.inputs["Base Color"].default_value = color
    node_principled.inputs["Roughness"].default_value = 0.9
    return mat


def create_room():
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
    floor = bpy.context.active_object
    floor.name = "Floor"

    wall_locations = [(0, -8, 4), (8, 0, 4), (-8, 0, 4)]
    for i, loc in enumerate(wall_locations):
        bpy.ops.mesh.primitive_plane_add(size=16, location=loc)
        wall = bpy.context.active_object
        wall.name = f"Wall_{i + 1}"
        if i == 0:
            wall.rotation_euler[0] = math.radians(90)
        else:
            wall.rotation_euler[1] = math.radians(90)

    floor_mat = create_checkered_material(
        "FloorMaterial",
        (0.3, 0.3, 0.3, 1),
        (0.7, 0.7, 0.7, 1),
        8,
    )
    wall_mat = create_simple_material("WallMaterial", (0.85, 0.85, 0.85, 1))

    floor.data.materials.append(floor_mat)
    for obj in bpy.data.objects:
        if obj.name.startswith("Wall"):
            obj.data.materials.append(wall_mat)


def create_metallic_blue_material():
    mat = bpy.data.materials.new(name="MetallicBlue")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_mapping = nodes.new(type="ShaderNodeMapping")
    node_noise_texture = nodes.new(type="ShaderNodeTexNoise")
    node_bump = nodes.new(type="ShaderNodeBump")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    node_noise_texture.inputs["Scale"].default_value = 10.0
    node_noise_texture.inputs["Detail"].default_value = 12.0
    node_bump.inputs["Strength"].default_value = 0.15

    node_bsdf.inputs["Base Color"].default_value = (0.05, 0.3, 0.95, 1)
    node_bsdf.inputs["Metallic"].default_value = 1.0
    node_bsdf.inputs["Roughness"].default_value = 0.1
    if "Specular" in node_bsdf.inputs:
        node_bsdf.inputs["Specular"].default_value = 1.0
    elif "Specular IOR" in node_bsdf.inputs:
        node_bsdf.inputs["Specular IOR"].default_value = 2.0

    links.new(node_tex_coord.outputs["Generated"], node_mapping.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_noise_texture.inputs["Vector"])
    links.new(node_noise_texture.outputs["Fac"], node_bump.inputs["Height"])
    links.new(node_bump.outputs["Normal"], node_bsdf.inputs["Normal"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    return mat


def create_metallic_red_material():
    mat = bpy.data.materials.new(name="MetallicRed")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_mapping = nodes.new(type="ShaderNodeMapping")
    node_noise_texture = nodes.new(type="ShaderNodeTexNoise")
    node_bump = nodes.new(type="ShaderNodeBump")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    node_noise_texture.inputs["Scale"].default_value = 10.0
    node_noise_texture.inputs["Detail"].default_value = 12.0
    node_bump.inputs["Strength"].default_value = 0.08

    node_bsdf.inputs["Base Color"].default_value = (0.95, 0.05, 0.05, 1)
    node_bsdf.inputs["Metallic"].default_value = 1.0
    node_bsdf.inputs["Roughness"].default_value = 0.08
    if "Specular" in node_bsdf.inputs:
        node_bsdf.inputs["Specular"].default_value = 1.0
    elif "Specular IOR" in node_bsdf.inputs:
        node_bsdf.inputs["Specular IOR"].default_value = 2.5

    links.new(node_tex_coord.outputs["Generated"], node_mapping.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_noise_texture.inputs["Vector"])
    links.new(node_noise_texture.outputs["Fac"], node_bump.inputs["Height"])
    links.new(node_bump.outputs["Normal"], node_bsdf.inputs["Normal"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    return mat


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

        print("\n🎲 Paired counterfactual sampling system")
        print(f"  num_scenes     : {num_scenes}")
        print(f"  fixed_distance : {fixed_distance}")
        print(f"  anchor_x_range : {self.anchor_x_range}")
        print(f"  anchor_y_range : {self.anchor_y_range}")

    def sample_anchor(self, scene_id):
        rng = random.Random(self.seed + scene_id)
        return (
            rng.uniform(self.anchor_x_range[0], self.anchor_x_range[1]),
            rng.uniform(self.anchor_y_range[0], self.anchor_y_range[1]),
        )

    def generate_scene_variants(self):
        records = []
        for local_scene_idx in range(self.num_scenes):
            scene_id = self.scene_start + local_scene_idx
            anchor_x, anchor_y = self.sample_anchor(scene_id)
            anchor_pos = (anchor_x, anchor_y, self.floor_surface_z)
            variants = {
                "left": (anchor_x - self.fixed_distance, anchor_y, self.floor_surface_z),
                "right": (anchor_x + self.fixed_distance, anchor_y, self.floor_surface_z),
                "front": (anchor_x, anchor_y - self.fixed_distance, self.floor_surface_z),
                "behind": (anchor_x, anchor_y + self.fixed_distance, self.floor_surface_z),
            }
            for variant_idx, answer in enumerate(RELATION_ORDER):
                sphere_pos = variants[answer]
                relation_type = "left_right" if answer in {"left", "right"} else "front_behind"
                depth_diff = anchor_y - sphere_pos[1] if answer in {"front", "behind"} else ""
                records.append(
                    {
                        "scene_id": scene_id,
                        "variant_idx": variant_idx,
                        "answer": answer,
                        "relation_type": relation_type,
                        "distance": self.fixed_distance,
                        "cube_position": anchor_pos,
                        "sphere_position": sphere_pos,
                        "anchor_x": anchor_x,
                        "anchor_y": anchor_y,
                        "depth_diff": depth_diff,
                        "id": f"scene{scene_id:03d}_{answer}_d{self.fixed_distance:.1f}",
                    }
                )
        print(f"✅ Generated {len(records)} paired variants from {self.num_scenes} scenes")
        return records


def place_objects_at_positions(sphere_pos, cube_pos, cube_size, sphere_radius, blue_mat, red_mat):
    objects_to_remove = []
    for obj in bpy.data.objects:
        if obj.name in ["BlueCube", "MetallicRedSphere"]:
            objects_to_remove.append(obj)

    for obj in objects_to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)

    cube_z = sphere_pos[2] + cube_size / 2
    cube_position = (cube_pos[0], cube_pos[1], cube_z)

    bpy.ops.mesh.primitive_cube_add(size=cube_size, location=cube_position)
    cube = bpy.context.active_object
    cube.name = "BlueCube"
    cube.data.materials.append(blue_mat)

    sphere_z = sphere_pos[2] + sphere_radius
    sphere_position = (sphere_pos[0], sphere_pos[1], sphere_z)
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=72,
        ring_count=36,
        radius=sphere_radius,
        location=sphere_position,
    )
    sphere = bpy.context.active_object
    sphere.name = "MetallicRedSphere"
    for poly in sphere.data.polygons:
        poly.use_smooth = True
    sphere.data.materials.append(red_mat)


def setup_scene(args):
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material)

    create_room()

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 28
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)

    cam.location = (0, -3.8, 2.2)
    floor_surface_z = -1.0
    cube_z = floor_surface_z + args.cube_size / 2
    scene_center = mathutils.Vector((0, 0, cube_z))
    cam_pos = mathutils.Vector(cam.location)
    direction = scene_center - cam_pos
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam

    bpy.ops.object.light_add(type="SUN", location=(0, 2, 4))
    main_light = bpy.context.active_object
    main_light.data.energy = 3.0
    main_light.data.angle = math.radians(5)
    main_light.rotation_euler = (math.radians(45), math.radians(30), 0)
    main_light.name = "MainSunLight"

    bpy.ops.object.light_add(type="AREA", location=(-4, 0, 2))
    left_light = bpy.context.active_object
    left_light.data.energy = 300
    left_light.data.size = 2
    left_light.name = "LeftFillLight"

    bpy.ops.object.light_add(type="AREA", location=(4, 0, 2))
    right_light = bpy.context.active_object
    right_light.data.energy = 300
    right_light.data.size = 2
    right_light.name = "RightFillLight"

    bpy.ops.object.light_add(type="AREA", location=(0, 0, 5))
    top_light = bpy.context.active_object
    top_light.data.energy = 200
    top_light.data.size = 6
    top_light.name = "TopAmbientLight"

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

    world = scene.world
    world.use_nodes = True
    bg_node = world.node_tree.nodes["Background"]
    bg_node.inputs["Color"].default_value = (0.75, 0.75, 0.75, 1.0)
    bg_node.inputs["Strength"].default_value = 0.3

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.5
    scene.view_settings.gamma = 1.1

    blue_mat = create_metallic_blue_material()
    red_mat = create_metallic_red_material()
    return scene, blue_mat, red_mat


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, default=str(DEFAULT_OUTDIR), help="output root")
    parser.add_argument("--resolution", type=int, default=336, help="image resolution")
    parser.add_argument("--samples", type=int, default=128, help="cycles samples")
    parser.add_argument("--cube_size", type=float, default=0.6, help="cube edge size")
    parser.add_argument("--sphere_radius", type=float, default=0.3, help="sphere radius")
    parser.add_argument("--num_scenes", type=int, default=50, help="number of paired scenes")
    parser.add_argument("--scene_start", type=int, default=0, help="global starting scene id for this shard")
    parser.add_argument("--fixed_distance", type=float, default=1.6, help="sphere-anchor distance")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed")
    parser.add_argument("--test_mode", action="store_true", help="generate a tiny smoke dataset")
    return parser.parse_args(argv)


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    if args.test_mode:
        args.num_scenes = min(args.num_scenes, 2)
        args.samples = min(args.samples, 16)

    out_dir = os.path.abspath(args.outdir)
    img_dir = os.path.join(out_dir, "images")
    csv_path = os.path.join(out_dir, "track_info.csv")
    os.makedirs(img_dir, exist_ok=True)

    print("🎯 Cube-sphere paired counterfactual generation")
    print(f"  out_dir      : {out_dir}")
    print(f"  num_scenes   : {args.num_scenes}")
    print(f"  scene_start  : {args.scene_start}")
    print(f"  fixed_dist   : {args.fixed_distance}")
    print(f"  samples      : {args.samples}")
    print(f"  resolution   : {args.resolution}")

    scene, blue_mat, red_mat = setup_scene(args)

    sample_system = PairedCounterfactualSystem(
        x_range=(-1.5, 1.5),
        y_range=(-1.5, 1.5),
        fixed_distance=args.fixed_distance,
        floor_surface_z=-1.0,
        num_scenes=args.num_scenes,
        scene_start=args.scene_start,
        seed=args.seed,
    )
    all_samples = sample_system.generate_scene_variants()

    records = []
    for idx, sample in enumerate(all_samples):
        print(
            f"render {idx + 1:3d}/{len(all_samples)} | "
            f"scene {sample['scene_id']:03d} | {sample['answer']:>6s} | "
            f"sphere({sample['sphere_position'][0]:+.2f},{sample['sphere_position'][1]:+.2f}) "
            f"cube({sample['cube_position'][0]:+.2f},{sample['cube_position'][1]:+.2f})"
        )
        place_objects_at_positions(
            sample["sphere_position"],
            sample["cube_position"],
            args.cube_size,
            args.sphere_radius,
            blue_mat,
            red_mat,
        )

        img_name = f"paired_{idx:06d}_{sample['id']}.png"
        img_path = os.path.join(img_dir, img_name)
        scene.render.filepath = img_path
        bpy.ops.render.render(write_still=True)

        record = {
            "img_id": img_name,
            "frame_idx": idx,
            "scene_id": sample["scene_id"],
            "variant_idx": sample["variant_idx"],
            "x_S": sample["sphere_position"][0],
            "y_S": sample["sphere_position"][1],
            "x_A": sample["cube_position"][0],
            "y_A": sample["cube_position"][1],
            "anchor_x": sample["anchor_x"],
            "anchor_y": sample["anchor_y"],
            "answer": sample["answer"],
            "question": QUESTION,
            "relation_type": sample["relation_type"],
            "distance": sample["distance"],
            "depth_diff": sample["depth_diff"],
            "paired_group": f"scene_{sample['scene_id']:03d}",
        }
        records.append(record)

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

    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record)

    print("\n" + "=" * 60)
    print("✅ Cube-sphere paired counterfactual generation complete")
    print(f"  rendered images : {len(records)}")
    print(f"  output dir      : {out_dir}")
    print(f"  csv             : {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
