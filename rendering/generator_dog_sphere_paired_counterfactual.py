#!/usr/bin/env python3
"""Paired counterfactual generator for dog-sphere synthetic datasets.

Adapted from the local generators under ``data/generator_dog_sphere_raw.py`` and
``data/generator_dog_sphere_outdoor.py``.

This script renders paired scene groups where camera, object identity,
background style, and lighting remain fixed per scene, while the sphere moves to
produce four relation variants:

- left
- right
- front
- behind

Use ``--outdoor`` to enable the outdoor scene setup inherited from the original
outdoor generator.
"""

from __future__ import annotations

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
QUESTION = "What is the spatial relationship between the red metallic sphere and the dog?"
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


def fix_texture_paths(material):
    if not material.use_nodes:
        return
    textures_dir = ASSETS_DIR / "rocky_terrain_02_4k.blend" / "textures"
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image:
            old_path = node.image.filepath
            abs_old = bpy.path.abspath(old_path) if old_path else ""
            if old_path and not os.path.exists(abs_old):
                texture_name = os.path.basename(old_path)
                new_path = textures_dir / texture_name
                if new_path.exists():
                    node.image.filepath = str(new_path)


def load_blenderkit_ground_material():
    material_file = ASSETS_DIR / "rocky_terrain_02_4k.blend" / "rocky_terrain_02_4k.blend"
    if not material_file.exists():
        return None
    try:
        with bpy.data.libraries.load(str(material_file), link=False) as (data_from, data_to):
            if not data_from.materials:
                return None
            ground_keywords = ["grass", "terrain", "ground", "rocky", "dirt", "soil"]
            chosen = None
            for mat in data_from.materials:
                if any(keyword in mat.lower() for keyword in ground_keywords):
                    chosen = mat
                    break
            if chosen is None:
                chosen = data_from.materials[0]
            data_to.materials = [chosen]
        if data_to.materials and data_to.materials[0] is not None:
            mat = data_to.materials[0]
            fix_texture_paths(mat)
            return mat
    except Exception as exc:
        print(f"⚠️ Failed to load ground material library: {exc}")
    return None


def create_grass_material(name):
    imported = load_blenderkit_ground_material()
    if imported is not None:
        imported.name = name
        return imported

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    mat.cycles.displacement_method = "BOTH"
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_mapping = nodes.new(type="ShaderNodeMapping")
    node_noise_color1 = nodes.new(type="ShaderNodeTexNoise")
    node_noise_color2 = nodes.new(type="ShaderNodeTexNoise")
    node_voronoi = nodes.new(type="ShaderNodeTexVoronoi")
    node_musgrave = nodes.new(type="ShaderNodeTexNoise")
    node_wave = nodes.new(type="ShaderNodeTexWave")
    node_colorramp1 = nodes.new(type="ShaderNodeValToRGB")
    node_colorramp2 = nodes.new(type="ShaderNodeValToRGB")
    node_mix_color1 = nodes.new(type="ShaderNodeMixRGB")
    node_mix_color2 = nodes.new(type="ShaderNodeMixRGB")
    node_mix_bump = nodes.new(type="ShaderNodeMath")
    node_bump = nodes.new(type="ShaderNodeBump")
    node_displacement = nodes.new(type="ShaderNodeDisplacement")
    node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    node_output = nodes.new(type="ShaderNodeOutputMaterial")

    node_noise_color1.inputs["Scale"].default_value = 30.0
    node_noise_color1.inputs["Detail"].default_value = 8.0
    node_noise_color1.inputs["Roughness"].default_value = 0.8
    node_noise_color2.inputs["Scale"].default_value = 80.0
    node_noise_color2.inputs["Detail"].default_value = 12.0
    node_noise_color2.inputs["Roughness"].default_value = 0.6
    node_voronoi.inputs["Scale"].default_value = 150.0
    node_voronoi.feature = "F1"
    node_voronoi.distance = "EUCLIDEAN"
    node_musgrave.inputs["Scale"].default_value = 15.0
    node_musgrave.inputs["Detail"].default_value = 4.0
    node_musgrave.inputs["Roughness"].default_value = 0.7
    node_musgrave.inputs["Distortion"].default_value = 0.5
    node_wave.wave_type = "BANDS"
    node_wave.inputs["Scale"].default_value = 200.0
    node_wave.inputs["Distortion"].default_value = 5.0
    node_wave.inputs["Detail"].default_value = 4.0

    ramp1 = node_colorramp1.color_ramp
    ramp1.elements[0].position = 0.0
    ramp1.elements[0].color = (0.03, 0.08, 0.01, 1)
    ramp1.elements.new(0.3)
    ramp1.elements[1].color = (0.05, 0.12, 0.02, 1)
    ramp1.elements.new(0.7)
    ramp1.elements[2].color = (0.08, 0.20, 0.04, 1)
    ramp1.elements[3].position = 1.0
    ramp1.elements[3].color = (0.12, 0.28, 0.06, 1)

    ramp2 = node_colorramp2.color_ramp
    ramp2.elements[0].color = (0.10, 0.25, 0.05, 1)
    ramp2.elements[1].color = (0.18, 0.35, 0.08, 1)

    node_mix_color1.blend_type = "MIX"
    node_mix_color1.inputs["Fac"].default_value = 0.4
    node_mix_color2.blend_type = "OVERLAY"
    node_mix_color2.inputs["Fac"].default_value = 0.3
    node_mix_bump.operation = "ADD"
    node_bump.inputs["Strength"].default_value = 0.15
    node_bump.inputs["Distance"].default_value = 0.05
    node_displacement.inputs["Height"].default_value = 0.02
    node_displacement.inputs["Midlevel"].default_value = 0.5
    node_bsdf.inputs["Roughness"].default_value = 0.85
    if "Sheen Weight" in node_bsdf.inputs:
        node_bsdf.inputs["Sheen Weight"].default_value = 0.3
    elif "Sheen" in node_bsdf.inputs:
        node_bsdf.inputs["Sheen"].default_value = 0.3
    if "IOR" in node_bsdf.inputs:
        node_bsdf.inputs["IOR"].default_value = 1.35

    links.new(node_tex_coord.outputs["Generated"], node_mapping.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_noise_color1.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_noise_color2.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_voronoi.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_musgrave.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_wave.inputs["Vector"])
    links.new(node_noise_color1.outputs["Fac"], node_colorramp1.inputs["Fac"])
    links.new(node_noise_color2.outputs["Fac"], node_colorramp2.inputs["Fac"])
    links.new(node_colorramp1.outputs["Color"], node_mix_color1.inputs["Color1"])
    links.new(node_colorramp2.outputs["Color"], node_mix_color1.inputs["Color2"])
    links.new(node_voronoi.outputs["Distance"], node_mix_color1.inputs["Fac"])
    links.new(node_mix_color1.outputs["Color"], node_mix_color2.inputs["Color1"])
    links.new(node_colorramp2.outputs["Color"], node_mix_color2.inputs["Color2"])
    links.new(node_wave.outputs["Fac"], node_mix_color2.inputs["Fac"])
    links.new(node_mix_color2.outputs["Color"], node_bsdf.inputs["Base Color"])
    links.new(node_wave.outputs["Fac"], node_mix_bump.inputs[0])
    links.new(node_voronoi.outputs["Distance"], node_mix_bump.inputs[1])
    links.new(node_mix_bump.outputs["Value"], node_bump.inputs["Height"])
    links.new(node_bump.outputs["Normal"], node_bsdf.inputs["Normal"])
    links.new(node_musgrave.outputs["Fac"], node_displacement.inputs["Height"])
    links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])
    links.new(node_displacement.outputs["Displacement"], node_output.inputs["Displacement"])
    return mat


def setup_hdri_world(hdri_path, rotation=0.0, strength=1.0):
    world = bpy.context.scene.world
    world.use_nodes = True
    nodes = world.node_tree.nodes
    links = world.node_tree.links
    nodes.clear()

    node_tex_coord = nodes.new(type="ShaderNodeTexCoord")
    node_mapping = nodes.new(type="ShaderNodeMapping")
    node_env_texture = nodes.new(type="ShaderNodeTexEnvironment")
    node_background = nodes.new(type="ShaderNodeBackground")
    node_output = nodes.new(type="ShaderNodeOutputWorld")

    if not hdri_path.exists():
        raise FileNotFoundError(f"HDRI file not found: {hdri_path}")
    node_env_texture.image = bpy.data.images.load(str(hdri_path))
    node_mapping.inputs["Rotation"].default_value[2] = rotation
    node_background.inputs["Strength"].default_value = strength

    links.new(node_tex_coord.outputs["Generated"], node_mapping.inputs["Vector"])
    links.new(node_mapping.outputs["Vector"], node_env_texture.inputs["Vector"])
    links.new(node_env_texture.outputs["Color"], node_background.inputs["Color"])
    links.new(node_background.outputs["Background"], node_output.inputs["Surface"])


def create_outdoor_scene():
    bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
    floor = bpy.context.active_object
    floor.name = "GrassGround"

    subdivision = floor.modifiers.new(name="Subdivision", type="SUBSURF")
    subdivision.subdivision_type = "SIMPLE"
    subdivision.levels = 4
    subdivision.render_levels = 5
    floor.cycles.use_adaptive_subdivision = True
    floor.cycles.dicing_rate = 1.0

    ground_mat = create_grass_material("GrassMaterial")
    floor.data.materials.append(ground_mat)
    bpy.ops.object.shade_smooth()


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
                "left": (anchor_x - self.fixed_distance, anchor_y, self.floor_surface_z),
                "right": (anchor_x + self.fixed_distance, anchor_y, self.floor_surface_z),
                "front": (anchor_x, anchor_y - self.fixed_distance, self.floor_surface_z),
                "behind": (anchor_x, anchor_y + self.fixed_distance, self.floor_surface_z),
            }
            for variant_idx, answer in enumerate(RELATION_ORDER):
                sphere = variants[answer]
                relation_type = "left_right" if answer in {"left", "right"} else "front_behind"
                depth_diff = anchor_y - sphere[1] if answer in {"front", "behind"} else ""
                rows.append(
                    {
                        "scene_id": scene_id,
                        "variant_idx": variant_idx,
                        "answer": answer,
                        "relation_type": relation_type,
                        "distance": self.fixed_distance,
                        "cube_position": anchor,
                        "sphere_position": sphere,
                        "anchor_x": anchor_x,
                        "anchor_y": anchor_y,
                        "depth_diff": depth_diff,
                        "id": f"scene{scene_id:03d}_{answer}_d{self.fixed_distance:.1f}",
                    }
                )
        return rows


def import_doge_model():
    model_path = ASSETS_DIR / "Doge.glb"
    if not model_path.exists():
        raise FileNotFoundError(f"Doge.glb not found: {model_path}")

    bpy.ops.import_scene.gltf(filepath=str(model_path))
    imported_objects = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not imported_objects:
        raise RuntimeError("No mesh imported from Doge.glb")

    if len(imported_objects) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in imported_objects:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = imported_objects[0]
        bpy.ops.object.join()

    doge = bpy.context.active_object
    doge.name = "DogeModel"
    bpy.context.view_layer.objects.active = doge
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bbox_corners = [mathutils.Vector(corner) for corner in doge.bound_box]
    size = max(max(v) - min(v) for v in zip(*bbox_corners))
    scale_factor = 2.0 / size
    doge.scale = (scale_factor, scale_factor, scale_factor)
    bpy.ops.object.transform_apply(scale=True)
    return doge


def place_objects_at_positions(sphere_pos, cube_pos, cube_size, sphere_radius, doge_model, red_mat):
    objects_to_remove = []
    for obj in bpy.data.objects:
        if obj.name in ["Doge", "MetallicRedSphere"]:
            objects_to_remove.append(obj)
    for obj in objects_to_remove:
        bpy.data.objects.remove(obj, do_unlink=True)

    doge = doge_model.copy()
    doge.data = doge_model.data.copy()
    doge.name = "Doge"
    bpy.context.collection.objects.link(doge)
    doge.hide_set(False)
    doge.hide_render = False
    doge.hide_viewport = False
    cube_z = sphere_pos[2] + cube_size / 2
    doge.location = (cube_pos[0], cube_pos[1], cube_z)
    doge.rotation_euler = (0, 0, math.radians(180))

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


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=str, default="", help="output root")
    parser.add_argument("--outdoor", action="store_true", help="use outdoor scene setup")
    parser.add_argument("--hdri", type=str, default=str(ASSETS_DIR / "delta_2_4k.exr"), help="HDRI path")
    parser.add_argument("--resolution", type=int, default=336)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--cube_size", type=float, default=0.6)
    parser.add_argument("--sphere_radius", type=float, default=0.3)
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

    if args.outdoor:
        create_outdoor_scene()
        setup_hdri_world(Path(args.hdri), rotation=math.radians(45), strength=1.5)
    else:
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

    if not args.outdoor:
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

    if not args.outdoor:
        world = scene.world
        world.use_nodes = True
        bg_node = world.node_tree.nodes["Background"]
        bg_node.inputs["Color"].default_value = (0.75, 0.75, 0.75, 1.0)
        bg_node.inputs["Strength"].default_value = 0.3

    scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.5
    scene.view_settings.gamma = 1.1

    red_mat = create_metallic_red_material()
    doge_model = import_doge_model()
    doge_model.hide_viewport = True
    doge_model.hide_render = True
    return scene, doge_model, red_mat


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    if args.outdir:
        out_dir = Path(args.outdir).resolve()
    else:
        default_name = "dog_sphere_outdoor_paired_v1" if args.outdoor else "dog_sphere_raw_paired_v1"
        out_dir = REPO_ROOT / "output" / default_name
    if args.test_mode:
        args.num_scenes = min(args.num_scenes, 2)
        args.samples = min(args.samples, 16)

    img_dir = out_dir / "images"
    csv_path = out_dir / "track_info.csv"
    img_dir.mkdir(parents=True, exist_ok=True)

    print("🎯 Dog-sphere paired counterfactual generation")
    print(f"  out_dir      : {out_dir}")
    print(f"  outdoor      : {args.outdoor}")
    print(f"  num_scenes   : {args.num_scenes}")
    print(f"  scene_start  : {args.scene_start}")
    print(f"  fixed_dist   : {args.fixed_distance}")
    print(f"  samples      : {args.samples}")

    scene, doge_model, red_mat = setup_scene(args)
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
            f"sphere({sample['sphere_position'][0]:+.2f},{sample['sphere_position'][1]:+.2f}) "
            f"dog({sample['cube_position'][0]:+.2f},{sample['cube_position'][1]:+.2f})"
        )
        place_objects_at_positions(
            sample["sphere_position"],
            sample["cube_position"],
            args.cube_size,
            args.sphere_radius,
            doge_model,
            red_mat,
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
    print("✅ Dog-sphere paired counterfactual generation complete")
    print(f"  rendered images : {len(records)}")
    print(f"  output dir      : {out_dir}")
    print(f"  csv             : {csv_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
