"""Render the 12 views that GeoSAM2 reads, in a background Blender process.

    blender --background --factory-startup --python render_views.py -- mesh.glb views

The camera path, shading and file layout follow the pinned upstream
`geosam2_render.py`, which only runs in Blender 4.0. This script supports
Blender 4.2 and later. It starts at the front of the model, like the examples
that upstream publishes.
"""

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np
import OpenImageIO as oiio

IMAGE_SIZE = 1024
SAMPLES = 64
LENS = 50
SENSOR_WIDTH = 36
FAR = 100
# GeoSAM2 takes any depth from 65500 as the background.
NO_SURFACE = 1e10
AZIMUTHS = [270, 300, 330, 0, 30, 60, 90, 120, 150, 180, 210, 240]
ELEVATIONS = [0, 25, 0, -25]


def load(source):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("The model has no visible mesh")
    for material in bpy.data.materials:
        show_surface(material)
    return meshes


def show_surface(material):
    """Make glass solid, so it can be selected, and leave out relief from textures."""
    if not material.node_tree:
        return
    fixed = {"Normal": None, "Transmission Weight": 0}
    if material.surface_render_method == "BLENDED":
        fixed["Alpha"] = 1
        material.surface_render_method = "DITHERED"
    for node in material.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            for name, value in fixed.items():
                for link in list(node.inputs[name].links):
                    material.node_tree.links.remove(link)
                if value is not None:
                    node.inputs[name].default_value = value


def normalize(meshes):
    """Center the model and scale its longest side to 1."""
    corners = np.array([
        obj.matrix_world @ vertex.co for obj in meshes for vertex in obj.data.vertices
    ])
    low, high = corners.min(axis=0), corners.max(axis=0)
    size = high - low
    scale = 1 / float(size.max())
    offset = -(low + high) / 2 * scale
    root = bpy.data.objects.new("Normalized", None)
    bpy.context.scene.collection.objects.link(root)
    for obj in list(bpy.context.scene.objects):
        if obj.parent is None and obj is not root:
            obj.parent = root
    root.scale = (scale,) * 3
    root.location = offset
    return scale, offset, size * scale


def set_up_render(scene):
    scene.render.engine = next(
        engine for engine in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
        if hasattr(scene, "eevee") and engine_available(scene, engine)
    )
    scene.render.resolution_x = scene.render.resolution_y = IMAGE_SIZE
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    layer = scene.view_layers[0]
    layer.use_pass_z = True
    layer.use_pass_normal = True
    scene.world = city_light()
    data = bpy.data.cameras.new("View")
    data.lens = LENS
    data.sensor_width = SENSOR_WIDTH
    data.clip_end = FAR
    camera = bpy.data.objects.new("View", data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def city_light():
    """The light of upstream's published examples, which Blender includes."""
    world = bpy.data.worlds.new("City")
    if not world.node_tree:
        world.use_nodes = True
    nodes = world.node_tree.nodes
    light = next(
        light for light in bpy.context.preferences.studio_lights
        if light.type == "WORLD" and light.name == "city.exr"
    )
    picture = nodes.new("ShaderNodeTexEnvironment")
    picture.image = bpy.data.images.load(light.path)
    world.node_tree.links.new(picture.outputs["Color"], nodes["Background"].inputs["Color"])
    return world


def engine_available(scene, engine):
    try:
        scene.render.engine = engine
    except TypeError:
        return False
    return True


def place(camera, index, distance):
    azimuth = math.radians(AZIMUTHS[index])
    elevation = math.radians(ELEVATIONS[index % len(ELEVATIONS)])
    location = distance * Vector((
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
    ))
    camera.location = location
    camera.rotation_euler = (-location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    return [list(row) for row in camera.matrix_world]


def render_color(scene, path):
    scene.eevee.taa_render_samples = SAMPLES
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "IMAGE"
    settings.file_format = "WEBP"
    settings.color_mode = "RGBA"
    settings.quality = 100
    bpy.ops.render.render()
    bpy.data.images["Render Result"].save_render(str(path), scene=scene)


def render_surface(scene, depth_path, normal_path):
    # One sample through the center of every pixel. Blender 4.2 mixes the depth
    # of neighboring surfaces if there are more.
    scene.eevee.taa_render_samples = 1
    layers = depth_path.with_name("layers.exr")
    settings = scene.render.image_settings
    if hasattr(settings, "media_type"):
        settings.media_type = "MULTI_LAYER_IMAGE"
    settings.file_format = "OPEN_EXR_MULTILAYER"
    settings.color_depth = "32"
    bpy.ops.render.render()
    bpy.data.images["Render Result"].save_render(str(layers), scene=scene)
    # Blender 5 stores every pass as its own part, and earlier versions one part.
    channels = {}
    for part in range(max(1, oiio.ImageBuf(str(layers)).nsubimages)):
        source = oiio.ImageBuf(str(layers), part, 0)
        pixels = source.get_pixels(oiio.FLOAT)
        channels.update(
            (name.split(".", 1)[1], pixels[..., position])
            for position, name in enumerate(source.spec().channelnames)
        )
    depth = channels["Depth.Z"]
    save_depth(depth_path, np.where(depth < 0.99 * FAR, depth, NO_SURFACE))
    normal = np.dstack([channels[f"Normal.{axis}"] for axis in "XYZ"])
    colors = np.clip(normal / 2 + 0.5, 0, 1)
    save_picture(normal_path, np.dstack([colors, channels["Combined.A"]]))
    layers.unlink()


def save_picture(path, pixels):
    height, width, _ = pixels.shape
    picture = bpy.data.images.new(path.stem, width, height, alpha=True)
    picture.colorspace_settings.name = "Non-Color"
    # The colors hold directions, so they must not be scaled by the coverage.
    picture.alpha_mode = "CHANNEL_PACKED"
    picture.pixels.foreach_set(np.ascontiguousarray(pixels[::-1], dtype=np.float32).ravel())
    picture.file_format = "WEBP"
    picture.save(filepath=str(path), quality=100)
    bpy.data.images.remove(picture)


def save_depth(path, depth):
    height, width = depth.shape
    pixels = np.ascontiguousarray(depth[..., None], dtype=np.float32)
    spec = oiio.ImageSpec(width, height, 1, oiio.FLOAT)
    spec.channelnames = ("Z",)
    spec.attribute("compression", "zip")
    image = oiio.ImageOutput.create(str(path))
    if not (image and image.open(str(path), spec) and image.write_image(pixels)
            and image.close()):
        raise OSError(f"Could not write {path.name}")


def main(source, output):
    scene = bpy.context.scene
    meshes = load(source)
    scale, offset, size = normalize(meshes)
    camera = set_up_render(scene)
    distance = LENS / SENSOR_WIDTH * float(np.linalg.norm(size))
    transforms = []
    for index in range(len(AZIMUTHS)):
        transforms.append(place(camera, index, distance))
        render_color(scene, output / f"color_{index:04d}.webp")
        render_surface(scene, output / f"depth_{index:04d}.exr", output / f"normal_{index:04d}.webp")
        print(f"MESHHARBOR_VIEW {index + 1}/{len(AZIMUTHS)}", flush=True)
    (output / "meta.json").write_text(json.dumps({
        "camera_angle_x": 2 * math.atan(SENSOR_WIDTH / 2 / LENS),
        "scaling_factor": scale,
        "translation": [float(axis) for axis in offset],
        "transforms": transforms,
    }))


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:]
    main(Path(arguments[0]), Path(arguments[1]))
