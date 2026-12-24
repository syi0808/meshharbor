"""Convert a staged mesh in a factory-started, background Blender process."""

import math
from pathlib import Path
import re
import sys
import zipfile

import bpy
from bpy_extras import image_utils

MAX_UNPACKED_BYTES = 1024 * 1024 * 1024
OBJ_FILES = {".obj", ".mtl", ".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".webp"}
FILE_REFERENCE = re.compile(rb"\s*(mtllib|map_|bump|norm|disp|decal|refl)", re.IGNORECASE)
# An absolute path, or one with a parent folder in it, up to its last separator.
OUTSIDE_PATH = re.compile(rb"(\s\"?)(?:[A-Za-z]:|[\\/]|[^\s]*?\.\.[\\/])(?:.*[\\/])?")


def import_mesh(source):
    if source.suffix == ".glb":
        return bpy.ops.import_scene.gltf(filepath=str(source))
    if source.suffix == ".stl":
        # STL has no units. Read the millimeters that the STL export writes.
        return apply_transforms(bpy.ops.wm.stl_import(filepath=str(source), global_scale=0.001))
    if source.suffix in (".obj", ".zip"):
        return apply_transforms(import_obj(source))

    # FBX paths can point anywhere on the host. The bundled importer still
    # handles embedded bytes itself, so give it placeholders instead of letting
    # it open arbitrary image files named by the model.
    def embedded_only(filepath, **_):
        safe_path = source.parent / "embedded" / Path(filepath.replace("\\", "/")).name
        image = bpy.data.images.new(safe_path.name or "Embedded texture", 1, 1)
        image.source = "FILE"
        image.filepath = str(safe_path)
        return image

    load_image = image_utils.load_image
    image_utils.load_image = embedded_only
    try:
        result = bpy.ops.import_scene.fbx(filepath=str(source), use_image_search=False)
    finally:
        image_utils.load_image = load_image
    for image in list(bpy.data.images):
        if not image.packed_file:
            bpy.data.images.remove(image, do_unlink=True)
    return result


def apply_transforms(result):
    # These formats have plain geometry. Blender adds a rotation and scale for its
    # own axes and units, which other tools would have to take into account.
    for obj in bpy.context.scene.objects:
        if obj.type == "MESH":
            obj.data.transform(obj.matrix_world)
            obj.matrix_world.identity()
    return result


def import_obj(source):
    """Load one OBJ, alone or zipped with its materials and textures."""
    directory = source.parent / "unpacked"
    directory.mkdir()
    if source.suffix == ".zip":
        remaining = MAX_UNPACKED_BYTES
        with zipfile.ZipFile(source) as archive:
            for entry in archive.infolist():
                name = Path(entry.filename)
                if entry.is_dir() or name.suffix.lower() not in OBJ_FILES or name.name.startswith("._"):
                    continue
                remaining -= entry.file_size
                if remaining < 0:
                    raise ValueError("The archive is too large")
                archive.extract(entry, directory)
    else:
        source.rename(directory / source.name)
    models = [path for path in directory.rglob("*") if path.suffix.lower() == ".obj"]
    if len(models) != 1:
        raise ValueError("Expected exactly one OBJ")
    for path in list(directory.rglob("*")):
        if path.suffix.lower() in (".obj", ".mtl"):
            keep_references_inside(path)

    result = bpy.ops.wm.obj_import(filepath=str(models[0]))
    root = directory.resolve()
    for image in list(bpy.data.images):
        if not Path(bpy.path.abspath(image.filepath)).resolve().is_relative_to(root):
            bpy.data.images.remove(image, do_unlink=True)
    return result


def keep_references_inside(path):
    # Materials and textures can be named by any host or network path, which
    # Blender would open. Point those at files next to the one naming them.
    rewritten = path.with_name(path.name + ".rewritten")
    with path.open("rb") as source, rewritten.open("wb") as target:
        for line in source:
            if FILE_REFERENCE.match(line):
                if line.rstrip().endswith(b"\\"):
                    continue
                line = OUTSIDE_PATH.sub(rb"\1", line)
            target.write(line)
    rewritten.replace(path)


def split_channel(image, channel, factor, destination):
    """Write a data texture (no color management), without loading external files."""
    import numpy as np

    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    rgba = pixels.reshape((-1, 4))
    rgba[:, :3] = rgba[:, channel:channel + 1] * factor
    rgba[:, 3] = 1
    output = bpy.data.images.new(destination.name, width, height, is_data=True)
    output.pixels.foreach_set(pixels)
    output.file_format = "PNG"
    output.filepath_raw = str(destination)
    output.save()
    output.pack()
    return output


def unpack_pbr_maps(directory):
    # Blender's OBJ and FBX writers expect a direct texture. glTF instead
    # imports packed B/G channels via Separate Color and optional Multiply.
    # Both writers can discard factors for linked inputs, so bake them into
    # the map. Leave unsupported graphs and oversized images to Blender.
    channels = {}
    remaining = 32 * 1024 * 1024
    for material in bpy.data.materials:
        tree = material.node_tree
        if not tree:
            continue
        for shader in [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]:
            for name in ("Metallic", "Roughness"):
                socket = shader.inputs[name]
                if not socket.is_linked:
                    continue
                link = socket.links[0]
                factor = 1.0
                if link.from_node.type == "MATH" and link.from_node.operation == "MULTIPLY":
                    inputs = link.from_node.inputs
                    if not inputs[0].is_linked or inputs[1].is_linked:
                        continue
                    factor = inputs[1].default_value
                    link = inputs[0].links[0]
                split = link.from_node
                if split.type != "SEPARATE_COLOR" or split.mode != "RGB" or not split.inputs[0].is_linked:
                    continue
                source = split.inputs[0].links[0].from_node
                channel = {"Green": 1, "Blue": 2}.get(link.from_socket.name)
                if source.type != "TEX_IMAGE" or channel is None or not source.image or not source.image.packed_file:
                    continue
                image = source.image
                key = (image, channel, factor)
                if key not in channels:
                    count = image.size[0] * image.size[1]
                    if not count or count > min(remaining, 4096**2) or image.channels != 4:
                        continue
                    remaining -= count
                    channels[key] = split_channel(image, channel, factor, directory / f"pbr-{len(channels)}.png")
                texture = tree.nodes.new("ShaderNodeTexImage")
                texture.image = channels[key]
                texture.extension = source.extension
                texture.interpolation = source.interpolation
                if source.inputs["Vector"].is_linked:
                    tree.links.new(source.inputs["Vector"].links[0].from_socket, texture.inputs["Vector"])
                socket.default_value = 1.0
                tree.links.new(texture.outputs["Color"], socket)


def export_obj(target):
    textures = target.parent / "textures"
    for index, image in enumerate(bpy.data.images):
        if not image.packed_file:
            continue
        textures.mkdir(exist_ok=True)
        suffix = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "TARGA": ".tga"}.get(image.file_format)
        if suffix:
            destination = textures / f"texture-{index}{suffix}"
            destination.write_bytes(image.packed_file.data)
        else:
            destination = textures / f"texture-{index}.png"
            image.file_format = "PNG"
            image.save(filepath=str(destination))
        image.unpack(method="REMOVE")
        image.filepath = str(destination)

    if bpy.ops.wm.obj_export(filepath=str(target), path_mode="RELATIVE", export_pbr_extensions=True) != {"FINISHED"}:
        raise RuntimeError("Blender did not export an OBJ")
    files = [target, target.with_suffix(".mtl"), *sorted(textures.glob("*"))]
    with zipfile.ZipFile(target.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file():
                archive.write(path, path.relative_to(target.parent).as_posix())


def export_3mf(target):
    content_types = '''<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>'''
    relations = '''<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Target="/3D/3dmodel.model" Id="model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>'''
    scene = bpy.context.scene
    scale = scene.unit_settings.scale_length * 1000
    depsgraph = bpy.context.evaluated_depsgraph_get()
    object_count = 0
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relations)
        with archive.open("3D/3dmodel.model", "w") as model:
            model.write(b'<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" unit="millimeter" xml:lang="en-US"><resources>')
            for obj in scene.objects:
                if obj.type != "MESH":
                    continue
                evaluated = obj.evaluated_get(depsgraph)
                mesh = evaluated.to_mesh()
                try:
                    mesh.calc_loop_triangles()
                    if not mesh.loop_triangles:
                        continue
                    object_count += 1
                    transform = evaluated.matrix_world
                    model.write(f'<object id="{object_count}" type="model"><mesh><vertices>'.encode())
                    for vertex in mesh.vertices:
                        x, y, z = (transform @ vertex.co) * scale
                        if not all(math.isfinite(axis) for axis in (x, y, z)):
                            raise ValueError("Non-finite mesh coordinate")
                        model.write(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>'.encode())
                    model.write(b'</vertices><triangles>')
                    flip = transform.is_negative
                    for triangle in mesh.loop_triangles:
                        a, b, c = triangle.vertices
                        if flip:
                            b, c = c, b
                        model.write(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>'.encode())
                    model.write(b'</triangles></mesh></object>')
                finally:
                    evaluated.to_mesh_clear()
            if not object_count:
                raise RuntimeError("No triangle geometry to export")
            model.write(b'</resources><build>')
            for object_id in range(1, object_count + 1):
                model.write(f'<item objectid="{object_id}"/>'.encode())
            model.write(b'</build></model>')


def convert(source, target):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if import_mesh(source) != {"FINISHED"} or not any(obj.type == "MESH" for obj in bpy.context.scene.objects):
        raise RuntimeError("The input did not load as a mesh")

    file_type = target.suffix
    if source.suffix == ".glb" and file_type in (".obj", ".fbx"):
        unpack_pbr_maps(target.parent)
    options = {"filepath": str(target)}
    if file_type == ".obj":
        export_obj(target)
        return
    if file_type == ".3mf":
        export_3mf(target)
        return
    if file_type == ".glb":
        result = bpy.ops.export_scene.gltf(export_format="GLB", **options)
    elif file_type == ".fbx":
        result = bpy.ops.export_scene.fbx(path_mode="COPY", embed_textures=True, add_leaf_bones=False, **options)
    elif file_type == ".stl":
        result = bpy.ops.wm.stl_export(global_scale=bpy.context.scene.unit_settings.scale_length * 1000, **options)
    elif file_type == ".usdz":
        if "export_textures" in bpy.ops.wm.usd_export.get_rna_type().properties:
            options["export_textures"] = True
        result = bpy.ops.wm.usd_export(**options)
    else:
        raise ValueError("Unknown output format")
    if result != {"FINISHED"}:
        raise RuntimeError("Blender did not finish the export")


if __name__ == "__main__":
    source_path, output_path = map(Path, sys.argv[sys.argv.index("--") + 1:])
    convert(source_path, output_path)
