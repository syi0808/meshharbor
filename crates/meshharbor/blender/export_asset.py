"""Convert a staged mesh in a factory-started, background Blender process."""

import math
from pathlib import Path
import sys
import zipfile

import bpy
from bpy_extras import image_utils


def import_mesh(source):
    if source.suffix == ".glb":
        return bpy.ops.import_scene.gltf(filepath=str(source))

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
