# Posed views

`--images a.png b.png ... --transforms cameras.json` generates one object from any number of images whose cameras are known. The cameras are not estimated, and none is filled in with a default.

## Camera file

```json
{"frames": [
  {"image_index": 0, "azimuth_degrees": 0, "elevation_degrees": 0, "distance": 3.119205, "fov_degrees": 20},
  {"image_index": 1, "azimuth_degrees": 90, "elevation_degrees": 0, "distance": 3.119205, "fov_degrees": 20}
]}
```

`image_index` is the position in `--images`, not the position of the frame in the file. Every image needs exactly one frame. When no frame has an `image_index`, the order of the frames counts. Paths in the file are ignored.

A frame describes its camera in one of two ways:

- `azimuth_degrees`, `elevation_degrees` (-90 to 90), `distance` and `fov_degrees`: a camera on an orbit that looks at the origin, with +Z up and no roll.
- `transform_matrix`: a rigid, right-handed 4x4 camera-to-world matrix in the Blender convention, with `fov_degrees` or with `camera_angle_x` in radians. `camera_angle_x` can also stand once at the top of the file.

Fields of view are horizontal. An optional `mesh_scale` at the top of the file scales the projected cube.

## Images

Views are not cropped, centered or rotated by their EXIF orientation, because their framing belongs to the camera. Transparent pixels become black. A file that has been cropped after rendering no longer fits its camera.

The first image is the front of the result. All other cameras are moved into its frame.

## Model

Posed views use their own four flow models (`*_mv.safetensors`) and `pipeline_mv.json`, also for a single view. Image features are projected per view and then averaged, so the flow models run once and their input does not grow with the number of views. Only one view is on the GPU at a time. Shape conditioning upsamples the features to 512 pixels, texture conditioning to 1024.
