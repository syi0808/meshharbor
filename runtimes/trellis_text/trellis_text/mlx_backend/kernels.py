"""The sparse convolution as one Metal kernel, from mlx_diffuser (CC0-1.0)."""

import mlx.core as mx

_SPARSE_CONV3D = mx.fast.metal_kernel(
    name="trellis_text_sparse_conv3d",
    input_names=["features", "neighbors", "weights", "bias"],
    output_names=["out"],
    source=r"""
        uint elem = thread_position_in_grid.x;
        const int in_channels = features_shape[1];
        const int kernel_volume = neighbors_shape[1];
        const int out_channels = weights_shape[2];
        const int point = elem / out_channels;
        const int out_channel = elem - point * out_channels;

        float value = float(bias[out_channel]);
        for (int kernel_index = 0; kernel_index < kernel_volume; ++kernel_index) {
            int neighbor = neighbors[point * kernel_volume + kernel_index];
            if (neighbor < 0) {
                continue;
            }
            int feature_offset = neighbor * in_channels;
            int weight_offset = kernel_index * in_channels * out_channels + out_channel;
            for (int in_channel = 0; in_channel < in_channels; ++in_channel) {
                value += float(features[feature_offset + in_channel]) *
                         float(weights[weight_offset + in_channel * out_channels]);
            }
        }
        out[elem] = T(value);
    """,
)


def sparse_conv3d(features, neighbors, weights, bias):
    """Convolve (N, in) features. `neighbors` is (N, K) rows or -1, `weights` (K, in, out)."""
    points, channels = features.shape[0], weights.shape[2]
    if neighbors.shape != (points, weights.shape[0]) or weights.shape[1] != features.shape[1]:
        raise ValueError("The neighbor table does not match the features and the kernel.")
    size = points * channels
    if not size:
        return mx.zeros((points, channels), dtype=features.dtype)
    return _SPARSE_CONV3D(
        inputs=[features, neighbors.astype(mx.int32), weights, bias],
        template=[("T", features.dtype)],
        grid=(size, 1, 1),
        threadgroup=(min(256, size), 1, 1),
        output_shapes=[(points, channels)],
        output_dtypes=[features.dtype],
    )[0]
