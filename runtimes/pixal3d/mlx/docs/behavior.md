# How the worker behaves

The engine always uses the 512 geometry profile. The image keeps its size and is not cropped. Transparent pixels become
black, and a fully transparent image is rejected. There is no background removal in the worker.

The number of tokens at high resolution is a limit, not a target: a model that needs more fails instead of falling back
to a lower resolution. The memory guideline has to exceed the model cache, the feature cache and MLX's own 128 MiB cache
together. It is not a hard limit for the process.

## Camera

By default the image is taken as a photo with a horizontal field of view of 49.13°. `--fov-degrees` sets another one,
and `--moge` estimates it from the image with MoGe-2.

## Guidance reuse

Every sampling step runs the model twice, with and without the image, and follows the difference. `--guidance-reuse N`
runs the second pass only on every n-th step and takes the last difference in between. With 2 it saves about a quarter
of the whole time. The result is another sample of similar quality, not the same model.

## Reusing the sparse structure

The running engine keeps the last chain of sampling results: sparse structure (SS), shape at low and high resolution (LR,
HR) and texture. With the same reference asset, seed and camera, only the first stage that a setting changes and those
after it run again.

| Change from the previous successful job | Results that can be reused |
| --- | --- |
| Seed, camera, guidance reuse, structure sampler, structure precision or quantization | None |
| LR steps, shape guidance, shape or texture precision | SS |
| HR steps only | SS, LR |
| Texture steps or guidance only | SS, LR, HR |
| Texture size, target faces, mesh cleanup, or nothing | SS, LR, HR, texture |

This is not a cache of finished models. The worker still prepares the image, applies the limits, decodes, and exports a
new file. Each result has a checksum over the result before it, the sampler settings, the fingerprint of the checkpoint,
the precision, and its inputs. A missing or invalid one is sampled again.

The structure takes 4,128 bytes. Each row of the others takes 128 bytes, with at most 32,768 rows. The chain has to fit
the **Feature cache** setting of the request; 0 turns it off. It is in the memory of the engine, so a restart clears it,
and `meshharbor local` cannot use it. Look for `ss_cache_hit`, `lr_cache_hit`, `hr_cache_hit` and `texture_cache_hit` in
`metadata.inference` of the result.

## Transformer execution

With **Compile transformer operations** (the default), an unquantized float32 flow normalizes the query and key and
applies the rotary embedding in one Metal kernel, for up to 4,096 tokens. Each flow compares the first pair bit by bit
with the plain operations. If they differ or the kernel does not compile, the flow uses the plain operations.

For the default structure grid and a **Feed-forward chunk size** of 2,048, the two chunks are submitted together, and the
worker waits at the end of each block so that no activations pile up. Other settings run the chunks one by one. None of
this changes the result.

## Mesh

The original Pixal3D uses CUDA code for remeshing, which this port does not have. It removes small loose parts,
simplifies, repairs non-manifold edges, fills holes and corrects the winding, in this order. Filling holes can add
triangles after the simplification, so the target is soft.
