def _meshharbor_conditioning_image(image_path, output_path):
    """Keep the supplied framing; do not run rembg or expose hidden RGB."""
    from pathlib import Path
    from PIL import Image, ImageOps

    with Image.open(image_path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    alpha = rgba.getchannel("A")
    if alpha.getbbox() is None:
        raise ValueError("Input has no foreground pixels")
    canvas = Image.new("RGB", rgba.size, "black")
    canvas.paste(rgba, mask=alpha)
    prepared = Path(output_path).with_suffix(".conditioning.png")
    canvas.save(prepared)
    return str(prepared)


def _meshharbor_check_tokens(count, limit):
    if not 0 < count <= limit:
        raise ValueError(
            f"Active tokens={count}, limit={limit}. Resolution remains fixed at 512."
        )
