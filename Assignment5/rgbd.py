"""Task 6: RGB-D rendering from the robot camera."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np


def render_and_save_rgbd(
    model,
    data,
    camera_name,
    prefix,
    width=640,
    height=480,
    max_depth=5.0,
    flip_vertical=False,
    flip_horizontal=False,
):
    """Save <prefix>_rgb.png, <prefix>_depth.png, <prefix>_depth.npy, <prefix>_panel.png."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{camera_name}' is not in the model")
    width = min(width, int(model.vis.global_.offwidth))
    height = min(height, int(model.vis.global_.offheight))

    # brighter camera headlight; affects the picture only, not the physics
    model.vis.headlight.ambient[:] = 0.4
    model.vis.headlight.diffuse[:] = 0.6

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=cam_id)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam_id)
        depth = renderer.render().copy()
    finally:
        renderer.close()
    if flip_vertical:
        rgb, depth = np.flipud(rgb), np.flipud(depth)
    if flip_horizontal:
        rgb, depth = np.fliplr(rgb), np.fliplr(depth)

    plt.imsave(f"{prefix}_rgb.png", rgb)
    np.save(f"{prefix}_depth.npy", depth.astype(np.float32))  # metres
    shown = np.clip(depth, 0.0, max_depth)
    plt.imsave(f"{prefix}_depth.png", shown, cmap="plasma")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB ({camera_name})")
    image = axes[1].imshow(shown, cmap="plasma")
    axes[1].set_title("Depth [m]")
    fig.colorbar(image, ax=axes[1], fraction=0.035, pad=0.03)
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(f"{prefix}_panel.png", dpi=130)
    plt.close(fig)
    print(f"Saved {prefix}_rgb.png, _depth.png, _depth.npy and _panel.png")
