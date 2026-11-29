import numpy as np
import math

from scene.cameras import Camera
from scipy.spatial.transform import Rotation


def generate_new_cam(r_d, tx, resolution=180, dataset_type='rfid'):
    """Generate the synthetic camera for wireless signal rendering.

    RFID (default): keeps the legacy behavior bit-for-bit -- image is
                    resolution*2 wide x 90 tall, FoV 180x180. Existing
                    callers pass `generate_new_cam(R, r_o)` and get back
                    exactly the same camera as before.
    BLE:           low-res hemispherical render. Default 36x9 unless
                    `resolution=(W, H)` is passed.
    """
    rot = r_d
    trans = tx

    fovx = np.deg2rad(180)
    fovy = np.deg2rad(180)

    cam = Camera(R=rot, colmap_id=None, T=trans, FoVx=fovx, FoVy=fovy,
                 image=None, image_name=None, uid=None,
                 invdepthmap=None, depth_params=None)

    if dataset_type == 'rfid':
        cam.image_width = resolution * 2
        cam.image_height = 90
    elif dataset_type == 'ble':
        if isinstance(resolution, (tuple, list)):
            cam.image_width = int(resolution[0])
            cam.image_height = int(resolution[1])
        else:
            cam.image_width = 36
            cam.image_height = 9
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type}")

    return cam
