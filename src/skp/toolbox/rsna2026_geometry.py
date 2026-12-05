"""Project RSNA 2026 categorical masks into native DICOM slice coordinates."""
import numpy as np


def native_plane_coordinates(affine, row):
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    transform = np.linalg.inv(affine) @ lps_to_ras
    origin = transform[:3, :3] @ [row.x, row.y, row.z] + transform[:3, 3]
    step = transform[:3, :3] @ np.array([
        [row.dx * row.rx, row.dx * row.ry, row.dx * row.rz],
        [row.dy * row.cx, row.dy * row.cy, row.dy * row.cz],
    ]).T
    return origin, step


def project_mask_plane(mask, shape, origin, step):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    locations = [origin[i] + step[i, 0] * xx + step[i, 1] * yy for i in range(3)]
    ix, iy, iz = [np.floor(q + 0.5).astype(np.int32) for q in locations]
    inside = ((ix >= 0) & (ix < mask.shape[0]) & (iy >= 0) & (iy < mask.shape[1])
              & (iz >= 0) & (iz < mask.shape[2]))
    sample = np.zeros(shape, dtype=mask.dtype)
    sample[inside] = mask[ix[inside], iy[inside], iz[inside]]
    return sample, inside.mean()
