"""Convert the fixed photogrammetric calibration and poses to ideal COLMAP cameras."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.transform import Rotation

from .fotogrametria import (
    CAM,
    Camera,
    distort_mm,
    mm_to_pixel,
    pixel_to_mm,
    undistort_mm,
)

FloatArray = NDArray[np.float64]
PHOTOGRAMMETRIC_TO_COLMAP = np.diag([1.0, -1.0, -1.0])
PHOTOGRAMMETRIC_TO_COLMAP.setflags(write=False)
MIN_DEPTH_M = 1e-12
ROTATION_ATOL = 1e-12


def _coordinates(value: ArrayLike, size: int, *, finite: bool = True) -> FloatArray:
    array = np.asarray(value, dtype=float)
    if not array.shape or array.shape[-1] != size:
        raise ValueError(f"Expected coordinates with shape (..., {size}).")
    if finite and not np.isfinite(array).all():
        raise ValueError("Coordinates must be finite.")
    return array


def _proper_rotation(value: ArrayLike) -> FloatArray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3 by 3 rotation matrix.")
    if (
        np.max(np.abs(matrix @ matrix.T - np.eye(3))) > ROTATION_ATOL
        or abs(np.linalg.det(matrix) - 1.0) > ROTATION_ATOL
    ):
        raise ValueError("Expected an orthogonal rotation with determinant +1.")
    return matrix


def _integer(value: int, minimum: int = 1) -> bool:
    return (
        isinstance(value, Integral) and not isinstance(value, bool) and value >= minimum
    )


@dataclass(frozen=True)
class PinholeIntrinsics:
    """Ideal COLMAP camera with the first pixel centered at (0.5, 0.5)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if not all(_integer(size) for size in (self.width, self.height)):
            raise ValueError("Image dimensions must be positive integers.")
        if not np.isfinite(self.parameters).all() or min(self.fx, self.fy) <= 0:
            raise ValueError("Intrinsics must be finite, with positive focal lengths.")

    @property
    def parameters(self) -> tuple[float, float, float, float]:
        """Parameters in the COLMAP PINHOLE order."""
        return self.fx, self.fy, self.cx, self.cy

    @property
    def matrix(self) -> FloatArray:
        """Return the calibration matrix in pixels."""
        return np.array(
            [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=float
        )

    def cropped(self, u0: int, v0: int, width: int, height: int) -> PinholeIntrinsics:
        """Translate the principal point for an in-bounds crop at original scale."""
        if not (
            _integer(u0, 0) and _integer(v0, 0) and _integer(width) and _integer(height)
        ):
            raise ValueError(
                "Crop offsets and dimensions must be nonnegative and positive integers, respectively."
            )
        if u0 + width > self.width or v0 + height > self.height:
            raise ValueError("Crop must be within the original image.")
        return PinholeIntrinsics(
            width, height, self.fx, self.fy, self.cx - u0, self.cy - v0
        )


@dataclass(frozen=True, eq=False)
class ColmapPose:
    """World-to-camera transform using a fixed rotation and translation in metres."""

    rotation: FloatArray
    translation: FloatArray

    def __post_init__(self) -> None:
        matrix = _proper_rotation(self.rotation).copy()
        translation = _coordinates(self.translation, 3).copy()
        if translation.shape != (3,):
            raise ValueError("Expected one translation vector.")
        matrix.setflags(write=False)
        translation.setflags(write=False)
        object.__setattr__(self, "rotation", matrix)
        object.__setattr__(self, "translation", translation)

    @property
    def center(self) -> FloatArray:
        """Recover the perspective center in the original world coordinates."""
        return -(self.rotation.T @ self.translation)

    def world_to_camera(self, xyz: ArrayLike) -> FloatArray:
        """Transform points by R P + t, using row vectors for arrays of points."""
        return _coordinates(xyz, 3) @ self.rotation.T + self.translation

    def world_rays(self, uv: ArrayLike, intrinsics: PinholeIntrinsics) -> FloatArray:
        """Recover forward unit rays in the terrain frame from ideal COLMAP pixels."""
        pixels = _coordinates(uv, 2)
        normal = (pixels - intrinsics.parameters[2:]) / intrinsics.parameters[:2]
        camera_rays = np.concatenate(
            (normal, np.ones(normal.shape[:-1] + (1,))), axis=-1
        )
        directions = camera_rays @ self.rotation
        return directions / np.linalg.norm(directions, axis=-1, keepdims=True)


def pose_from_orientation(center: ArrayLike, matrix: ArrayLike) -> ColmapPose:
    """Convert the center and direct R_kappa R_phi R_omega from orientation()."""
    center = _coordinates(center, 3)
    if center.shape != (3,):
        raise ValueError("Expected one perspective center.")
    rotation = PHOTOGRAMMETRIC_TO_COLMAP @ _proper_rotation(matrix)
    return ColmapPose(rotation, -(rotation @ center))


def quaternion_xyzw(matrix: ArrayLike) -> FloatArray:
    """Return SciPy's canonical unit quaternion in scalar-last order.

    Choose positive w or, when w is zero, a positive first nonzero x, y, z.
    PyCOLMAP Rotation3d also accepts scalar-last quaternions.
    """
    return Rotation.from_matrix(_proper_rotation(matrix)).as_quat(canonical=True)


def matrix_from_quaternion_xyzw(quaternion: ArrayLike) -> FloatArray:
    """Recover a rotation from a finite unit quaternion in scalar-last order."""
    quaternion = _coordinates(quaternion, 4)
    if (
        quaternion.shape != (4,)
        or abs(np.linalg.norm(quaternion) - 1.0) > ROTATION_ATOL
    ):
        raise ValueError("Expected one unit quaternion (x, y, z, w).")
    return Rotation.from_quat(quaternion).as_matrix()


def quaternion_wxyz(matrix: ArrayLike) -> FloatArray:
    """Return the unit quaternion in the scalar-first images.txt order."""
    return quaternion_xyzw(matrix)[[3, 0, 1, 2]]


def pinhole_from_calibration(camera: Camera = CAM) -> PinholeIntrinsics:
    """Express the fixed undistorted metric calibration in COLMAP pixels."""
    if not np.isfinite(camera.pixel_mm) or camera.pixel_mm <= 0:
        raise ValueError("Pixel size must be finite and positive.")
    focal = camera.f_mm / camera.pixel_mm
    return PinholeIntrinsics(
        camera.width,
        camera.height,
        focal,
        focal,
        camera.width / 2 + camera.xp_mm / camera.pixel_mm,
        camera.height / 2 - camera.yp_mm / camera.pixel_mm,
    )


def ideal_pixels_to_colmap(pixels: ArrayLike) -> FloatArray:
    """Shift ideal project pixels from a pixel-center origin to a corner origin."""
    return _coordinates(pixels, 2) + 0.5


def colmap_to_ideal_pixels(pixels: ArrayLike) -> FloatArray:
    """Express ideal COLMAP pixels in the original project convention."""
    return _coordinates(pixels, 2) - 0.5


def observed_to_ideal_pixels(pixels: ArrayLike, camera: Camera = CAM) -> FloatArray:
    """Apply the project's Brown correction to numerical observations."""
    coordinates = _coordinates(pixels, 2)
    xd, yd = pixel_to_mm(coordinates[..., 0], coordinates[..., 1], camera)
    ideal = undistort_mm(xd, yd, camera)
    return np.stack(mm_to_pixel(*ideal, camera), axis=-1)


def ideal_to_observed_pixels(pixels: ArrayLike, camera: Camera = CAM) -> FloatArray:
    """Map ideal project pixels to observed pixels with the existing Brown inverse."""
    coordinates = _coordinates(pixels, 2)
    if not coordinates.size:
        return coordinates.copy()
    x, y = pixel_to_mm(coordinates[..., 0], coordinates[..., 1], camera)
    observed = distort_mm(x, y, camera)
    return np.stack(mm_to_pixel(*observed, camera), axis=-1)


def project_pinhole(camera_xyz: ArrayLike, intrinsics: PinholeIntrinsics) -> FloatArray:
    """Project camera coordinates to ideal pixels, setting invalid depths to NaN."""
    camera_xyz = _coordinates(camera_xyz, 3)
    depth = camera_xyz[..., 2:]
    normal = np.full_like(camera_xyz[..., :2], np.nan)
    np.divide(camera_xyz[..., :2], depth, out=normal, where=depth > MIN_DEPTH_M)
    return normal * intrinsics.parameters[:2] + intrinsics.parameters[2:]


def in_sensor(uv: ArrayLike, intrinsics: PinholeIntrinsics) -> NDArray[np.bool_]:
    """Test the half-open COLMAP raster [0, width) × [0, height)."""
    uv = _coordinates(uv, 2, finite=False)
    return ((0 <= uv) & (uv < (intrinsics.width, intrinsics.height))).all(axis=-1)


@dataclass(frozen=True)
class KnownImage:
    """An image key, ideal-image filename, shared calibration ID and fixed pose."""

    image_id: int
    name: str
    camera_id: int
    pose: ColmapPose


def export_known_camera_model(
    destination: Path,
    cameras: Mapping[int, PinholeIntrinsics],
    images: Iterable[KnownImage],
) -> Path:
    """Publish a deterministic COLMAP text model with empty observations and tracks.

    The names refer to ideal images. Identical exports can reuse the destination.
    A different model requires a separate destination.
    """
    destination = Path(destination)
    images = tuple(images)
    if not cameras or not images or not all(_integer(key) for key in cameras):
        raise ValueError("Expected cameras and images with positive integer IDs.")
    for image in images:
        name = PurePosixPath(image.name)
        if (
            not _integer(image.image_id)
            or not _integer(image.camera_id)
            or image.camera_id not in cameras
        ):
            raise ValueError("Each image needs a valid ID and a known camera ID.")
        if (
            not name.name
            or name.is_absolute()
            or ".." in name.parts
            or "\\" in image.name
            or name.as_posix() != image.name
            or image.name != image.name.strip()
            or not image.name.isprintable()
        ):
            raise ValueError(
                "Image names must be portable paths relative to the ideal image directory."
            )
    if len({image.image_id for image in images}) != len(images) or len(
        {image.name for image in images}
    ) != len(images):
        raise ValueError("Image IDs and names must be unique.")

    camera_rows = ["# CAMERA_ID MODEL WIDTH HEIGHT FX FY CX CY\n"]
    for camera_id, camera in sorted(cameras.items()):
        parameters = " ".join(f"{value:.17g}" for value in camera.parameters)
        camera_rows.append(
            f"{camera_id} PINHOLE {camera.width} {camera.height} {parameters}\n"
        )
    image_rows = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n", "# POINTS2D[]\n"]
    for image in sorted(images, key=lambda image: image.image_id):
        pose = image.pose
        values = (*quaternion_wxyz(pose.rotation), *pose.translation)
        parameters = " ".join(f"{value:.17g}" for value in values)
        image_rows.append(
            f"{image.image_id} {parameters} {image.camera_id} {image.name}\n\n"
        )
    files = {
        "cameras.txt": "".join(camera_rows),
        "images.txt": "".join(image_rows),
        "points3D.txt": "# POINT3D_ID X Y Z R G B ERROR TRACK[]\n",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".colmap-", dir=destination.parent) as staging:
        source = Path(staging)
        for name, content in files.items():
            (source / name).write_text(content, encoding="utf-8", newline="\n")
        try:
            source.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            if {path.name for path in destination.iterdir()} != set(files) or any(
                (destination / name).read_bytes() != content.encode("utf-8")
                for name, content in files.items()
            ):
                raise FileExistsError(
                    f"A different model already exists at {destination}."
                ) from None
    return destination
