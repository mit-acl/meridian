import os
import numpy as np
from dataclasses import dataclass
from typing import ClassVar
from meridian.params.params_base import ParamsBase
from meridian.params.params_checks import resolve_aerial_dir, resolve_T_camera_flu
from meridian.utils import expandvars_recursive


@dataclass
class CrossViewLocalizationDataParams(ParamsBase):
    # class attribute
    params_key: ClassVar[str] = "cross_view_localization_data"

    ##################

    aerial_img_path: str
    aerial_primitives_dir: str = None

    # Required only for pipelines that consume the ground map (offline
    # cross_view_matching ground segmentation, offline cross_view_localization).
    # aerial_patch_mapping and cross_view_incremental run without it.
    ground_map_path: str = None
    gt_pose_data: dict = None

    aerial_img_scale: float = None  # None = auto-detect from GeoTIFF
    top_left_utm: tuple = (
        None  # (easting, northing) in metres; use for non-GeoTIFF images
    )
    T_camera_flu: list = None

    def __post_init__(self):
        self.aerial_img_path = expandvars_recursive(self.aerial_img_path)
        if self.aerial_primitives_dir is not None:
            self.aerial_primitives_dir = expandvars_recursive(
                self.aerial_primitives_dir
            )
        if self.ground_map_path is not None:
            self.ground_map_path = expandvars_recursive(self.ground_map_path)
        if self.T_camera_flu is not None:
            self.T_camera_flu = np.array(self.T_camera_flu).reshape((4, 4))
        if self.gt_pose_data is not None:
            self.gt_pose_data = expandvars_recursive(self.gt_pose_data)
        # segment_mapping_data.camera_pose_data (set by load), for resolve_T_camera_flu
        self._camera_pose_data = None
        self._T_camera_flu_resolved = False

    @classmethod
    def load(cls, source: str, run: str = None):
        """ParamsBase.load, plus segment_mapping_data.camera_pose_data for
        resolve_T_camera_flu."""
        params = super().load(source, run=run)
        try:
            mapping_data = SegmentMappingDataParams.load(source, run=run)
        except FileNotFoundError:
            mapping_data = None
        params._camera_pose_data = (
            mapping_data.camera_pose_data if mapping_data else None
        )
        return params

    def resolve_T_camera_flu(self):
        """Default / check T_camera_flu against segment_mapping_data.camera_pose_data
        (params_checks.resolve_T_camera_flu), store it in T_camera_flu, and return it.
        Separate from load because a T_postmultiply TF lookup reads the ground bag."""
        if not self._T_camera_flu_resolved:
            self.T_camera_flu = resolve_T_camera_flu(
                self.T_camera_flu, self._camera_pose_data
            )
            self._T_camera_flu_resolved = True
        return self.T_camera_flu

    def resolve_aerial_dir(self, aerial_dir, required=False):
        """See params_checks.resolve_aerial_dir."""
        return resolve_aerial_dir(
            aerial_dir, self.aerial_primitives_dir, required=required
        )


@dataclass
class SemanticMatchEvaluationDataParams(ParamsBase):
    params_key: ClassVar[str] = "semantic_match_evaluation_data"

    ground_submap_dir: str = None
    aerial_submap_dir: str = None
    gt_pose_data: dict = None

    def __post_init__(self):
        if self.ground_submap_dir:
            self.ground_submap_dir = os.path.expandvars(self.ground_submap_dir)
        if self.aerial_submap_dir:
            self.aerial_submap_dir = os.path.expandvars(self.aerial_submap_dir)
        if self.gt_pose_data:
            self.gt_pose_data = expandvars_recursive(self.gt_pose_data)


@dataclass
class LandmarkPoseEstimationDataParams(ParamsBase):
    # class attribute
    params_key: ClassVar[str] = "landmark_pose_estimation_data"

    ##################

    aerial_img_path: str = None
    img_data: dict = None
    depth_data: dict = None
    camera_pose_data: dict = None
    depth_scale: float = 1e-3

    def __post_init__(self):
        self.aerial_img_path = expandvars_recursive(self.aerial_img_path)

        if self.img_data is None:
            self.img_data = {}
        else:
            self.img_data = expandvars_recursive(self.img_data)

        if self.depth_data is None:
            self.depth_data = {}
        else:
            self.depth_data = expandvars_recursive(self.depth_data)

        if self.camera_pose_data is None:
            self.camera_pose_data = {}
        else:
            self.camera_pose_data = expandvars_recursive(self.camera_pose_data)
        # T_premultiply / T_postmultiply (4x4 matrices or TF lookups) are resolved by
        # robotdatapy's PoseData.from_dict


@dataclass
class SegmentMappingDataParams(ParamsBase):
    # class attribute
    params_key: ClassVar[str] = "segment_mapping_data"

    ##################

    img_data: dict = None
    depth_data: dict = None
    point_cloud_data: dict = (
        None  # Alternative to depth_data; keys: path, topic, T_camera_lidar, time_tol
    )
    camera_pose_data: dict = None
    depth_scale: float = 1e-3  # Multiplier to convert depth image values to meters
    max_time: float = None  # max seconds of bag data to load at once (None = all)

    def __post_init__(self):
        if self.img_data is None:
            self.img_data = {}
        else:
            self.img_data = expandvars_recursive(self.img_data)

        if self.depth_data is None:
            self.depth_data = {}
        else:
            self.depth_data = expandvars_recursive(self.depth_data)

        if self.point_cloud_data is None:
            self.point_cloud_data = {}
        else:
            self.point_cloud_data = expandvars_recursive(self.point_cloud_data)

        if "T_camera_lidar" in self.point_cloud_data:
            self.point_cloud_data["T_camera_lidar"] = np.array(
                self.point_cloud_data["T_camera_lidar"]
            ).reshape((4, 4))

        if self.camera_pose_data is None:
            self.camera_pose_data = {}
        else:
            self.camera_pose_data = expandvars_recursive(self.camera_pose_data)
        # T_premultiply / T_postmultiply (4x4 matrices or TF lookups) are resolved by
        # robotdatapy's PoseData.from_dict
