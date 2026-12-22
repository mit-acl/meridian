"""Pose data params: TF lookups of T_postmultiply (resolved by robotdatapy) are read only
by the pipelines that use them, and cached pose data can't be shared by accident."""

import numpy as np
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from robotdatapy.data import PoseData
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as Rot

import meridian.pipeline.data as data_module
from meridian.params.data_params import (
    CrossViewLocalizationDataParams,
    SegmentMappingDataParams,
)
from meridian.pipeline.data import CrossViewLocalizationData

T_BODY_CAM = np.eye(4)
T_BODY_CAM[:3, :3] = Rot.from_euler("xyz", [-90, 0, -90], degrees=True).as_matrix()
T_BODY_CAM[:3, 3] = [0.45, 0.06, 0.07]

CAM_LOOKUP = {"parent_frame": "robot/body", "child_frame": "robot/cam"}


def write_tf_static_bag(path):
    """Bag whose /tf_static has robot/body -> robot/cam = T_BODY_CAM."""
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    types = typestore.types
    TFMessage = types["tf2_msgs/msg/TFMessage"]
    q = Rot.from_matrix(T_BODY_CAM[:3, :3]).as_quat()
    msg = TFMessage(
        transforms=[
            types["geometry_msgs/msg/TransformStamped"](
                header=types["std_msgs/msg/Header"](
                    stamp=types["builtin_interfaces/msg/Time"](sec=100, nanosec=0),
                    frame_id="robot/body",
                ),
                child_frame_id="robot/cam",
                transform=types["geometry_msgs/msg/Transform"](
                    translation=types["geometry_msgs/msg/Vector3"](
                        x=T_BODY_CAM[0, 3], y=T_BODY_CAM[1, 3], z=T_BODY_CAM[2, 3]
                    ),
                    rotation=types["geometry_msgs/msg/Quaternion"](
                        x=q[0], y=q[1], z=q[2], w=q[3]
                    ),
                ),
            )
        ]
    )
    with Writer(path, version=8) as writer:
        conn = writer.add_connection(
            "/tf_static", TFMessage.__msgtype__, typestore=typestore
        )
        writer.write(
            conn, 100 * 10**9, typestore.serialize_cdr(msg, TFMessage.__msgtype__)
        )
    return path


def write_geotiff(path):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=3,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(500000.0, 4600000.0, 0.1, 0.1),
    ) as ds:
        ds.write(np.zeros((3, 8, 8), dtype=np.uint8))
    return path


def write_params(path, bag, aerial_img_path):
    """Camp-style params: T_postmultiply of the camera and GT pose data looked up in bag."""
    params = {
        "segment_mapping_data": {
            "camera_pose_data": {
                "type": "bag",
                "path": str(bag),
                "topic": "/robot/odom",
                "T_postmultiply": CAM_LOOKUP,
            }
        },
        "cross_view_localization_data": {
            "aerial_img_path": str(aerial_img_path),
            "gt_pose_data": {
                "type": "csv",
                "path": str(path.parent / "gt.csv"),
                "T_postmultiply": {**CAM_LOOKUP, "path": str(bag)},
            },
        },
    }
    path.write_text(yaml.safe_dump(params))
    return str(path)


def test_aerial_loading_does_not_read_the_ground_bag(tmp_path):
    missing_bag = tmp_path / "missing_bag"
    params_path = write_params(
        tmp_path / "params.yaml", missing_bag, write_geotiff(tmp_path / "aerial.tif")
    )

    params = CrossViewLocalizationDataParams.load(params_path)
    data = CrossViewLocalizationData.from_params(params, aerial_only=True)
    assert data.aerial_img.shape == (8, 8, 3)
    assert data.gt_pose_data is None and data.T_camera_flu is None

    # the ground pipelines do read it
    with pytest.raises(FileNotFoundError, match="missing_bag"):
        CrossViewLocalizationData.from_params(params)


def test_T_camera_flu_defaults_from_a_tf_lookup(tmp_path):
    bag = write_tf_static_bag(tmp_path / "bag")
    params_path = write_params(tmp_path / "params.yaml", bag, tmp_path / "aerial.tif")

    # lookups stay in the params until the pose data is loaded
    mapping_params = SegmentMappingDataParams.load(params_path)
    assert mapping_params.camera_pose_data["T_postmultiply"] == CAM_LOOKUP

    params = CrossViewLocalizationDataParams.load(params_path)
    assert params.T_camera_flu is None
    np.testing.assert_allclose(
        params.resolve_T_camera_flu(), np.linalg.inv(T_BODY_CAM), atol=1e-9
    )
    # stored, so save_params records the transform that was used
    np.testing.assert_allclose(
        params.T_camera_flu, np.linalg.inv(T_BODY_CAM), atol=1e-9
    )


def test_cached_pose_data_is_read_once_and_each_load_is_independent(monkeypatch):
    times = np.arange(5.0)
    poses = np.tile(np.eye(4), (5, 1, 1))
    poses[:, 0, 3] = times
    n_reads = []

    def from_dict(cls, pose_data_dict):
        n_reads.append(pose_data_dict)
        return PoseData.from_times_and_poses(times, poses, T_postmultiply=T_BODY_CAM)

    monkeypatch.setattr(data_module, "_POSE_DATA_CACHE", {})
    monkeypatch.setattr(PoseData, "from_dict", classmethod(from_dict))
    pose_data_dict = {"type": "bag", "path": "bag", "topic": "/odom"}

    first = data_module._load_pose_data(pose_data_dict)
    expected = first.pose(2.0).copy()
    # change the first load every way a caller could
    first.positions += 10.0
    first.times += 1.0
    first.T_postmultiply[:3, 3] += 1.0
    first.T_premultiply = 2 * np.eye(4)
    first.set_t0(-5.0)

    second = data_module._load_pose_data(pose_data_dict)
    assert len(n_reads) == 1
    assert second is not first
    np.testing.assert_allclose(second.pose(2.0), expected)
