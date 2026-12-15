"""Exercise planning and the command boundary without hardware."""
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from types import SimpleNamespace

import config
import auto_grasp
from auto_grasp import StableCap, StopRequested, eligible_caps
from grasp_cycle import execute_cycle, plan_cycle, tool_center, grasp_target_base
from cap_vision import detect_caps
from geometry import configured_grasp_rpy, sr3_rpy_to_rotation
from assembly import (assembly_target_base, validate_assembly_config, load_observation_joints,
                      force_guided_middle_insert, update_force_release_detector,
                      calculate_j6_rotation_target, calculate_gripper_relax_target,
                      validate_no_contact_depth, validate_assembly_classes,
                      run_middle_insert_for_assembly, AssemblyHoldError,
                      refine_assembly_target_rgb, initialize_resume_after_middle)
from assembly import _execute as execute_assembly_component
from assembly import initialize_observation_pose
from force_cycle import run_force_test_cycles
from sr3_robot import SR3Robot
from force_io import read_cartesian_force, read_cartesian_wrench


class CycleTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        fine_localization = patch.object(config, "ASSEMBLY_RGB_FINE_LOCALIZATION", 1)
        fine_localization.start()
        self.addCleanup(fine_localization.stop)
        project_patch = patch("assembly.rs.rs2_project_point_to_pixel", return_value=[150., 150.])
        project_patch.start()
        self.addCleanup(project_patch.stop)
        self.robot = Mock()
        self.robot.validate_base_frame.return_value = np.r_[np.zeros(3), np.radians(config.BASE_FRAME_RPY_DEG)]
        compensation = patch.object(config, "GRASP_VERTICAL_COMPENSATION_MM", 0.0)
        compensation.start()
        self.addCleanup(compensation.stop)
        for name in ("GRASP_HORIZONTAL_X_COMPENSATION_MM", "GRASP_HORIZONTAL_Y_COMPENSATION_MM"):
            item = patch.object(config, name, 0.0)
            item.start()
            self.addCleanup(item.stop)
        self.gripper = Mock()
        self.plan = {key: np.arange(6, dtype=float)+n for n, key in enumerate(
            ("pre_grasp", "grasp", "grasp_lift", "pre_place", "place", "place_lift"))}
        self.joints = [0., .1, .2, .3, .4, .5]
        self.robot.move_cartesian_joints.side_effect = lambda p: self.calls.append(("J", p))
        self.robot.move_linear.side_effect = lambda p, s, **kw: self.calls.append(("L", p))
        self.robot.move_joints.side_effect = lambda p: self.calls.append(("joints", p))
        self.gripper.open.side_effect = lambda: self.calls.append(("open", None))
        self.gripper.close.side_effect = lambda: self.calls.append(("close", None)) or {"grip_state": 2}

    def test_six_axis_wrench_reader_preserves_legacy_force_contract(self):
        robot = Mock()
        robot.sdk.PyTypeVectorDouble.side_effect = lambda: Mock(content=Mock(return_value=[1.0, 2.0, 3.0]))
        robot.sdk.FrameType.world = "world"
        fc = Mock()
        legacy = read_cartesian_force(robot, fc)
        sample = read_cartesian_wrench(robot, fc)
        np.testing.assert_allclose(legacy, [1.0, 2.0, 3.0])
        self.assertEqual(sample["frame"], "world")
        np.testing.assert_allclose(sample["force_n"], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(sample["torque_nm"], [1.0, 2.0, 3.0])
        self.assertGreaterEqual(sample["read_duration_s"], 0.0)

    def test_controller_collision_detection_disable_is_explicit_and_checked(self):
        adapter = SR3Robot.__new__(SR3Robot)
        adapter.robot = Mock()
        with patch.object(config, "DISABLE_CONTROLLER_COLLISION_DETECTION", True):
            adapter.configure_collision_detection()
        adapter.robot.disableCollisionDetection.assert_called_once_with({})

        adapter.robot.disableCollisionDetection.side_effect = lambda ec: ec.update(
            {"ec": -1, "message": "rejected"}
        )
        with patch.object(config, "DISABLE_CONTROLLER_COLLISION_DETECTION", True):
            with self.assertRaisesRegex(RuntimeError, "关闭 SR3 控制器碰撞检测失败"):
                adapter.configure_collision_detection()

    def test_detection_filter_selects_configured_class_or_all_classes(self):
        boxes = [
            SimpleNamespace(cls=torch.tensor([0]), xyxy=torch.tensor([[1., 2., 3., 4.]]), conf=torch.tensor([.8])),
            SimpleNamespace(cls=torch.tensor([1]), xyxy=torch.tensor([[5., 6., 7., 8.]]), conf=torch.tensor([.9])),
        ]
        result = SimpleNamespace(names={0: "class_a", 1: "class_b"}, boxes=boxes)
        model = Mock(predict=Mock(return_value=[result]))
        with patch("cap_vision.median_depth_point", return_value=(np.array([.1, .2, .3]), 4)):
            with patch.object(config, "TARGET_CLASS_NAME", "class_a"):
                selected = detect_caps(model, np.zeros((10, 10, 3)), None, None)
            with patch.object(config, "TARGET_CLASS_NAME", None):
                all_classes = detect_caps(model, np.zeros((10, 10, 3)), None, None)
        self.assertEqual([item["name"] for item in selected], ["class_a"])
        self.assertEqual([item["name"] for item in all_classes], ["class_b", "class_a"])

    def test_assembly_clearance_and_visual_support_stack_by_world_z(self):
        with patch.object(config, "ASSEMBLY_RELEASE_CLEARANCE_M", .03):
            self.assertEqual(validate_assembly_config(), .03)
        with patch.object(config, "ASSEMBLY_RELEASE_CLEARANCE_M", -0.01):
            with self.assertRaisesRegex(ValueError, "大于或等于 0"):
                validate_assembly_config()
        world_base = Rotation.from_euler("xyz", config.BASE_FRAME_RPY_DEG, degrees=True).as_matrix()
        base_pose = np.r_[np.zeros(3), np.radians(config.BASE_FRAME_RPY_DEG)]
        support_surface = np.array([.1, .2, .3])
        with patch.object(config, "ASSEMBLY_HORIZONTAL_X_OFFSET_MM", 0.0), \
             patch.object(config, "ASSEMBLY_HORIZONTAL_Y_OFFSET_MM", 0.0):
            target = assembly_target_base(support_surface, .025, base_pose)
        np.testing.assert_allclose(world_base @ (target-support_surface), [0, 0, .025], atol=1e-10)

    def test_assembly_rgb_refinement_uses_local_aligned_depth_at_head_pixel(self):
        camera = Mock()
        depth_frame = Mock()
        camera.aligned_depth_intrinsics = object()
        camera.get_frames.return_value = (np.zeros((480, 848, 3), dtype=np.uint8), depth_frame, None)
        robot = Mock()
        robot.get_pose_rpy.return_value = np.zeros(6)
        robot.validate_base_frame.return_value = np.zeros(6)
        plan = {
            "assembly_support_surface_base": np.array([.10, .20, .30]),
            "place": np.array([.10, .20, .30, 0., 0., 0.]),
            "pre_place": np.array([.10, .20, .36, 0., 0., 0.]),
            "place_lift": np.array([.10, .20, .36, 0., 0., 0.]),
        }
        detection = {
            "bbox": [100., 100., 200., 200.],
            "point_camera": np.array([.4, .5, .6]),
            "valid_depth_count": 30,
        }
        target_point_camera = np.array([.11, .22, .41])
        body_point_camera = np.array([.10, .20, .37])
        with TemporaryDirectory() as temp_dir, \
             patch.object(config, "DATA_DIR", Path(temp_dir)), \
             patch.object(config, "ASSEMBLY_RGB_FINE_ACCEPT_ERROR_MM", 50.0), \
             patch("assembly.detect_caps", return_value=[detection]) as detect, \
             patch("assembly.refine_white_part_head_center_rgb", return_value=(150., 150., None)), \
             patch("assembly.refine_white_part_center_rgb", return_value=(145., 145., None)), \
             patch("assembly.median_depth_point", side_effect=[
                 (target_point_camera, 12), (body_point_camera, 12),
             ]) as sample_depth, \
             patch("assembly._assembly_xy_offset_base", return_value=np.array([.003, -.002, 0.])) as trim, \
             patch("assembly.camera_point_to_base", return_value=np.array([.11, .22, .31])) as transform:
            result = refine_assembly_target_rgb(
                robot, camera, Mock(), plan, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )

        detect.assert_called_once()
        self.assertIs(detect.call_args.args[2], depth_frame)
        self.assertEqual(sample_depth.call_count, 2)
        self.assertEqual(sample_depth.call_args_list[0].args[2], [144, 144, 156, 156])
        self.assertEqual(sample_depth.call_args_list[1].args[2], [139, 139, 151, 151])
        trim.assert_called_once()
        np.testing.assert_allclose(trim.call_args.args[0], np.zeros(6))
        self.assertEqual(
            trim.call_args.args[1:],
            (
                config.ASSEMBLY_RGB_FINE_X_COMPENSATION_MM,
                config.ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM,
            ),
        )
        np.testing.assert_allclose(transform.call_args.args[0], target_point_camera)
        np.testing.assert_allclose(result, [.013, .018, 0.])
        np.testing.assert_allclose(plan["place"][:3], [.113, .218, .30])
        robot.move_cartesian_joints.assert_called_once()

    def test_assembly_rgb_refinement_numeric_switch_zero_skips_camera_and_motion(self):
        camera = Mock()
        robot = Mock()
        with patch.object(config, "ASSEMBLY_RGB_FINE_LOCALIZATION", 0):
            result = refine_assembly_target_rgb(
                robot, camera, Mock(), {}, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )
        np.testing.assert_array_equal(result, np.zeros(2))
        camera.get_frames.assert_not_called()
        robot.move_cartesian_joints.assert_not_called()

    def test_assembly_rgb_refinement_retries_with_fallback_confidence_after_miss(self):
        camera = Mock()
        camera.aligned_depth_intrinsics = object()
        camera.get_frames.return_value = (np.zeros((480, 848, 3), dtype=np.uint8), Mock(), None)
        robot = Mock()
        robot.get_pose_rpy.return_value = np.zeros(6)
        robot.validate_base_frame.return_value = np.zeros(6)
        plan = {
            "assembly_support_surface_base": np.array([.10, .20, .30]),
            "place": np.array([.10, .20, .30, 0., 0., 0.]),
            "pre_place": np.array([.10, .20, .36, 0., 0., 0.]),
            "place_lift": np.array([.10, .20, .36, 0., 0., 0.]),
        }
        detection = {
            "bbox": [100., 100., 200., 200.],
            "confidence": .0398,
            "point_camera": np.array([.4, .5, .6]),
            "valid_depth_count": 30,
        }
        with TemporaryDirectory() as temp_dir, \
             patch.object(config, "DATA_DIR", Path(temp_dir)), \
             patch.object(config, "ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE", .005), \
             patch("assembly.detect_caps", side_effect=[[], [detection]]) as detect, \
             patch("assembly.refine_white_part_head_center_rgb", return_value=(150., 150., None)), \
             patch("assembly.refine_white_part_center_rgb", return_value=(145., 145., None)), \
             patch("assembly.median_depth_point", side_effect=[(None, 1), (np.array([.4, .5, .6]), 12)]), \
             patch("assembly.camera_point_to_base", return_value=np.array([.11, .22, .31])):
            refine_assembly_target_rgb(
                robot, camera, Mock(), plan, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )

        self.assertEqual(detect.call_count, 2)
        self.assertEqual(detect.call_args_list[0].kwargs["confidence"], config.ASSEMBLY_RGB_FINE_DETECTION_CONFIDENCE)
        self.assertEqual(detect.call_args_list[1].kwargs["confidence"], .005)

    def test_assembly_rgb_refinement_accepts_cross_class_candidate_after_rgb_shape_validation(self):
        camera = Mock()
        camera.aligned_depth_intrinsics = object()
        camera.get_frames.return_value = (np.zeros((480, 848, 3), dtype=np.uint8), Mock(), None)
        robot = Mock()
        robot.get_pose_rpy.return_value = np.zeros(6)
        robot.validate_base_frame.return_value = np.zeros(6)
        plan = {
            "assembly_support_surface_base": np.array([.10, .20, .30]),
            "place": np.array([.10, .20, .30, 0., 0., 0.]),
            "pre_place": np.array([.10, .20, .36, 0., 0., 0.]),
            "place_lift": np.array([.10, .20, .36, 0., 0., 0.]),
        }
        cross_class_candidate = {
            "name": "上",
            "bbox": [100., 100., 200., 200.],
            "confidence": .0238,
            "point_camera": np.array([.4, .5, .6]),
            "valid_depth_count": 30,
        }
        with TemporaryDirectory() as temp_dir, \
             patch.object(config, "DATA_DIR", Path(temp_dir)), \
             patch.object(config, "ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE", .005), \
             patch.object(config, "ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE", .001), \
             patch("assembly.detect_caps", side_effect=[[], [], [cross_class_candidate]]) as detect, \
             patch("assembly.refine_white_part_head_center_rgb", return_value=(150., 150., None)), \
             patch("assembly.refine_white_part_center_rgb", return_value=(145., 145., None)), \
             patch("assembly.median_depth_point", side_effect=[(None, 1), (np.array([.4, .5, .6]), 12)]), \
             patch("assembly.camera_point_to_base", return_value=np.array([.11, .22, .31])):
            refine_assembly_target_rgb(
                robot, camera, Mock(), plan, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )

        self.assertEqual(detect.call_count, 3)
        self.assertIsNone(detect.call_args.kwargs["target_class_name"])
        self.assertEqual(detect.call_args.kwargs["confidence"], .001)

    def test_assembly_rgb_refinement_uses_local_white_rgb_roi_if_yolo_misses(self):
        camera = Mock()
        camera.aligned_depth_intrinsics = object()
        camera.get_frames.return_value = (np.zeros((480, 848, 3), dtype=np.uint8), Mock(), None)
        robot = Mock()
        robot.get_pose_rpy.return_value = np.zeros(6)
        robot.validate_base_frame.return_value = np.zeros(6)
        plan = {
            "assembly_support_surface_base": np.array([.10, .20, .30]),
            "place": np.array([.10, .20, .30, 0., 0., 0.]),
            "pre_place": np.array([.10, .20, .36, 0., 0., 0.]),
            "place_lift": np.array([.10, .20, .36, 0., 0., 0.]),
        }
        head_pixel_center = (150., 150., None)
        body_pixel_center = (145., 145., None)
        head_point_camera = np.array([.4, .5, .6])
        with TemporaryDirectory() as temp_dir, \
             patch.object(config, "DATA_DIR", Path(temp_dir)), \
             patch.object(config, "ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX", 120), \
             patch("assembly.detect_caps", side_effect=[[], [], []]) as detect, \
             patch("assembly.rs.rs2_project_point_to_pixel", return_value=[150., 150.]), \
             patch("assembly.refine_white_part_head_center_rgb", return_value=head_pixel_center) as head_rgb, \
             patch("assembly.refine_white_part_center_rgb", return_value=body_pixel_center) as body_rgb, \
             patch("assembly.median_depth_point", side_effect=[
                 (head_point_camera, 12), (None, 1),
             ]), \
             patch("assembly.camera_point_to_base", return_value=np.array([.11, .22, .31])):
            refine_assembly_target_rgb(
                robot, camera, Mock(), plan, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )
        self.assertEqual(detect.call_count, 3)
        self.assertIsNone(detect.call_args_list[2].kwargs["target_class_name"])
        head_rgb.assert_called_once()
        body_rgb.assert_called_once()
        self.assertEqual(head_rgb.call_args.args[1], [30., 30., 270., 270.])
        self.assertEqual(body_rgb.call_args.args[1], [30., 30., 270., 270.])

    def test_assembly_rgb_refinement_uses_body_center_depth_when_head_is_sparse(self):
        camera = Mock()
        camera.aligned_depth_intrinsics = object()
        camera.get_frames.return_value = (np.zeros((480, 848, 3), dtype=np.uint8), Mock(), None)
        robot = Mock()
        robot.get_pose_rpy.return_value = np.zeros(6)
        robot.validate_base_frame.return_value = np.zeros(6)
        plan = {
            "assembly_support_surface_base": np.array([.10, .20, .30]),
            "place": np.array([.10, .20, .30, 0., 0., 0.]),
            "pre_place": np.array([.10, .20, .36, 0., 0., 0.]),
            "place_lift": np.array([.10, .20, .36, 0., 0., 0.]),
        }
        part_point_camera = np.array([.4, .5, .6])
        body_point_camera = np.array([.11, .22, .41])
        detection = {"bbox": [100., 100., 200., 200.],
                     "point_camera": part_point_camera, "valid_depth_count": 30}
        with TemporaryDirectory() as temp_dir, \
             patch.object(config, "DATA_DIR", Path(temp_dir)), \
             patch("assembly.detect_caps", return_value=[detection]), \
             patch("assembly.refine_white_part_head_center_rgb", return_value=(150., 150., None)), \
             patch("assembly.refine_white_part_center_rgb", return_value=(145., 145., None)), \
             patch("assembly.median_depth_point", side_effect=[
                 (None, 2), (body_point_camera, 12),
             ]), \
             patch("assembly.camera_point_to_base", return_value=np.array([.11, .22, .31])) as transform:
            refine_assembly_target_rgb(
                robot, camera, Mock(), plan, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )

        np.testing.assert_allclose(transform.call_args.args[0], body_point_camera)

    def test_assembly_rgb_refinement_falls_back_to_detector_depth_if_local_depth_is_sparse(self):
        camera = Mock()
        camera.aligned_depth_intrinsics = object()
        camera.get_frames.return_value = (np.zeros((480, 848, 3), dtype=np.uint8), Mock(), None)
        robot = Mock()
        robot.get_pose_rpy.return_value = np.zeros(6)
        robot.validate_base_frame.return_value = np.zeros(6)
        plan = {
            "assembly_support_surface_base": np.array([.10, .20, .30]),
            "place": np.array([.10, .20, .30, 0., 0., 0.]),
            "pre_place": np.array([.10, .20, .36, 0., 0., 0.]),
            "place_lift": np.array([.10, .20, .36, 0., 0., 0.]),
        }
        detector_point_camera = np.array([.4, .5, .6])
        detection = {"bbox": [100., 100., 200., 200.],
                     "point_camera": detector_point_camera, "valid_depth_count": 30}
        with TemporaryDirectory() as temp_dir, \
             patch.object(config, "DATA_DIR", Path(temp_dir)), \
             patch("assembly.detect_caps", return_value=[detection]), \
             patch("assembly.refine_white_part_head_center_rgb", return_value=(150., 150., None)), \
             patch("assembly.refine_white_part_center_rgb", return_value=(145., 145., None)), \
             patch("assembly.median_depth_point", side_effect=[(None, 2), (None, 2)]), \
             patch("assembly.camera_point_to_base", return_value=np.array([.11, .22, .31])) as transform:
            refine_assembly_target_rgb(
                robot, camera, Mock(), plan, np.eye(4), np.zeros(6), config.ASSEMBLY_BASE_CLASS,
            )

        np.testing.assert_allclose(transform.call_args.args[0], detector_point_camera)

    def test_assembly_classes_must_exist_in_detector_model(self):
        validate_assembly_classes({0: config.ASSEMBLY_BASE_CLASS,
                                   1: config.ASSEMBLY_MID_CLASS,
                                   2: config.ASSEMBLY_TOP_CLASS})
        with self.assertRaisesRegex(ValueError, "不在当前检测模型类别中"):
            validate_assembly_classes(["unexpected"])

    def test_assembly_force_parameters_validate_thresholds_and_j6_rotation_setting(self):
        with patch.object(config, "ASSEMBLY_CONTACT_FORCE_N", 5.0), \
             patch.object(config, "ASSEMBLY_RELEASE_FORCE_N", 2.5), \
             patch.object(config, "ASSEMBLY_J6_ROTATION_DEG", 180.0):
            validate_assembly_config()
        with patch.object(config, "ASSEMBLY_CONTACT_FORCE_N", 5.0), \
             patch.object(config, "ASSEMBLY_RELEASE_FORCE_N", 20.0):
            with self.assertRaisesRegex(ValueError, "撤力阈值"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_J6_ROTATION_DEG", -1.0):
            validate_assembly_config()
        with patch.object(config, "ASSEMBLY_J6_ROTATION_DEG", 0.0):
            with self.assertRaisesRegex(ValueError, "J6 搜索角度"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N", -1.0):
            with self.assertRaisesRegex(ValueError, "力基线波动告警阈值"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_TOP_CLASS", config.ASSEMBLY_BASE_CLASS):
            with self.assertRaisesRegex(ValueError, "三个装配类别必须互不相同"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM", 0.0):
            with self.assertRaisesRegex(ValueError, "最大搜索距离必须大于 0"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_RGB_FINE_VIEW_LIFT_MM", -1.0):
            with self.assertRaisesRegex(ValueError, "观察位抬升距离不能为负"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE", .10):
            with self.assertRaisesRegex(ValueError, "兜底置信度"):
                validate_assembly_config()
        with patch.object(config, "ASSEMBLY_RGB_FINE_LOCALIZATION", 2):
            with self.assertRaisesRegex(ValueError, "只能设置为 1"):
                validate_assembly_config()

    def test_force_release_uses_sustained_low_force_even_without_single_sample_drop(self):
        state = {
            "last_force": 10.0,
            "peak_force": 10.0,
            "release_armed": True,
            "low_since": None,
        }
        with patch.object(config, "ASSEMBLY_RELEASE_FORCE_N", 2.5), \
             patch.object(config, "ASSEMBLY_RELEASE_HOLD_S", 0.3), \
             patch.object(config, "ASSEMBLY_FORCE_DROP_DELTA_N", 20.0):
            released, sudden, _ = update_force_release_detector(state, 2.4, 1.0)
            self.assertFalse(released)
            self.assertFalse(sudden)
            released, sudden, _ = update_force_release_detector(state, 2.1, 1.2)
            self.assertFalse(released)
            self.assertFalse(sudden)
            released, sudden, _ = update_force_release_detector(state, 1.9, 1.31)
            self.assertTrue(released)

    def test_low_force_at_rotation_start_does_not_fake_release_before_contact_load(self):
        state = {"last_force": 2.17, "peak_force": 2.17, "low_since": None}
        with patch.object(config, "ASSEMBLY_CONTACT_FORCE_N", 8.0), \
             patch.object(config, "ASSEMBLY_RELEASE_FORCE_N", 2.5), \
             patch.object(config, "ASSEMBLY_RELEASE_HOLD_S", 0.3), \
             patch.object(config, "ASSEMBLY_FORCE_DROP_DELTA_N", 20.0):
            for now in (0.0, 0.1, 0.2, 0.31, 0.5):
                released, sudden, peak = update_force_release_detector(state, 2.17, now)
                self.assertFalse(released)
                self.assertFalse(sudden)
                self.assertEqual(peak, 2.17)
                self.assertFalse(state["release_armed"])

    def test_no_contact_success_requires_configured_depth_past_visual_place(self):
        with patch.object(config, "ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM", 15.0):
            with self.assertRaisesRegex(RuntimeError, "未达到无接触判定深度"):
                validate_no_contact_depth(10.0)
            validate_no_contact_depth(15.0)

    def test_force_release_stops_on_30n_drop_even_if_force_is_not_near_zero(self):
        state = {"last_force": 87.48, "low_since": None}
        with patch.object(config, "ASSEMBLY_RELEASE_FORCE_N", 2.5), \
             patch.object(config, "ASSEMBLY_RELEASE_HOLD_S", 0.3), \
             patch.object(config, "ASSEMBLY_FORCE_DROP_DELTA_N", 30.0):
            released, sudden, previous = update_force_release_detector(state, 22.62, 10.0)
            self.assertFalse(released)
            self.assertFalse(sudden)
            released, sudden, previous = update_force_release_detector(state, 22.0, 10.1)
        self.assertTrue(released)
        self.assertTrue(sudden)
        self.assertEqual(previous, 87.48)

    def test_force_release_detects_drop_from_peak_across_gradual_samples(self):
        state = {"last_force": 40.0, "low_since": None}
        with patch.object(config, "ASSEMBLY_RELEASE_FORCE_N", 2.5), \
             patch.object(config, "ASSEMBLY_RELEASE_HOLD_S", 0.3), \
             patch.object(config, "ASSEMBLY_FORCE_DROP_DELTA_N", 20.0):
            for now, force in enumerate((36.0, 31.0, 24.0, 10.0), start=1):
                released, sudden, peak = update_force_release_detector(state, force, float(now))
                self.assertFalse(released)
                self.assertFalse(sudden)
                self.assertEqual(peak, 40.0)
            released, sudden, peak = update_force_release_detector(state, 8.0, 5.0)
        self.assertTrue(released)
        self.assertTrue(sudden)
        self.assertEqual(peak, 40.0)

    def test_j6_rotation_target_supports_specified_angle_and_joint_limit(self):
        start = np.deg2rad(170.0)
        limits = np.deg2rad([-270.0, 270.0])
        target, label = calculate_j6_rotation_target(start, 1, 45.0, limits, 5.0)
        self.assertAlmostEqual(np.degrees(target), 215.0)
        self.assertIn("指定转角", label)

        target, label = calculate_j6_rotation_target(start, 1, -1.0, limits, 5.0)
        self.assertAlmostEqual(np.degrees(target), 265.0)
        self.assertIn("软限位余量位置", label)

        target, label = calculate_j6_rotation_target(start, 1, 250.0, limits, 5.0)
        self.assertAlmostEqual(np.degrees(target), 265.0)
        self.assertIn("超出余量", label)

        target, label = calculate_j6_rotation_target(
            -np.deg2rad(170.0), -1, -1.0, limits, 5.0,
        )
        self.assertAlmostEqual(np.degrees(target), -265.0)
        self.assertIn("软限位余量位置", label)

        with self.assertRaisesRegex(RuntimeError, "软限位"):
            calculate_j6_rotation_target(start, 1, -1.0, [0.0, 0.0], 5.0)

    def test_gripper_relax_target_opens_one_percent_from_live_position(self):
        self.assertEqual(calculate_gripper_relax_target(32, 1.0), 42)
        self.assertEqual(calculate_gripper_relax_target(998, 1.0), 1000)

    def test_assembly_horizontal_offsets_move_release_center_on_jaw_axes(self):
        world_base = Rotation.from_euler("xyz", config.BASE_FRAME_RPY_DEG, degrees=True).as_matrix()
        base_pose = np.r_[np.zeros(3), np.radians(config.BASE_FRAME_RPY_DEG)]
        tool_rotation = world_base @ sr3_rpy_to_rotation(configured_grasp_rpy())
        opening = tool_rotation[:, "xyz".index(config.GRIPPER_FINGER_TOOL_AXIS)]
        opening[2] = 0.0
        opening /= np.linalg.norm(opening)
        perpendicular = np.cross([0., 0., 1.], opening)
        surface = np.array([.1, .2, .3])
        with patch.object(config, "ASSEMBLY_HORIZONTAL_X_OFFSET_MM", 4.0), \
             patch.object(config, "ASSEMBLY_HORIZONTAL_Y_OFFSET_MM", -2.0):
            target = assembly_target_base(surface, .03, base_pose)
        actual_world = world_base @ (target-surface)
        expected_world = opening*.004 - perpendicular*.002 + np.array([0., 0., .03])
        np.testing.assert_allclose(actual_world, expected_world, atol=1e-10)

    def test_assembly_continues_when_gripper_reaches_close_position_but_object_is_physically_held(self):
        gripper = Mock()
        gripper.open.return_value = {}
        gripper.close.return_value = {"grip_state": 1, "position_per_mille": 32}
        plan = {key: np.zeros(6) for key in ("pre_grasp", "grasp", "grasp_lift", "pre_place", "place", "place_lift")}
        state = execute_assembly_component(self.robot, gripper, plan, self.joints, lambda: None)
        self.assertEqual(state["grip_state"], 1)
        self.assertEqual(self.robot.move_linear.call_count, 4)
        self.assertIn(("joints", self.joints), self.calls)

    def test_assembly_force_release_success_opens_gripper_and_continues_to_upper_part(self):
        plan = {key: value.copy() if isinstance(value, np.ndarray) else value
                for key, value in self.plan.items()}
        plan["force_guided_insert"] = True
        with patch("assembly.calibrate_force_sensor_with_toolset_load"), \
             patch("assembly.force_guided_middle_insert", side_effect=lambda robot, p, checkpoint, **kwargs: p.update(
                 insert_mode="force_drop_during_continuous_j6", insert_depth_mm=7.9,
                 insert_j6_rotation_deg=166.9,
             )) as insertion:
            state = execute_assembly_component(
                self.robot, self.gripper, plan, self.joints, lambda: None,
            )
        self.assertEqual(state["grip_state"], 2)
        self.assertEqual([call[0] for call in self.calls],
                         ["open", "J", "L", "close", "L", "joints", "J", "open", "L", "joints"])
        self.assertEqual(self.gripper.open.call_count, 2)
        self.assertTrue(plan["insertion_verified"])
        self.assertEqual(plan["insertion_state"], "SUCCESS")
        self.assertEqual(plan["insertion_result"], "force_release_confirmed")
        insertion.assert_called_once_with(
            self.robot, plan, unittest.mock.ANY,
            gripper=self.gripper,
            downward_force_n=config.ASSEMBLY_DOWNWARD_FORCE_N,
            calibrate_sensor=False,
        )

    def test_assembly_no_contact_result_keeps_gripper_closed(self):
        robot = Mock()
        robot.robot.stop.return_value = None
        plan = {"insert_mode": "no_contact_depth_reached", "insert_depth_mm": 10.0}
        with patch("assembly.force_guided_middle_insert", side_effect=lambda r, p, checkpoint, **kwargs: p.update(plan)):
            with self.assertRaisesRegex(AssemblyHoldError, "不能证明中件已进入下件"):
                run_middle_insert_for_assembly(robot, plan, lambda: None)
        robot.robot.stop.assert_called_once()
        self.assertFalse(plan["insertion_verified"])
        self.assertEqual(plan["insertion_state"], "SAFE_HOLD")

    def test_assembly_failed_insert_stops_and_propagates_without_verification(self):
        robot = Mock()
        robot.robot.stop.return_value = None
        plan = {}
        failure = RuntimeError("force read failed")
        with patch("assembly.force_guided_middle_insert", side_effect=failure):
            with self.assertRaisesRegex(RuntimeError, "force read failed"):
                run_middle_insert_for_assembly(robot, plan, lambda: None)
        robot.robot.stop.assert_called_once()
        self.assertEqual(plan["insertion_result"], "failed")
        self.assertEqual(plan["insertion_state"], "SAFE_HOLD")

    def test_assembly_stops_when_gripper_reports_dropped_object(self):
        gripper = Mock()
        gripper.open.return_value = {}
        gripper.close.return_value = {"grip_state": 3, "position_per_mille": 32}
        plan = {key: np.zeros(6) for key in ("pre_grasp", "grasp", "grasp_lift", "pre_place", "place", "place_lift")}
        with self.assertRaisesRegex(RuntimeError, "组件已掉落"):
            execute_assembly_component(self.robot, gripper, plan, self.joints, lambda: None)
        self.assertEqual(self.robot.move_linear.call_count, 1)  # only the descent before close

    def test_assembly_start_returns_to_recorded_view_pose_then_opens_gripper(self):
        sequence = []
        robot = Mock()
        gripper = Mock()
        robot.move_joints.side_effect = lambda joints: sequence.append(("move", joints))
        gripper.open.side_effect = lambda: sequence.append(("open", None))
        start_joints = [0.1] * 6
        initialize_observation_pose(robot, gripper, start_joints)
        self.assertEqual(sequence, [("move", start_joints), ("open", None)])

    def test_resume_after_middle_opens_at_insertion_then_retracts_and_returns_to_view(self):
        sequence = []
        robot = Mock()
        gripper = Mock()
        current_pose = np.array([.1, .2, .3, 0., 0., 0.])
        retreat_pose = np.array([.1, .2, .36, 0., 0., 0.])
        start_joints = [.1] * 6
        robot.get_pose_rpy.return_value = current_pose
        robot.offset_pose_world_z.return_value = retreat_pose
        gripper.open.side_effect = lambda: sequence.append(("open", None)) or {"grip_state": 1}
        robot.move_linear.side_effect = lambda pose, speed: sequence.append(("lift", pose, speed))
        robot.move_joints.side_effect = lambda joints: sequence.append(("return", joints))

        state = initialize_resume_after_middle(robot, gripper, start_joints, lambda: None)

        self.assertEqual(state["grip_state"], 1)
        robot.offset_pose_world_z.assert_called_once_with(current_pose, config.AUTO_PLACE_LIFT_M)
        self.assertEqual(sequence[0], ("open", None))
        self.assertEqual(sequence[1], ("lift", retreat_pose, config.AUTO_PLACE_LIFT_SPEED_MM_S))
        self.assertEqual(sequence[2], ("return", start_joints))

    def test_assembly_loads_saved_auto_grasp_observation_joints(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "auto_start_pose.json"
            path.write_text('{"joints_rad": [0, 1, 2, 3, 4, 5]}', encoding="utf-8")
            self.assertEqual(load_observation_joints(path), [0., 1., 2., 3., 4., 5.])
            path.write_text('{"joints_rad": [0, 1]}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "6 个有限弧度值"):
                load_observation_joints(path)

    def test_force_cycle_loop_repeats_and_returns_to_a_after_each_insert(self):
        robot = Mock()
        robot.sdk.PowerState.on = "on"
        robot.sdk.OperateMode.automatic = "automatic"
        robot.sdk.OperationState.idle = "idle"
        robot.robot.powerState.return_value = "on"
        robot.robot.operateMode.return_value = "automatic"
        robot.robot.operationState.return_value = "idle"
        joints = [0.1] * 6
        calls = []

        def insertion(current_robot, plan):
            calls.append("insert")
            plan.update(insert_mode="test", insert_depth_mm=20.0, insert_j6_rotation_deg=42.0)

        run_force_test_cycles(robot, joints, max_cycles=2, insertion=insertion)
        self.assertEqual(calls, ["insert", "insert"])
        self.assertEqual(robot.move_joints.call_args_list, [unittest.mock.call(joints)] * 2)

    def test_cycle_returns_exact_joints_and_releases_only_at_place(self):
        execute_cycle(self.robot, self.gripper, self.plan, self.joints, lambda: None)
        self.assertEqual([c[0] for c in self.calls],
                         ["open", "J", "L", "close", "L", "joints", "J", "L", "open", "L", "joints"])
        self.assertIs(self.calls[7][1], self.plan["place"])
        self.assertIs(self.calls[4][1], self.plan["grasp_lift"])
        self.assertIs(self.calls[9][1], self.plan["place_lift"])
        self.assertIs(self.calls[-1][1], self.joints)

    def test_stop_at_every_step_prevents_all_following_commands(self):
        for stop_at in range(1, 13):
            with self.subTest(stop_at=stop_at):
                self.calls.clear()
                checks = 0

                def checkpoint():
                    nonlocal checks
                    checks += 1
                    if checks == stop_at:
                        raise StopRequested

                with self.assertRaises(StopRequested):
                    execute_cycle(self.robot, self.gripper, self.plan, self.joints, checkpoint)
                self.assertEqual(len(self.calls), stop_at-1)

    def test_failure_after_closing_does_not_open_or_recover(self):
        def move(p, speed):
            self.calls.append(("L", p))
            if p is self.plan["grasp_lift"]:
                raise RuntimeError("controller error")
        self.robot.move_linear.side_effect = move
        with self.assertRaisesRegex(RuntimeError, "controller error"):
            execute_cycle(self.robot, self.gripper, self.plan, self.joints, lambda: None)
        self.assertEqual(self.gripper.open.call_count, 1)
        self.robot.move_joints.assert_not_called()

    def test_vertical_plan_uses_world_z_on_tilted_base(self):
        world_base = Rotation.from_euler("xyz", config.BASE_FRAME_RPY_DEG, degrees=True).as_matrix()
        self.robot.offset_pose_world_z.side_effect = lambda p, h: np.r_[p[:3]+world_base.T @ [0, 0, h], p[3:]]
        point = np.array([.1, .2, .4])
        plan = plan_cycle(self.robot, point, np.zeros(6), np.eye(4), np.ones(6)*.1)
        np.testing.assert_allclose(tool_center(plan["grasp"]), point, atol=1e-10)
        rise = world_base @ (plan["pre_grasp"][:3]-plan["grasp"][:3])
        np.testing.assert_allclose(rise, [0, 0, config.AUTO_GRASP_APPROACH_M], atol=1e-10)
        lift = world_base @ (plan["grasp_lift"][:3]-plan["grasp"][:3])
        np.testing.assert_allclose(lift, [0, 0, config.AUTO_GRASP_LIFT_M], atol=1e-10)
        place_lift = world_base @ (plan["place_lift"][:3]-plan["place"][:3])
        np.testing.assert_allclose(place_lift, [0, 0, config.AUTO_PLACE_LIFT_M], atol=1e-10)
        approach = world_base @ Rotation.from_euler("xyz", plan["grasp"][3:]).as_matrix()[:, 2]
        self.assertGreater(float(approach @ [0, 0, -1]), .999)

    def test_180_degree_tool_axis_offset_flips_jaws_without_tilting_approach(self):
        self.robot.offset_pose_world_z.side_effect = lambda p, h: np.r_[p[:3]+[0, 0, h], p[3:]]
        with patch.object(config, "GRASP_TOOL_Z_ROTATION_DEG", 180.0):
            plan = plan_cycle(self.robot, np.array([.1, .2, .4]), np.zeros(6), np.eye(4), np.ones(6)*.1)
        actual = sr3_rpy_to_rotation(plan["grasp"][3:])
        base = sr3_rpy_to_rotation(config.VERTICAL_GRASP_RPY)
        np.testing.assert_allclose(actual[:, 2], base[:, 2], atol=1e-10)
        np.testing.assert_allclose(actual[:, 0], -base[:, 0], atol=1e-10)
        np.testing.assert_allclose(actual[:, 1], -base[:, 1], atol=1e-10)
        np.testing.assert_allclose(tool_center(plan["grasp"]), [.1, .2, .4], atol=1e-10)

    def test_invalid_and_already_placed_caps_are_excluded(self):
        place = np.zeros(6)
        placed = {"point_camera": tool_center(place)}
        other = {"point_camera": np.array([.4, .3, .5])}
        self.assertEqual(eligible_caps([{"point_camera": None}, placed, other], np.zeros(6), np.eye(4), place), [other])

    def test_compensation_sign_and_mm_units_on_tilted_base(self):
        base = self.robot.validate_base_frame()
        rotation = Rotation.from_euler("xyz", base[3:]).as_matrix()
        point = np.array([.1, .2, .4])
        baseline = grasp_target_base(point, np.zeros(6), np.eye(4), base)
        for mm in (-10.0, 0.0, 10.0):
            with self.subTest(mm=mm), patch.object(config, "GRASP_VERTICAL_COMPENSATION_MM", mm):
                target = grasp_target_base(point, np.zeros(6), np.eye(4), base)
                np.testing.assert_allclose(rotation @ (target-baseline), [0, 0, -mm/1000], atol=1e-10)
                place = np.ones(6)*.1
                self.robot.offset_pose_world_z.side_effect = lambda p, h: np.r_[p[:3]+rotation.T @ [0, 0, h], p[3:]]
                plan = plan_cycle(self.robot, point, np.zeros(6), np.eye(4), place)
                np.testing.assert_allclose(tool_center(plan["grasp"]), target, atol=1e-10)
                np.testing.assert_array_equal(plan["place"], place)

    def test_horizontal_compensation_tracks_jaw_opening_axes(self):
        base = self.robot.validate_base_frame()
        base_rotation = Rotation.from_euler("xyz", base[3:]).as_matrix()
        tool_rotation_base = sr3_rpy_to_rotation(configured_grasp_rpy())
        opening = base_rotation @ tool_rotation_base[:, "xyz".index(config.GRIPPER_FINGER_TOOL_AXIS)]
        opening[2] = 0.0
        opening /= np.linalg.norm(opening)
        perpendicular = np.cross([0.0, 0.0, 1.0], opening)
        point = np.array([.1, .2, .4])
        baseline = grasp_target_base(point, np.zeros(6), np.eye(4), base)
        with patch.object(config, "GRASP_HORIZONTAL_X_COMPENSATION_MM", 12.0), \
             patch.object(config, "GRASP_HORIZONTAL_Y_COMPENSATION_MM", -7.0):
            target = grasp_target_base(point, np.zeros(6), np.eye(4), base)
        world_delta = base_rotation @ (target-baseline)
        expected = opening*.012 - perpendicular*.007
        np.testing.assert_allclose(world_delta, expected, atol=1e-10)

    def test_each_linear_stage_uses_its_own_configured_speed(self):
        with patch.object(config, "AUTO_APPROACH_SPEED_MM_S", 11), \
             patch.object(config, "AUTO_LIFT_SPEED_MM_S", 22), \
             patch.object(config, "AUTO_PLACE_SPEED_MM_S", 33), \
             patch.object(config, "AUTO_PLACE_LIFT_SPEED_MM_S", 44):
            execute_cycle(self.robot, self.gripper, self.plan, self.joints, lambda: None)
        self.assertEqual([call.args[1] for call in self.robot.move_linear.call_args_list], [11, 22, 33, 44])

    def test_joint_return_command_uses_scaled_speed_without_joint_speed_override(self):
        from sr3_robot import SR3Robot
        robot = SR3Robot.__new__(SR3Robot)
        robot.get_joints = Mock(return_value=[0.] * 6)
        robot.sdk = Mock()
        robot.sdk.JointPosition.side_effect = lambda p: p
        robot.sdk.MoveAbsJCommand.side_effect = lambda *args: Mock(args=args)
        robot._append_and_start = Mock()
        target = [0.1] * 6
        with patch.object(config, "LINEAR_SPEED_MM_S", 500), patch.object(config, "MOVEJ_USE_JOINT_SPEED", False):
            SR3Robot.move_joints(robot, target)
        command = robot._append_and_start.call_args.args[0]
        self.assertEqual(command.args, (target, 500, 0.0))
        self.assertNotIn("jointSpeed", command.__dict__)

    def test_small_j6_steps_can_override_general_joint_skip_tolerance(self):
        from sr3_robot import SR3Robot
        robot = SR3Robot.__new__(SR3Robot)
        robot.get_joints = Mock(return_value=[0.] * 6)
        robot.sdk = Mock()
        robot.sdk.JointPosition.side_effect = lambda p: p
        robot.sdk.MoveAbsJCommand.side_effect = lambda *args: Mock(args=args)
        robot._append_and_start = Mock()
        target = [0.] * 6
        target[5] = np.deg2rad(1.0)
        with patch.object(config, "LINEAR_SPEED_MM_S", 500), patch.object(config, "MOVEJ_USE_JOINT_SPEED", False):
            SR3Robot.move_joints(robot, target, speed_percent=5.0, position_tolerance_rad=1e-4)
        robot._append_and_start.assert_called_once()
        self.assertEqual(robot._append_and_start.call_args.kwargs["joint_tolerance_rad"], 1e-4)
        command = robot._append_and_start.call_args.args[0]
        self.assertAlmostEqual(command.args[0][5], np.deg2rad(1.0))
        self.assertAlmostEqual(command.jointSpeed, .05)

    def test_motion_wait_can_finish_when_force_monitor_stops_before_target(self):
        from sr3_robot import SR3Robot
        robot = SR3Robot.__new__(SR3Robot)
        raw_robot = Mock()
        raw_robot.operationState.return_value = "idle"
        raw_robot.operationState.side_effect = None
        robot._require_robot = Mock(return_value=raw_robot)
        robot.pump = Mock()
        motion_checks = []
        robot.motion_callback = lambda: motion_checks.append("checked")
        robot._motion_event_error = Mock(return_value=None)
        robot._last_motion_event = None
        robot.sdk = Mock()
        robot.sdk.OperationState.idle = "idle"
        robot.get_joints = Mock(return_value=[0.] * 6)  # stopped before the distant target
        SR3Robot.wait_until_target(
            robot,
            "command-id",
            target_joints=[1.] * 6,
            stop_condition=lambda: True,
            timeout_s=.1,
        )
        self.assertEqual(motion_checks, ["checked"])

    def test_tracker_resets_on_lost_or_changed_target(self):
        tracker = StableCap()
        cap = {"point_camera": np.array([0., 0., .4])}
        for _ in range(config.AUTO_GRASP_STABLE_FRAMES-1):
            self.assertFalse(tracker.update(cap))
        self.assertTrue(tracker.update(cap))
        self.assertFalse(tracker.update({"point_camera": np.array([.1, 0, .4])}))
        self.assertFalse(tracker.update(None))
        self.assertEqual(tracker.points, [])

    def test_main_runs_two_cycles_then_stops_without_hardware(self):
        records = []
        self.robot.get_pose_rpy.return_value = np.zeros(6)
        self.robot.get_joints.return_value = self.joints
        self.robot._pose_error.return_value = (0., 0.)
        self.robot.offset_pose_world_z.side_effect = lambda p, h: np.r_[p[:3]+[0, 0, h], p[3:]]
        self.gripper.read_state.return_value = {"init_state": 1}
        camera = Mock()
        camera.get_frames.return_value = (np.zeros((480, 640, 3), dtype=np.uint8), Mock(), None)
        cap = {"name": "cap", "confidence": .9, "point_camera": np.array([.1, .2, .4])}
        with TemporaryDirectory() as directory, ExitStack() as stack:
            replacements = {
                "DATA_DIR": Path(directory), "AUTO_GRASP_STABLE_FRAMES": 2,
                "AUTO_RETURN_SETTLE_S": 0, "AUTO_GRASP_MOTION": True,
                "OPERATE_MODE": config.OPERATE_MODE, "JOINT_SPEED_PERCENT": config.JOINT_SPEED_PERCENT,
            }
            for key, value in replacements.items():
                stack.enter_context(patch.object(config, key, value))
            for key, value in {
                "SR3Robot": Mock(return_value=self.robot), "D435Camera": Mock(return_value=camera),
                "AG95Gripper": Mock(return_value=self.gripper), "load_cap_detector": Mock(),
                "load_cam2flange": Mock(return_value=np.eye(4)),
                "load_place_pose": Mock(return_value=np.ones(6)),
                "detect_caps": Mock(return_value=[cap]), "draw_caps": Mock(return_value=np.zeros((480, 640, 3), dtype=np.uint8)),
                "draw_texts": Mock(), "configure_display_window": Mock(),
                "append_log": Mock(side_effect=records.append),
            }.items():
                stack.enter_context(patch.object(auto_grasp, key, value))
            stack.enter_context(patch("sys.argv", ["auto_grasp.py"]))
            stack.enter_context(patch("msvcrt.kbhit", return_value=False))
            stack.enter_context(patch.object(auto_grasp.cv2, "imshow"))
            stack.enter_context(patch.object(auto_grasp.cv2, "destroyAllWindows"))
            stack.enter_context(patch.object(auto_grasp.cv2, "getWindowProperty", return_value=1))
            stack.enter_context(patch.object(auto_grasp.cv2, "waitKey", side_effect=lambda _: ord("q") if len(records) == 2 else -1))
            with self.assertRaises(StopRequested):
                auto_grasp.main()
        self.assertEqual([r["result"] for r in records], ["cycle_completed", "cycle_completed"])
        self.assertEqual(self.robot.move_joints.call_count, 4)
        self.assertEqual(self.gripper.open.call_count, 4)
        self.robot.robot.stop.assert_called_once()
        camera.stop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
