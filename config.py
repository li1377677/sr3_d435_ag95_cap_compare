# -*- coding: utf-8 -*-
"""小盖子垂直抓取练习项目配置。"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ROBOT_IP = "192.168.2.160"
LOCAL_IP = "192.168.2.199"
SDK_DIR = BASE_DIR.parent / "repo" / "xcoresdk_python-v0.7.0" / "Release" / "windows"
BASE_FRAME_RPY_DEG = (0.0, 0.0, 0.0)
BASE_FRAME_ANGLE_TOLERANCE_DEG = 1.0

DATA_DIR = BASE_DIR / "data"
CALIBRATION_DIR = DATA_DIR / "calibration"
CAM2FLANGE_PATH = CALIBRATION_DIR / "cam2flange.npy"
CAMERA_INTRINSICS_PATH = CALIBRATION_DIR / "camera_intrinsics.yaml"
TEACH_POSE_PATH = DATA_DIR / "cap_grasp_teach_pose.json"
PLACE_POSE_PATH = DATA_DIR / "place_pose.json"
AUTO_START_POSE_PATH = DATA_DIR / "auto_start_pose.json"
COMPARE_LOG_PATH = DATA_DIR / "cap_compare_log.jsonl"

CHESSBOARD_COLS = 8
CHESSBOARD_ROWS = 5
CHESSBOARD_SQUARE_M = 0.025
MIN_CALIBRATION_SAMPLES = 20

HAND_EYE_POSITION_RMS_TOLERANCE_M = 0.012
HAND_EYE_ROTATION_RMS_TOLERANCE_DEG = 1.5

CAMERA_WIDTH = 848
CAMERA_HEIGHT = 480
# 彩色/原始深度均使用 848x480 @60；运行时从对应流读取内参。
CAMERA_FPS = 60
CAMERA_SERIAL = "135122077328"
CAMERA_AUTO_EXPOSURE = True
CAMERA_EXPOSURE = 1500
DISPLAY_WINDOW_WIDTH = 1280
DISPLAY_WINDOW_HEIGHT = 960

YOLO_MODEL_PATH = BASE_DIR / "model" / "best.onnx"
# 0 = 第一张 NVIDIA GPU；"cpu" = 强制 CPU。
YOLO_DEVICE = 0
DETECTION_CONFIDENCE = 0.25
# 目标类别："外盖"、"下"、"中"、"上"；None 表示不筛类别，选置信度最高者。
TARGET_CLASS_NAME = None
DEPTH_MIN_M = 0.20
DEPTH_MAX_M = 1.50
ROI_INSET = 0.35
# 小盖子只占几十个像素；深度空洞后保留少量有效点也可用于诊断。
MIN_DEPTH_VALID_PIXELS = 3

# 法兰到夹持中心的工具坐标偏移，沿用参考项目的实测值。
GRIPPER_GRASP_OFFSET_TOOL_M = (0.0, 0.0, 0.1950)
# 检测点通常在盖子朝向相机的表面，沿相机 Z 方向补偿到中心。
# 盖子厚度未知，先比较检测到的表面点；实测后再填入补偿。
TARGET_CENTER_DEPTH_OFFSET_M = 0.0
# 世界竖直方向抓取补偿，单位 mm：正值向下抓深，负值向上抓浅。
# 例如 -5.0 = 抬高 5 mm；+5.0 = 降低 5 mm。只调整抓取，不调整示教放置点。
GRASP_VERTICAL_COMPENSATION_MM = -15.0
# 夹爪方向补偿，单位 mm。X 沿夹爪开口方向，Y 为水平面内垂直于开口的方向；正负值沿轴正反移动。
GRASP_HORIZONTAL_X_COMPENSATION_MM = -10.0
GRASP_HORIZONTAL_Y_COMPENSATION_MM = 10.0
MASK_MIN_VALID_RATIO = 0.30
MEASURED_RADIUS_MIN_M = 0.005
MEASURED_RADIUS_MAX_M = 0.10
OBJECT_AXIS_MIN_ELONGATION = 1.25
# 垂直抓取目标姿态（SR3 基坐标系 RPY，弧度）；抓取流程按此姿态规划，不依赖启动时观察姿态。
VERTICAL_GRASP_RPY = (-3.14158223, -0.00000689, -2.54818334)
# 绕夹爪自身的工具 Z 轴旋转，工具 Z 指向垂直接近方向；180 度会翻转夹爪开口朝向。
GRASP_TOOL_Z_ROTATION_DEG = 195.0
if not float("-inf") < GRASP_TOOL_Z_ROTATION_DEG < float("inf"):
    raise ValueError("GRASP_TOOL_Z_ROTATION_DEG 必须为有限数值")

# 比较阈值只用于提示，不会自动发送运动。
VERIFY_CENTER_TOLERANCE_M = 0.030
VERIFY_FLANGE_TOLERANCE_M = 0.030
VERIFY_ROTATION_TOLERANCE_DEG = 8.0

# ==================== 运动速度（重启程序后生效）====================
# 平时只改这一项：0.5 半速，1.0 当前速度，1.5 加快，2.0 两倍指令速度。
# 统一缩放机械臂各段速度；不改变抓取补偿、运动距离和夹爪力度。
MOTION_SPEED_SCALE = 1.0
if not 0.0 < MOTION_SPEED_SCALE < float("inf"):
    raise ValueError("MOTION_SPEED_SCALE 必须为大于 0 的有限数值")

# 以下是各阶段的基准比例，通常不用改。
# MoveJ 转场/未单独指定速度的 MoveL，单位 mm/s。同级盖子项目为 250。
# MOVEJ_USE_JOINT_SPEED=False 时，MoveJ 使用这里的线速度。
LINEAR_SPEED_MM_S = min(4000.0, max(5.0, 250.0 * MOTION_SPEED_SCALE))
# 抓取下降、抓取抬升、放置下降、放置抬升分别设置，单位 mm/s。
# None 表示跟随 LINEAR_SPEED_MM_S。
AUTO_APPROACH_SPEED_MM_S = min(4000.0, max(5.0, 30.0 * MOTION_SPEED_SCALE))
AUTO_LIFT_SPEED_MM_S = min(4000.0, max(5.0, 150.0 * MOTION_SPEED_SCALE))
AUTO_PLACE_SPEED_MM_S = min(4000.0, max(5.0, 30.0 * MOTION_SPEED_SCALE))
AUTO_PLACE_LIFT_SPEED_MM_S = min(4000.0, max(5.0, 150.0 * MOTION_SPEED_SCALE))
# MoveJ 是否使用 jointSpeed 覆盖线速度。保持 False 时，总倍率也控制关节回位。
MOVEJ_USE_JOINT_SPEED = False
# 仅 MOVEJ_USE_JOINT_SPEED=True 时使用；最大 100%。
JOINT_SPEED_PERCENT = min(100.0, 30.0 * MOTION_SPEED_SCALE)
# MoveL 的姿态旋转速度 deg/s；加减速度/加加速度倍率，1.0 为系统预设。
LINEAR_ROT_SPEED_DEG_S = 180.0 * MOTION_SPEED_SCALE
MOTION_ACC_PERCENT = 1.0
MOTION_JERK_PERCENT = 1.0

# 下面的参数供 SR3 适配层使用；自动入口在本进程切换 automatic 模式。
OPERATE_MODE = "manual"
# 关闭 SR3 控制器碰撞检测。设为 False 可保留控制器当前设置。
DISABLE_CONTROLLER_COLLISION_DETECTION = True
ENABLE_ROBOT_MOTION = False
APPROACH_SPEED_MM_S = None
MOTION_ZONE_MM = 0.0
MOTION_BATCH_TRANSITS = False
MOTION_BATCH_ZONE_MM = 0.0
MOTION_CONTROL_MODE = "nrt"
MOTION_TIMEOUT_S = 90.0
POSE_POSITION_TOLERANCE_M = 0.008
POSE_ROTATION_TOLERANCE_DEG = 3.0
JOINT_TOLERANCE_RAD = 0.02
GRIPPER_SLAVE_ID = 1
GRIPPER_BAUDRATE = 115200
GRIPPER_FORCE_PERCENT = 60
GRIPPER_OPEN_POSITION = 1000
GRIPPER_CLOSED_POSITION = 0
# xPanel/RS-485 瞬时读失败时仅重试读取，不重复发送夹爪运动指令。
GRIPPER_READ_RETRIES = 5
GRIPPER_READ_RETRY_DELAY_S = 0.30
GRIPPER_STATE_VALIDATION_RETRIES = 3
GRIPPER_STATE_VALIDATION_DELAY_S = 0.10
GRIPPER_INIT_ON_START = False
GRIPPER_FULL_CALIBRATION = False
GRIPPER_OBJECT_MIN_POSITION = 150
GRIPPER_OBJECT_MAX_POSITION = 900
GRIPPER_FINGER_TOOL_AXIS = "y"
STRICT_IK_PREFLIGHT = False
TOOL_CENTER_WORLD_Z_WARN_M = -0.635
RETURN_TO_START_AFTER_GRASP = True
MAX_CONSECUTIVE_FAILURES = 3

# auto_grasp.py only: starts a continuous cycle; verification scripts stay read-only.
AUTO_GRASP_MOTION = True
AUTO_GRASP_STABLE_FRAMES = 5
AUTO_GRASP_STABILITY_M = 0.006
# 抓取/放置的接近和离开高度分别设置，均相对抓取中心/示教放置点，沿世界竖直方向。
AUTO_GRASP_APPROACH_M = 0.060
AUTO_GRASP_LIFT_M = 0.060
AUTO_PLACE_APPROACH_M = 0.060
AUTO_PLACE_LIFT_M = 0.060
AUTO_PLACE_EXCLUSION_M = 0.080
AUTO_RETURN_SETTLE_S = 0.5
AUTO_GRASP_LOG_PATH = DATA_DIR / "auto_grasp_log.jsonl"

# 三件套视觉装配：测量当前支撑件（下/已套好的中件）顶面，并在其上方留间隙松开。
ASSEMBLY_MID_CLASS = "中"
ASSEMBLY_BASE_CLASS = "下"
ASSEMBLY_TOP_CLASS = "上"
ASSEMBLY_RELEASE_CLEARANCE_M = 0.030
# 中件装到下件：从视觉 place 点继续向下的最大搜索/无接触判定深度。
# 最近一次装配到行程终点时夹持中心仍高于支撑面约20 mm；先增加20 mm搜索行程。
ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM = 30.0
# 实测世界系 Z 反力相对基线超过此值后，停止下压并开始 J6 对槽。
ASSEMBLY_CONTACT_FORCE_N = 30.0
# 中下装配和 force_cycle.py 测试共用的世界系 -Z 向下期望力。
ASSEMBLY_DOWNWARD_FORCE_N = 30.0
# 中下装配力控使用的笛卡尔 Wrench 限幅。
ASSEMBLY_MAX_WRENCH_N = 30.0
# 仅供 force_cycle.py 测试：从测试 A 点向下搜索的行程，独立于正式装配距离。
ASSEMBLY_FORCE_CYCLE_SEARCH_DISTANCE_MM = 60.0
ASSEMBLY_RELEASE_FORCE_N = 2.5
ASSEMBLY_RELEASE_HOLD_S = 0.3
# J6 搜索时，旋转阶段峰值力与当前力的差达到此值并经连续采样确认后停止。
ASSEMBLY_FORCE_DROP_DELTA_N = 20.0
ASSEMBLY_FORCE_BASELINE_SAMPLES = 8
ASSEMBLY_FORCE_BASELINE_INTERVAL_S = 0.05
ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N = 1.0
ASSEMBLY_INSERT_SPEED_MM_S = 10.0
# 接触后只增量改变 J6；力差突降达到阈值或进入持续低力区后停止。
ASSEMBLY_J6_SPEED_PERCENT = 5.0
# J6 搜索角度（度）：-1 表示转到控制器 J6 软限位前的余量位置；正数表示指定角度。
ASSEMBLY_J6_ROTATION_DEG = -1
# J6 转到控制器软限位时预留的角度，避免目标点压在线上被控制器拒绝。
ASSEMBLY_J6_LIMIT_MARGIN_DEG = 5.0
ASSEMBLY_ROTATION_DIRECTION = 1
# 下压接触后、J6 旋转前，夹爪相对实测位置向张开方向移动的全行程百分比。
# 1.0 表示位置寄存器增加 10/1000。
ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT = 1.0
# 装配放置同心微调，单位 mm；坐标方向与夹爪开口 X / 水平垂直方向 Y 一致。
ASSEMBLY_HORIZONTAL_X_OFFSET_MM = -5.0
ASSEMBLY_HORIZONTAL_Y_OFFSET_MM = 0.0
# RGB-D 精定位结果上的人工微调，单位 mm，独立于上面的固定装配偏移。
# X 沿夹爪开口方向，Y 沿水平面内垂直于开口的方向；正负值沿对应轴移动。
ASSEMBLY_RGB_FINE_X_COMPENSATION_MM = 0.0
ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM = 0.0
# “中放到下”预放置 RGB-D 精定位开关：1 启用，0 跳过。
ASSEMBLY_RGB_FINE_LOCALIZATION = 0
ASSEMBLY_RGB_FINE_DETECTION_CONFIDENCE = 0.10
# 较远的 RGB-D 观察位会缩小画面中的工件，仅在常规阈值没有有效轮廓时使用。
ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE = 0.005
# 支撑件类别不稳定时，最后允许任何类别候选框进入 RGB 轮廓验证。
ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE = 0.001
# YOLO 各类别都漏检时，围绕粗定位投影点在 RGB 中搜索白色轮廓的半径。
ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX = 120
ASSEMBLY_RGB_FINE_ACCEPT_ERROR_MM = 1.5
# RGB-D 精定位时，先从预放置位沿世界 +Z 抬高这段距离，增加 D435 的测距工作距离。
ASSEMBLY_RGB_FINE_VIEW_LIFT_MM = 100.0
ASSEMBLY_LOG_PATH = DATA_DIR / "assembly_log.jsonl"

# 世界系笛卡尔阻抗刚度；供装配流程与 force_cycle.py 共用。
ASSEMBLY_VERTICAL_STIFFNESS_N_M = 0.0
ASSEMBLY_LATERAL_STIFFNESS_N_M = 0.0
ASSEMBLY_ROTATIONAL_STIFFNESS_NM_RAD = 100.0

