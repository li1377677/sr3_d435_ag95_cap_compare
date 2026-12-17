# -*- coding: utf-8 -*-
"""SR3 实时控制（RT）版“中→下”力控插入，替代 assembly.py 中的 NRT 力控段。

复用 assembly.py 的全部视觉/规划/抓取/放置/日志逻辑，仅在运行期把
``assembly.force_guided_middle_insert`` 替换为本文件的 RT 实现：

- 进入 RT：RobotAssist 自动模式 + 已上电（assembly.main 已 prepare_motion）后，
  ``setRtNetworkTolerance`` → ``setMotionControlMode(RtCommandMode)`` → 控制器 →
  ``setFcCoor(tool)`` / ``setCartesianImpedance`` / ``setLoad`` /
  ``setCartesianImpedanceDesiredTorque(0)`` / ``setFilterFrequency`` /
  ``setFilterLimit`` → ``startReceiveRobotState(1ms, [pos_m, q_m])`` →
  1 ms 回调（位姿线性插值）→ ``startMove(cartesianImpedance)`` →
  ``startLoop(False)``。
- 入口位姿是 ``assembly.py`` 已移动到的 ``plan["pre_place"]``（位于 place 点上方
  60 mm）。下压时按 50 Hz 导纳外环积分 Z 目标：先下行 60 mm 到 place 点，再继续
  向下最多 ``ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM``（30 mm）；接触判据为
  ``Fz − 基线 ≥ ASSEMBLY_CONTACT_FORCE_N``（当前配置 8 N）。
- 接触后：沿用 assembly.py 的 AG95 微松夹爪（+1% 行程、掉落检查）。
- 找槽：回调目标绕工具 Z 轴旋转（方向由 calcFk 数值判定 J6 正方向，上限为 J6
  软限位 - 5° 余量），轴向力由导纳外环保持在目标压力（30 N）附近。
- 释放判据完全复用 ``assembly.update_force_release_detector``（峰值差 ≥20 N 连续
  2 次采样，或 |ΔFz| ≤2.5 N 持续 0.3 s，且先达到接触阈值才“上膛”）。
- 按 SDK 手册“位置控制过程抖动”建议：同时开启 ``setFilterFrequency`` 与
  ``setFilterLimit``，并在退出时打印回调周期统计（平均/最大间隔、>2 ms、>5 ms 次数）。
- 无论成败：请求回调 ``setFinished`` → ``stopMove → stopLoop →
  stopReceiveRobotState → setMotionControlMode(NrtCommandMode)``，恢复 NRT
  速度/加速度设置后交回 ``assembly.py`` 继续松爪/抬升/回位；失败时由原包装函数
  置 SAFE_HOLD 并抛 ``AssemblyHoldError``（保持夹持，不松爪）。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import timedelta

import numpy as np

import assembly
import config
from geometry import pose_rpy_to_matrix, sr3_rpy_to_rotation
from sr3_robot import _check

# ==================== RT 会话参数（在每次 startMove 前设置好）====================
RT_NETWORK_TOLERANCE_PERCENT = 60
RT_FILTER_HZ = 20.0
RT_FILTER_LIMIT_HZ = 20.0
RT_STATE_PERIOD_MS = 1
RT_STATE_STALE_TIMEOUT_S = 0.25
RT_STATE_MAX_DRAIN_PER_POLL = 200
# 实测 3000 N/m 时 2 mm→6 N 仍未明显动、4 mm→12 N 动 0.41 mm（摩擦死区约 3~5 N@Z，
# X 向姿态更大）。30 N 期望力远大于死区，外环可把实测力拉到目标。
RT_CARTESIAN_STIFFNESS = (3000.0, 3000.0, 3000.0, 100.0, 100.0, 100.0)
RT_DESIRED_WRENCH = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
# 回调端 1 kHz 一阶平滑：主循环按 50 Hz 发布目标，回调每 1 ms 向目标逼近
# （时间常数 12 ms）。相比固定 20 ms 线性插值，即使主循环周期抖动或短暂停顿，
# 指令速度也连续，不会出现“停-走”台阶（官方要求速度连续可微）。
RT_CMD_SMOOTH_TAU_S = 0.012

# ==================== 导纳外环参数 ====================
# 官方文档：上位机反馈链路约 6 ms、回调单周期应 ≤1 ms；主循环 50 Hz 足够，
# 同时把 getEndTorque 等 native 调用（持 GIL）减半，降低 1 ms 回调被阻塞的概率。
RT_LOOP_SLEEP_S = 0.020             # 50 Hz 主循环
RT_FORCE_TARGET_N = config.ASSEMBLY_DOWNWARD_FORCE_N      # 30
RT_DESCENT_SPEED_MM_S = config.ASSEMBLY_INSERT_SPEED_MM_S  # 10
RT_FORCE_VEL_GAIN_MM_S_PER_N = 0.5  # 每 N 压力误差产生的 Z 目标速度
RT_FORCE_VEL_MAX_MM_S = RT_DESCENT_SPEED_MM_S
RT_FORCE_VEL_BACKOFF_MAX_MM_S = 3.0
RT_FORCE_ABORT_HIGH_N = 55.0
RT_FORCE_ABORT_NEGATIVE_N = -12.0
RT_Z_TARGET_LEAD_MM = 20.0          # 接触后目标允许超过名义 search 行程的前导量
RT_Z_TARGET_BACK_MM = 3.0
RT_FORCE_FILTER_ALPHA = 0.35        # 实测力 EMA 系数（50 Hz 下约 3 Hz 截止）
RT_FORCE_DEADBAND_N = 0.8           # 抑制实测力噪声（约 ±1 N）导致外环目标来回抖动
RT_DESCENT_RAMP_S = 0.2             # 下压起始速度斜坡，避免阶跃冲击
RT_ROTATION_RAMP_S = 0.2            # 找槽起始角速度斜坡
# 找槽时收到力突降后的保护：暂停向下推进，避免外环把“掉入槽”的力降重新顶回 30 N 而漏检
RT_DROP_GUARD_S = 0.25
RT_DROP_CONFIRM_WINDOW_S = 0.25     # 允许 2 次突降采样在窗口内（不要求严格相邻）
RT_DROP_CONFIRM_RATIO = 0.75        # 首次达到阈值突降后，窗口内第 2 次只需 0.75×阈值（迟滞确认）
# 实测 RT 阻抗 30 N 保压找槽时，掉入槽的力降为 12.6~23.7 N（K=3000 弹簧仍保留部分压力），
# 原 20 N 阈值会把 12.6 N 的“掉槽”漏掉；RT 侧取与 config 的较小值（当前 15 N）。
RT_FORCE_DROP_DELTA_N = 15.0

# ==================== 找槽旋转 ====================
# SR3 规格：J6 最大速度 180°/s。NRT 的 jointSpeed 是该额定值的百分比；
# RT 用绕 TCP Z 的角速度等效：ASSEMBLY_J6_SPEED_PERCENT=20 → 36°/s（重启生效）。
RT_J6_RATED_SPEED_DEG_S = 180.0
RT_J6_SEARCH_SPEED_DEG_S = (
    RT_J6_RATED_SPEED_DEG_S * float(config.ASSEMBLY_J6_SPEED_PERCENT) / 100.0
)
if not (np.isfinite(RT_J6_SEARCH_SPEED_DEG_S) and RT_J6_SEARCH_SPEED_DEG_S > 0):
    raise ValueError("ASSEMBLY_J6_SPEED_PERCENT 换算得到的 RT 找槽角速度无效。")
RT_J6_ROTATION_DEG = config.ASSEMBLY_J6_ROTATION_DEG
RT_J6_DIRECTION = config.ASSEMBLY_ROTATION_DIRECTION
RT_J6_LIMIT_MARGIN_DEG = config.ASSEMBLY_J6_LIMIT_MARGIN_DEG
RT_LOG_INTERVAL_S = 0.25
RT_CHECKPOINT_INTERVAL_S = 0.05     # cv2.waitKey 等 UI 检查不必每 10 ms 做一次


def _flatten_pose(rot: np.ndarray, trans: np.ndarray) -> list[float]:
    return [
        float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2]), float(trans[0]),
        float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2]), float(trans[1]),
        float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2]), float(trans[2]),
        0.0, 0.0, 0.0, 1.0,
    ]


def _rot_z(angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _smoothstep(u: float) -> float:
    """S 形斜坡 0..1，使速度斜坡的加速度连续（官方要求轨迹平滑）。"""
    s = _clamp(u, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _set_windows_timer_resolution(enable: bool) -> bool:
    """Windows 下把定时器分辨率设为 1 ms，避免 time.sleep 被量化到 15.6 ms。"""
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        winmm = ctypes.WinDLL("winmm")
        if enable:
            return int(winmm.timeBeginPeriod(1)) == 0
        winmm.timeEndPeriod(1)
        return True
    except Exception:
        return False


class _RtSession:
    """进入/退出一个 cartesianImpedance RT 会话，并提供位姿命令双缓冲与状态读取。"""

    def __init__(self, robot):
        self.robot = robot
        self.sdk = robot.sdk
        self.raw = robot.robot
        self.fc = self.raw.forceControl()
        # 复用向量对象，避免每轮读力时重复创建 4 个 PyTypeVectorDouble
        self._jt_vec = self.sdk.PyTypeVectorDouble()
        self._et_vec = self.sdk.PyTypeVectorDouble()
        self._ct_vec = self.sdk.PyTypeVectorDouble()
        self._cf_vec = self.sdk.PyTypeVectorDouble()
        self.rt = None
        self.active = False
        self._calls = 0
        self._cb_error: BaseException | None = None
        self.stop_loop_error: str | None = None
        self._old_switch_interval: float | None = None
        self._target = tuple([0.0] * 16)
        self._disp: list[float] = [0.0] * 16
        self._state_receiver = False
        self._motion_started = False
        self._loop_started = False
        self._rt_entered = False
        self._finish_requested = False
        # 回调周期统计（按 SDK 手册建议检查单周期是否 >1/2/5 ms）
        self._cb_prev: float | None = None
        self._cb_gap_sum = 0.0
        self._cb_gap_count = 0
        self._cb_gap_max = 0.0
        self._cb_over_2ms = 0
        self._cb_over_5ms = 0
        # 主循环与读力耗时统计
        self._loop_prev: float | None = None
        self._loop_gap_sum = 0.0
        self._loop_gap_count = 0
        self._loop_gap_max = 0.0
        self._force_sum = 0.0
        self._force_max = 0.0
        self._force_count = 0
        self._timer_raised = False

    def note_loop(self, now: float, force_read_s: float) -> None:
        previous = self._loop_prev
        if previous is not None:
            gap = now - previous
            if gap >= 0.0:
                self._loop_gap_sum += gap
                self._loop_gap_count += 1
                if gap > self._loop_gap_max:
                    self._loop_gap_max = gap
        self._loop_prev = now
        self._force_sum += max(0.0, float(force_read_s))
        self._force_count += 1
        if force_read_s > self._force_max:
            self._force_max = force_read_s

    # ---------- 状态 ----------
    def _state_vector(self, field: str, size: int) -> list[float]:
        data = self.sdk.PyTypeVectorDouble()
        result = self.raw.getStateData(field, data, size)
        if result != 0:
            raise RuntimeError(f"读取实时状态字段 {field} 失败，SDK 返回={result}")
        values = np.asarray(list(data.content()), dtype=float)
        if values.size < size or not np.isfinite(values[:size]).all():
            raise RuntimeError(f"实时状态字段 {field} 数据异常：{values.tolist()}")
        return values[:size].tolist()

    def read_pose(self) -> np.ndarray:
        return np.asarray(
            self._state_vector(self.sdk.RtSupportedFields.tcpPose_m, 16), dtype=float
        ).reshape(4, 4)

    def read_pose_abc(self) -> np.ndarray:
        """重力补偿前的 TCP 位姿（x,y,z,rx,ry,rz），用作 RT 起始下发点。"""
        values = self._state_vector(self.sdk.RtSupportedFields.tcpPoseAbc_m, 6)
        return pose_rpy_to_matrix(values)

    def read_joints(self) -> list[float]:
        return self._state_vector(self.sdk.RtSupportedFields.jointPos_m, 6)

    def read_world_force(self) -> tuple[float, list[float]]:
        """读取世界系六维力（复用向量对象），返回 (Fz, [Fx,Fy,Fz])。"""
        ec: dict = {}
        self.fc.getEndTorque(
            self.sdk.FrameType.world,
            self._jt_vec, self._et_vec, self._ct_vec, self._cf_vec,
            ec,
        )
        if ec.get("ec", 0) != 0:
            raise RuntimeError(
                f"读取世界系末端力失败：错误码={ec.get('ec')}，信息={ec.get('message', '')}"
            )
        values = [float(v) for v in self._cf_vec.content()]
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise RuntimeError(f"世界系末端力数据异常：{values!r}")
        return values[2], values

    def drain(self, max_frames: int = RT_STATE_MAX_DRAIN_PER_POLL) -> int:
        drained = 0
        while drained < max_frames:
            if not self.raw.updateRobotState(timedelta(0)):
                break
            drained += 1
        return drained

    def drain_startup(self, max_s: float = 0.3) -> int:
        """启动时彻底排空积压的实时状态帧，拿到最新起始位姿。"""
        deadline = time.monotonic() + max_s
        count = 0
        while time.monotonic() < deadline and count < 5000:
            if not self.raw.updateRobotState(timedelta(0)):
                break
            count += 1
        return count

    # ---------- 目标发布（回调端每 1 ms 平滑跟随） ----------
    def publish(self, pose16: list[float]) -> None:
        self._target = tuple(float(v) for v in pose16)

    def _callback(self):
        try:
            now = time.monotonic()
            self._calls += 1
            previous = self._cb_prev
            if previous is not None:
                gap = now - previous
                if gap >= 0.0:
                    self._cb_gap_sum += gap
                    self._cb_gap_count += 1
                    if gap > self._cb_gap_max:
                        self._cb_gap_max = gap
                    if gap > 0.002:
                        self._cb_over_2ms += 1
                    if gap > 0.005:
                        self._cb_over_5ms += 1
            gap_s = 0.0 if previous is None else _clamp(now - previous, 0.0, 0.05)
            self._cb_prev = now
            if RT_CMD_SMOOTH_TAU_S > 0 and gap_s > 0:
                alpha = 1.0 - math.exp(-gap_s / RT_CMD_SMOOTH_TAU_S)
            else:
                alpha = 1.0
            target = self._target
            disp = self._disp
            if alpha >= 1.0:
                for i in range(16):
                    disp[i] = target[i]
            else:
                for i in range(16):
                    disp[i] += alpha * (target[i] - disp[i])
            command = self.sdk.CartesianPosition()
            command.pos = list(disp)
            if self._finish_requested:
                command.setFinished()
            return command
        except Exception as exc:  # 不让 Python 异常穿过 SDK 的原生回调边界
            self._cb_error = exc
            command = self.sdk.CartesianPosition()
            command.pos = list(self._target)
            try:
                command.setFinished()
            except Exception:
                pass
            return command

    # ---------- 进入 / 退出 ----------
    def start(self) -> None:
        self._timer_raised = _set_windows_timer_resolution(True)
        # 降低 GIL 切换间隔（默认 5 ms），让 1 ms 实时回调更快抢到 GIL，
        # 减少主循环 SDK/NumPy 运行期造成的回调 >2/5 ms 停顿时长。
        self._old_switch_interval = sys.getswitchinterval()
        sys.setswitchinterval(0.001)
        # 按 SDK 手册“如何正确设置起始位置”：切换 RT 前先读取 NRT 实际姿势，
        # 稍后与 RT 状态首帧对照，避免起始点不一致造成 startMove 抖动/立即停止。
        nrt_pose = None
        try:
            nrt_pose = pose_rpy_to_matrix(self.robot.get_pose_rpy())
        except Exception as exc:
            print(f"提示：读取 NRT posture() 失败（不影响启动）：{exc}", flush=True)
        ec: dict = {}
        self.raw.setRtNetworkTolerance(RT_NETWORK_TOLERANCE_PERCENT, ec)
        _check(ec, "设置 RT 网络容差")
        ec = {}
        self.raw.setMotionControlMode(self.sdk.MotionControlMode.RtCommandMode, ec)
        _check(ec, "切换到 RT 运动模式")
        self._rt_entered = True
        self.rt = self.raw.getRtMotionController()
        if hasattr(self.rt, "lock"):
            self.rt = self.rt.lock()
        if self.rt is None:
            raise RuntimeError("SDK 未返回实时运动控制器。")

        ec = {}
        toolset = self.raw.toolset(ec)
        _check(ec, "读取 RobotAssist 工具组")
        load = toolset.load
        ec = {}
        frame_matrix = self.sdk.utility.toolsetCalcPos(toolset)[1]
        frame_values = np.asarray(frame_matrix, dtype=float).reshape(-1)
        if frame_values.size != 16 or not np.isfinite(frame_values).all():
            raise RuntimeError(f"toolsetCalcPos 末端矩阵非法：{frame_matrix!r}")
        ec = {}
        self.rt.setFcCoor(frame_values.tolist(), self.sdk.FrameType.tool, ec)
        _check(ec, "设置 RT 力控坐标系")
        ec = {}
        self.rt.setCartesianImpedance(list(RT_CARTESIAN_STIFFNESS), ec)
        _check(ec, "设置 RT 笛卡尔刚度")
        ec = {}
        self.rt.setLoad(load, ec)
        _check(ec, "设置 RT 负载")
        ec = {}
        self.rt.setCartesianImpedanceDesiredTorque(list(RT_DESIRED_WRENCH), ec)
        _check(ec, "设置 RT 零期望力")
        ec = {}
        self.rt.setFilterFrequency(RT_FILTER_HZ, RT_FILTER_HZ, RT_FILTER_HZ, ec)
        _check(ec, "设置 RT 滤波频率")
        if hasattr(self.rt, "setFilterLimit"):
            try:
                limit_ok = bool(self.rt.setFilterLimit(True, RT_FILTER_LIMIT_HZ))
                print(
                    f"RT 限幅滤波 setFilterLimit(True, {RT_FILTER_LIMIT_HZ:.0f} Hz) 返回={limit_ok}。",
                    flush=True,
                )
            except Exception as exc:
                print(f"RT 设置限幅滤波异常（继续运行）：{exc}", flush=True)

        fields = [
            self.sdk.RtSupportedFields.tcpPose_m,
            self.sdk.RtSupportedFields.tcpPoseAbc_m,
            self.sdk.RtSupportedFields.jointPos_m,
        ]
        self._state_receiver = True
        self.raw.startReceiveRobotState(timedelta(milliseconds=RT_STATE_PERIOD_MS), fields)
        drained = self.drain_startup()
        self.initial_measured = self.read_pose()
        self.initial_joints = self.read_joints()
        # 官方《报错及异常现象处理》“开始运动时轻微下坠”：重力补偿打开后，
        # 若下发 tcpPose_m（补偿后位姿）作为初始点会出现点头/下坠，应改用
        # 重力补偿前的 tcpPoseAbc_m 作为指令起始位姿。
        try:
            abc_pose = self.read_pose_abc()
        except Exception as exc:
            print(f"提示：读取 tcpPoseAbc_m 失败，退回 tcpPose_m 作为起始点：{exc}", flush=True)
            abc_pose = None
        if abc_pose is not None:
            abc_delta_mm = float(
                np.linalg.norm(abc_pose[:3, 3] - self.initial_measured[:3, 3]) * 1000.0
            )
            cos_abc = (
                float(np.trace(abc_pose[:3, :3].T @ self.initial_measured[:3, :3])) - 1.0
            ) / 2.0
            abc_delta_deg = math.degrees(math.acos(_clamp(cos_abc, -1.0, 1.0)))
            print(
                f"RT 起始姿态对照：tcpPoseAbc_m 与 tcpPose_m 差 "
                f"{abc_delta_mm:.3f} mm / {abc_delta_deg:.3f}°（重力补偿偏置量）。",
                flush=True,
            )
            if abc_delta_mm > 5.0 or abc_delta_deg > 5.0:
                print(
                    "警告：tcpPoseAbc_m 与 tcpPose_m 差异过大，疑似字段含义不符；"
                    "本条退回使用 tcpPose_m 作为起始点。",
                    flush=True,
                )
                abc_pose = None
        self.initial = abc_pose if abc_pose is not None else self.initial_measured
        if nrt_pose is not None:
            def _pose_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
                pos_mm = float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000.0)
                cos_v = (float(np.trace(a[:3, :3].T @ b[:3, :3])) - 1.0) / 2.0
                return pos_mm, math.degrees(math.acos(_clamp(cos_v, -1.0, 1.0)))

            cmd_diff_mm, cmd_diff_deg = _pose_diff(self.initial, nrt_pose)
            m_diff_mm, m_diff_deg = _pose_diff(self.initial_measured, nrt_pose)
            print(
                f"RT 起始状态：排空 {drained} 帧；下发起始点与 posture() 差 "
                f"{cmd_diff_mm:.3f} mm / {cmd_diff_deg:.3f}°；"
                f"tcpPose_m 与 posture() 差 {m_diff_mm:.3f} mm / {m_diff_deg:.3f}°。",
                flush=True,
            )
            if cmd_diff_mm > 2.0 or cmd_diff_deg > 0.5:
                print(
                    "警告：RT 起始下发点与 NRT posture() 差偏大，起始点可能不一致；"
                    "若出现启动抖动/立即停止请检查重力补偿与起始位姿。",
                    flush=True,
                )
        initial_flat = tuple(float(v) for v in self.initial.reshape(-1).tolist())
        self._target = initial_flat
        self._disp = list(initial_flat)
        self._cb_prev = None
        self.rt.setControlLoopCar(self._callback, 0, False)
        self._motion_started = True
        self.rt.startMove(self.sdk.RtControllerMode.cartesianImpedance)
        self._loop_started = True
        self.active = True
        self.rt.startLoop(False)

    def _print_callback_stats(self) -> None:
        if self._calls <= 0:
            return
        if self._cb_gap_count > 0:
            average_ms = self._cb_gap_sum / self._cb_gap_count * 1000.0
            print(
                f"RT 回调节拍：调用={self._calls}，平均间隔={average_ms:.3f} ms，"
                f"最大间隔={self._cb_gap_max * 1000.0:.3f} ms，"
                f">2ms={self._cb_over_2ms} 次，>5ms={self._cb_over_5ms} 次。",
                flush=True,
            )
        else:
            print(f"RT 回调节拍：调用={self._calls}，未记录到有效间隔。", flush=True)
        if self._loop_gap_count > 0:
            loop_avg_ms = self._loop_gap_sum / self._loop_gap_count * 1000.0
            force_avg_ms = (
                self._force_sum / self._force_count * 1000.0 if self._force_count else float("nan")
            )
            print(
                f"RT 主循环：迭代={self._loop_gap_count + 1}，平均周期={loop_avg_ms:.2f} ms，"
                f"最大周期={self._loop_gap_max * 1000.0:.2f} ms；"
                f"读力平均={force_avg_ms:.2f} ms，最大={self._force_max * 1000.0:.2f} ms。",
                flush=True,
            )

    def _robot_state_summary(self) -> str:
        parts = []
        for label, call in (
            ("power", self.raw.powerState),
            ("operate", self.raw.operateMode),
            ("operation", self.raw.operationState),
        ):
            ec: dict = {}
            try:
                value = call(ec)
                text = str(value) if ec.get("ec", 0) == 0 else f"ec={ec}"
            except Exception as exc:
                text = f"异常 {type(exc).__name__}: {exc}"
            parts.append(f"{label}={text}")
        return "，".join(parts)

    def _restore_nrt_after_rt(self) -> bool:
        """退出 RT 后切回 NRT 并恢复上电；成功返回 True。

        实测时序（SR3 3.2.2 / SDK 0.7.0）：
        - stopMove/stopLoop/stopReceiveRobotState 之后 RCI 仍在收尾，约 1.5 s 内
          operationState 仍为 rtControlling、power 仍为 on；
        - 立刻切 NrtCommandMode 会让 power 短暂 on 后自动掉到 off；
          同一时刻立即 setPowerState(True) 也会被随后的收尾再次切回 off；
        - 等待约 1.5 s 后再切 NrtCommandMode、等 power=off 且 idle，再等 0.2 s
          上电，并连续 1 s 确认保持 on，才可稳定继续 NRT 运动。
        """
        raw = self.raw
        sdk = self.sdk

        # 1) 等控制器完成 RT/RCI 收尾
        time.sleep(1.5)

        # 2) 切回 NRT 模式，等电源自然落到 off 且 operationState=idle
        try:
            ec = {}
            raw.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec)
            _check(ec, "RT 结束后切回 NRT 模式")
        except Exception as exc:
            print(f"RT 结束后切回 NRT 失败：{exc}", flush=True)
        deadline = time.monotonic() + 3.0
        last_power = None
        last_operation = None
        while time.monotonic() < deadline:
            ec = {}
            try:
                last_power = raw.powerState(ec)
            except Exception:
                last_power = None
            ec = {}
            try:
                last_operation = raw.operationState(ec)
            except Exception:
                last_operation = None
            if last_power == sdk.PowerState.off and last_operation == sdk.OperationState.idle:
                break
            time.sleep(0.05)
        else:
            print(
                f"提示：切回 NRT 后 3 s 未同时到达 power=off/idle"
                f"（power={last_power}, operation={last_operation}）。",
                flush=True,
            )

        # 3) 确保 automatic（手动模式可能不允许上电）
        try:
            ec = {}
            mode = raw.operateMode(ec)
            if ec.get("ec", 0) == 0 and mode != sdk.OperateMode.automatic:
                ec = {}
                raw.setOperateMode(sdk.OperateMode.automatic, ec)
                _check(ec, "RT 结束后恢复自动模式")
                print("RT 结束后已恢复 automatic 操作模式。", flush=True)
        except Exception as exc:
            print(f"RT 结束后恢复自动模式失败：{exc}", flush=True)

        time.sleep(0.2)

        # 4) 上电；每次必须连续 1 s 保持 on 才算成功
        powered = False
        for attempt in range(1, 4):
            ec = {}
            try:
                raw.setPowerState(True, ec)
                print(f"重新上电尝试 {attempt}/3：setPowerState(True) ec={ec}", flush=True)
            except Exception as exc:
                print(f"重新上电尝试 {attempt}/3 异常：{exc}", flush=True)
            stayed_on = False
            stable_until = time.monotonic() + 1.0
            while time.monotonic() < stable_until:
                ec = {}
                try:
                    stayed_on = (
                        ec.get("ec", 0) == 0 and raw.powerState(ec) == sdk.PowerState.on
                    )
                except Exception:
                    stayed_on = False
                time.sleep(0.02)
            if stayed_on:
                powered = True
                break
            print(f"第 {attempt} 次上电未保持 on；状态：{self._robot_state_summary()}", flush=True)
            if attempt == 1:
                try:
                    ec = {}
                    raw.clearServoAlarm(ec)
                    print(f"尝试 clearServoAlarm() 返回 ec={ec}", flush=True)
                except Exception as exc:
                    print(f"clearServoAlarm() 异常：{exc}", flush=True)
            time.sleep(0.5)

        if powered:
            print("已切回 NRT 运动模式并恢复上电（power=on 持续 1 s 稳定）。", flush=True)
            try:
                ec = {}
                raw.adjustSpeedOnline(1.0, ec)
                self.robot._apply_acceleration()
            except Exception:
                pass
            time.sleep(0.25)
            try:
                ec = {}
                if raw.powerState(ec) != sdk.PowerState.on:
                    print(f"提示：恢复速度/加速度后控制器又变为 {raw.powerState({})}。", flush=True)
                    return False
            except Exception:
                pass
            return True
        print(f"RT 结束后重新上电失败：3 次尝试后仍未稳定上电；状态：{self._robot_state_summary()}", flush=True)
        try:
            print(f"控制器最新错误日志：{self.robot._latest_controller_errors()}", flush=True)
        except Exception:
            pass
        return False

    def stop(self) -> bool:
        # 先请求回调标记 finished，让控制器侧平滑结束当前循环，再 stopMove/stopLoop。
        if self.rt is not None and self._motion_started and self._loop_started:
            self._finish_requested = True
            time.sleep(0.08)
        if self.rt is not None and self._motion_started:
            try:
                self.rt.stopMove()
            except Exception as exc:
                print(f"RT stopMove 失败：{exc}", flush=True)
        if self.rt is not None and self._loop_started:
            try:
                self.rt.stopLoop()
            except Exception as exc:
                # 按 SDK 文档：startLoop(false) 非阻塞模式下，运动期错误会在 stopLoop 抛出
                self.stop_loop_error = f"{type(exc).__name__}: {exc}"
                print(f"RT stopLoop 失败：{exc}", flush=True)
        if self._old_switch_interval is not None:
            try:
                sys.setswitchinterval(self._old_switch_interval)
            except Exception:
                pass
            self._old_switch_interval = None
        self._print_callback_stats()
        if self._timer_raised:
            _set_windows_timer_resolution(False)
            self._timer_raised = False
        if self._state_receiver:
            try:
                self.raw.stopReceiveRobotState()
            except Exception as exc:
                print(f"停止 RT 状态接收失败：{exc}", flush=True)
        if self._rt_entered and self.robot.robot is not None:
            return self._restore_nrt_after_rt()
        return True


def _j6_positive_rz_sign(robot, joints: list[float]) -> int:
    """返回 +1 当绕工具 Z 正向旋转增大 J6；-1 反之。用 calcFk 数值判定。"""
    sdk = robot.sdk
    model = robot.robot.model()
    j0 = [float(v) for v in joints]
    j1 = list(j0)
    j1[5] += 0.01
    ec: dict = {}
    p0 = model.calcFk(j0, ec)
    _check(ec, "calcFk(start_joints)")
    ec = {}
    p1 = model.calcFk(j1, ec)
    _check(ec, "calcFk(j6+0.01rad)")
    # 注意：实测 SDK 0.7.0 的 calcFk 返回的 CartesianPosition.pos 为全 0，
    # 有效结果在 trans/rpy 中；用 rpy 构造旋转矩阵。
    r0 = sr3_rpy_to_rotation(np.asarray(p0.rpy, dtype=float).reshape(3))
    r1 = sr3_rpy_to_rotation(np.asarray(p1.rpy, dtype=float).reshape(3))
    d_r = r0.T @ r1
    if not (abs(d_r[2, 2] - 1.0) < 1e-3 and abs(d_r[2, 0]) < 1e-3 and abs(d_r[2, 1]) < 1e-3):
        raise RuntimeError(f"calcFk 显示 J6 + 不是绕工具 Z 的纯旋转：ΔR={np.round(d_r, 6).tolist()}")
    angle_z = math.atan2(d_r[1, 0], d_r[0, 0])
    if abs(angle_z) < 0.004 or abs(angle_z) > 0.02:
        raise RuntimeError(f"calcFk 判定的 J6 正方向旋转角异常：{math.degrees(angle_z):.4f}°")
    sign = 1 if angle_z > 0 else -1
    print(f"calcFk 判定：绕工具 Z 正向旋转 {'增大' if sign > 0 else '减小'} J6"
          f"（J6+0.01rad → Rz {math.degrees(angle_z):+.3f}°）。", flush=True)
    return sign


def rt_force_guided_middle_insert(
    robot,
    plan,
    checkpoint=lambda: None,
    *,
    gripper=None,
    downward_force_n=None,
    search_distance_mm=None,
    calibrate_sensor=True,
):
    """RT 版力控插入：替换 assembly.force_guided_middle_insert（签名兼容）。"""
    if downward_force_n is None:
        downward_force_n = config.ASSEMBLY_DOWNWARD_FORCE_N
    target_force = float(downward_force_n) if float(downward_force_n) > 0 else RT_FORCE_TARGET_N
    if not np.isfinite(target_force) or target_force <= 0:
        raise ValueError("向下期望力必须是大于 0 的有限牛顿值。")
    search_mm = float(
        config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM
        if search_distance_mm is None else search_distance_mm
    )
    if not np.isfinite(search_mm) or search_mm <= 0:
        raise ValueError("下压搜索行程必须是大于 0 的有限毫米值。")

    plan["insert_desired_downward_force_n"] = target_force
    world_from_base = pose_rpy_to_matrix(robot.validate_base_frame())
    place_pose = np.asarray(plan.get("place", robot.get_pose_rpy()), dtype=float).reshape(6)
    place_world = world_from_base[:3, :3] @ place_pose[:3] + world_from_base[:3, 3]
    place_world_z = float(place_world[2])
    world_down_in_base = world_from_base[:3, :3].T @ np.array([0.0, 0.0, -1.0])
    down_unit = world_down_in_base / np.linalg.norm(world_down_in_base)

    session = _RtSession(robot)
    # RT 侧使用更低的力突降阈值（与 config 取较小值），临时用于本段复用的
    # assembly.update_force_release_detector，finally 中恢复。
    previous_drop_delta_n = float(config.ASSEMBLY_FORCE_DROP_DELTA_N)
    drop_delta_n = min(previous_drop_delta_n, float(RT_FORCE_DROP_DELTA_N))
    config.ASSEMBLY_FORCE_DROP_DELTA_N = drop_delta_n
    try:
        print("进入 RT（cartesianImpedance）执行“中→下”力控插入……", flush=True)
        checkpoint()
        session.start()
        print(
            f"RT 已启动：刚度={list(RT_CARTESIAN_STIFFNESS)}，"
            f"滤波={RT_FILTER_HZ:.0f} Hz/限幅={RT_FILTER_LIMIT_HZ:.0f} Hz，"
            f"回调平滑={RT_CMD_SMOOTH_TAU_S * 1000:.0f} ms/主循环={1.0 / RT_LOOP_SLEEP_S:.0f} Hz，"
            f"目标压力={target_force:.1f} N，搜索行程={search_mm:.1f} mm，"
            f"找槽角速度={RT_J6_SEARCH_SPEED_DEG_S:.1f}°/s"
            f"（J6配置 {float(config.ASSEMBLY_J6_SPEED_PERCENT):.0f}% × 额定 {RT_J6_RATED_SPEED_DEG_S:.0f}°/s），"
            f"基线采样 {config.ASSEMBLY_FORCE_BASELINE_SAMPLES} 次……",
            flush=True,
        )
        baseline_samples = []
        for _ in range(max(1, int(config.ASSEMBLY_FORCE_BASELINE_SAMPLES))):
            checkpoint()
            fz_sample, _ = session.read_world_force()
            baseline_samples.append(float(fz_sample))
            time.sleep(float(config.ASSEMBLY_FORCE_BASELINE_INTERVAL_S))
        baseline_fz = float(np.mean(baseline_samples))
        baseline_range = float(max(baseline_samples) - min(baseline_samples))
        print(
            f"RT 力基线：世界系 Fz 基线={baseline_fz:+.2f} N，"
            f"极差={baseline_range:.2f} N。",
            flush=True,
        )
        if baseline_range > float(config.ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N):
            print(
                f"警告：RT 力基线极差 {baseline_range:.2f} N 超过配置告警值 "
                f"{config.ASSEMBLY_FORCE_BASELINE_WARN_RANGE_N:.2f} N；"
                "接触判据可能受基线波动影响。",
                flush=True,
            )

        init = session.initial
        rot0 = init[:3, :3].copy()
        trans0 = init[:3, 3].copy()

        def depth_mm(pose4: np.ndarray) -> float:
            """当前 TCP 相对 place 点的竖直深度（mm，正值=低于 place 点）。"""
            world = world_from_base[:3, :3] @ pose4[:3, 3] + world_from_base[:3, 3]
            return (place_world_z - float(world[2])) * 1000.0

        # 行程预算按实测位姿（tcpPose_m）计算，与后续接触深度测量口径一致。
        initial_depth_mm = depth_mm(session.initial_measured)
        descent_budget_mm = search_mm - initial_depth_mm  # 入口 → place 点下方 search_mm 的总下行量
        if not np.isfinite(descent_budget_mm) or descent_budget_mm <= 0:
            raise RuntimeError(
                f"RT 下压行程异常：入口相对 place 的深度={initial_depth_mm:+.1f} mm，"
                f"搜索行程={search_mm:.1f} mm。"
            )
        max_down_target_mm = descent_budget_mm + RT_Z_TARGET_LEAD_MM
        print(
            f"RT 下压预算：入口位于 place 点上方 {-initial_depth_mm:.1f} mm，"
            f"名义目标=place 点下方 {search_mm:.1f} mm（下行 {descent_budget_mm:.1f} mm），"
            f"导纳目标前导上限={max_down_target_mm:.1f} mm。",
            flush=True,
        )

        z_down_mm = 0.0
        theta_deg = 0.0
        theta_dir = 0.0
        max_theta_deg = 0.0
        start_j6 = 0.0
        contact_depth_mm = 0.0
        contact_delta_n = 0.0
        phase = "descend"
        monitor: dict | None = None
        result_mode = ""
        last_time: float | None = None
        last_print = 0.0
        loop_start = time.monotonic()
        rotate_started_at = loop_start
        last_checkpoint = loop_start
        delta_filt: float | None = None
        drop_guard_until = 0.0
        recent_drop_hits: list[float] = []
        release_peak_n = 0.0
        release_measured_n = 0.0
        release_hits = 0

        while True:
            now = time.monotonic()
            if now - last_checkpoint >= RT_CHECKPOINT_INTERVAL_S:
                checkpoint()
                last_checkpoint = now
            dt = 0.0 if last_time is None else _clamp(now - last_time, 0.0, 0.05)
            last_time = now
            elapsed = now - loop_start
            try:
                session.drain()
            except Exception as exc:
                raise RuntimeError(f"RT 状态流异常：{type(exc).__name__}: {exc}") from exc
            if session._cb_error is not None:
                raise RuntimeError(f"RT 回调异常：{session._cb_error!r}")
            if hasattr(session.rt, "hasMotionError") and session.rt.hasMotionError():
                motion_detail = ""
                try:
                    motion_detail = f"；控制器日志={robot._latest_controller_errors()}"
                except Exception:
                    pass
                raise RuntimeError("SDK 报告 RT 控制器存在运动错误；停止插入。" + motion_detail)

            pose4 = session.read_pose()
            wrench_started = time.monotonic()
            fz_now, _ = session.read_world_force()
            session.note_loop(now, time.monotonic() - wrench_started)
            delta = float(fz_now) - baseline_fz   # 压紧时为正
            if delta_filt is None:
                delta_filt = delta
            else:
                delta_filt += RT_FORCE_FILTER_ALPHA * (delta - delta_filt)
                if delta < delta_filt - 2.0:
                    delta_filt = delta  # 力突降时不让 EMA 拖慢外环反应
            if delta > RT_FORCE_ABORT_HIGH_N:
                raise RuntimeError(
                    f"接触力异常过大：Fz−基线={delta:+.1f} N 超过 {RT_FORCE_ABORT_HIGH_N:.0f} N 保护线；"
                    "停止插入，保持夹持。"
                )
            if delta < RT_FORCE_ABORT_NEGATIVE_N:
                raise RuntimeError(
                    f"下压过程出现异常反向力：Fz−基线={delta:+.1f} N；"
                    "疑似力符号与预期不符，停止插入，保持夹持。"
                )

            # ---- 找槽力突降保护：一旦看到突降，冻结向下推进，等确认判据 ----
            if phase == "rotate" and monitor is not None:
                guard_threshold = drop_delta_n * (
                    RT_DROP_CONFIRM_RATIO if recent_drop_hits else 1.0
                )
                if float(monitor.get("peak_force", 0.0)) - abs(delta) >= guard_threshold:
                    drop_guard_until = max(drop_guard_until, now + RT_DROP_GUARD_S)

            # ---- 50 Hz 导纳外环：由压力误差给出 Z 目标速度 ----
            if phase == "descend":
                if RT_DESCENT_RAMP_S > 0:
                    speed_limit = RT_DESCENT_SPEED_MM_S * _smoothstep(elapsed / RT_DESCENT_RAMP_S)
                else:
                    speed_limit = RT_DESCENT_SPEED_MM_S
            else:
                speed_limit = RT_FORCE_VEL_MAX_MM_S
            force_error = target_force - float(delta_filt)
            if phase != "descend" and abs(force_error) <= RT_FORCE_DEADBAND_N:
                v_cmd = 0.0
            else:
                v_cmd = _clamp(
                    RT_FORCE_VEL_GAIN_MM_S_PER_N * force_error,
                    -RT_FORCE_VEL_BACKOFF_MAX_MM_S, speed_limit,
                )
            if phase == "rotate" and now < drop_guard_until:
                v_cmd = 0.0  # 突降确认期间不再向下顶，防止把释放信号重新压回 30 N
            z_down_mm = _clamp(z_down_mm + v_cmd * dt, -RT_Z_TARGET_BACK_MM, max_down_target_mm)
            trans = trans0 + down_unit * (z_down_mm / 1000.0)
            rot = rot0 @ _rot_z(math.radians(theta_deg))
            session.publish(_flatten_pose(rot, trans))

            # ---- 阶段状态机 ----
            if phase == "descend":
                depth_now = depth_mm(pose4)
                contact_threshold = float(config.ASSEMBLY_CONTACT_FORCE_N)
                if delta >= contact_threshold:
                    contact_depth_mm = depth_now
                    contact_delta_n = delta
                    print(
                        f"RT 检测到接触：Fz−基线={delta:+.2f} N，"
                        f"实测夹持中心位于 place 点下方 {contact_depth_mm:+.1f} mm；"
                        "转入微松夹爪 → 旋转找槽。",
                        flush=True,
                    )
                    phase = "relax"
                elif depth_now >= search_mm - 1.0:
                    print(
                        f"未检测到接触，但已在 place 点下方走完 {depth_now:.1f} mm 搜索行程；"
                        "按“无接触走完行程”处理。",
                        flush=True,
                    )
                    plan["insert_j6_rotation_deg"] = 0.0
                    plan["insert_depth_mm"] = float(depth_now)
                    plan["insert_mode"] = "no_contact_depth_reached"
                    result_mode = "no_contact_depth_reached"
                    break
                elif z_down_mm >= max_down_target_mm - 1e-6:
                    raise RuntimeError(
                        f"未检测到接触，但实际下行仅 {depth_now:+.1f} mm（相对 place 点，"
                        f"入口在 place 上方 {-initial_depth_mm:.1f} mm），"
                        f"小于配置行程 {search_mm:.1f} mm；保持夹持并停止。"
                    )
                elif now - last_print >= RT_LOG_INTERVAL_S:
                    last_print = now
                    print(
                        f"RT 下压 t={elapsed:5.1f}s | z_target={z_down_mm:5.1f} mm | "
                        f"实际深度={depth_now:+6.1f} mm | Fz−基线={delta:+.2f} N "
                        f"(Fz={float(fz_now):+.2f} N)。",
                        flush=True,
                    )

            if phase == "relax":
                if gripper is not None and config.ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT > 0:
                    before = gripper.read_state()
                    if before["grip_state"] == 3:
                        raise RuntimeError(
                            f"RT 找槽前 AG95 已报告工件掉落：{before}；停止旋转。"
                        )
                    start_pos = int(before["position_per_mille"])
                    target_pos = assembly.calculate_gripper_relax_target(
                        start_pos, config.ASSEMBLY_PRE_ROTATION_GRIPPER_OPEN_PERCENT,
                    )
                    gripper_state = gripper.move(target_pos)
                    if gripper_state["grip_state"] == 3:
                        raise RuntimeError(
                            f"RT 找槽前微松夹爪后 AG95 报告工件掉落：{gripper_state}；停止旋转。"
                        )
                    actual_pos = int(gripper_state["position_per_mille"])
                    print(
                        f"RT 找槽前微松夹爪：位置 {start_pos}→目标 {target_pos}→反馈 {actual_pos}/1000，"
                        f"夹持状态={gripper_state['grip_state_name']}。",
                        flush=True,
                    )
                joints_now = session.read_joints()
                start_j6 = float(joints_now[5])
                j6_limits = assembly.read_j6_soft_limits(robot)
                j6_target, rotation_label = assembly.calculate_j6_rotation_target(
                    start_j6, RT_J6_DIRECTION, RT_J6_ROTATION_DEG, j6_limits,
                    RT_J6_LIMIT_MARGIN_DEG,
                )
                max_theta_deg = float(np.degrees(j6_target - start_j6))
                if not np.isfinite(max_theta_deg) or max_theta_deg <= 0:
                    raise RuntimeError(
                        f"J6 旋转可用角度无效（{max_theta_deg:.2f}°）；停止找槽。"
                    )
                sign = _j6_positive_rz_sign(robot, joints_now)
                theta_dir = float(sign * int(RT_J6_DIRECTION))
                theta_deg = 0.0
                initial_force_delta = abs(delta)
                monitor = {
                    "peak_force": initial_force_delta,
                    "last_force": initial_force_delta,
                    "release_armed": initial_force_delta >= float(config.ASSEMBLY_CONTACT_FORCE_N),
                    "drop_confirm_count": 0,
                    "low_since": None,
                }
                rotate_started_at = time.monotonic()
                last_time = None
                print(
                    f"RT 开始绕工具 Z 找槽：J6 起={np.degrees(start_j6):+.1f}°，"
                    f"目标={rotation_label}，可用={max_theta_deg:.1f}°，"
                    f"角速度={RT_J6_SEARCH_SPEED_DEG_S:.1f}°/s"
                    f"（J6配置 {float(config.ASSEMBLY_J6_SPEED_PERCENT):.0f}% × 额定 {RT_J6_RATED_SPEED_DEG_S:.0f}°/s），"
                    f"旋转方向符号={theta_dir:+.0f}；初始 |ΔFz|={initial_force_delta:.2f} N。",
                    flush=True,
                )
                phase = "rotate"

            if phase == "rotate":
                rotate_elapsed = max(0.0, time.monotonic() - rotate_started_at)
                if RT_ROTATION_RAMP_S > 0:
                    rate = RT_J6_SEARCH_SPEED_DEG_S * _smoothstep(rotate_elapsed / RT_ROTATION_RAMP_S)
                else:
                    rate = RT_J6_SEARCH_SPEED_DEG_S
                theta_deg += theta_dir * rate * dt
                limit_reached = abs(theta_deg) >= max_theta_deg
                if limit_reached:
                    theta_deg = theta_dir * max_theta_deg
                measured = abs(delta)
                released, sudden_drop, peak = assembly.update_force_release_detector(
                    monitor, measured, now,
                )
                # 短窗口二次确认（允许两次达标采样不相邻）：首次需 ≥drop_delta_n 突降，
                # 窗口内后续采样只需 ≥0.75×drop_delta_n（迟滞，避免噪声在阈值附近抖动漏检）。
                drop_threshold = drop_delta_n
                if recent_drop_hits:
                    drop_threshold *= RT_DROP_CONFIRM_RATIO
                if peak - measured >= drop_threshold:
                    recent_drop_hits.append(now)
                    drop_guard_until = max(drop_guard_until, now + RT_DROP_GUARD_S)
                while recent_drop_hits and now - recent_drop_hits[0] > RT_DROP_CONFIRM_WINDOW_S:
                    recent_drop_hits.pop(0)
                if (not released) and len(recent_drop_hits) >= 2:
                    released = True
                    sudden_drop = True
                if now - last_print >= RT_LOG_INTERVAL_S:
                    last_print = now
                    print(
                        f"RT 找槽 t={now - loop_start:5.1f}s | z_target={z_down_mm:+.2f} mm | "
                        f"转角={theta_deg:+.1f}° | |ΔFz|={measured:.2f} N（峰值 {peak:.2f}）| "
                        f"Fz−基线={delta:+.2f} N",
                        flush=True,
                    )
                if released:
                    result_mode = "force_drop_during_continuous_j6"
                    release_peak_n = float(peak)
                    release_measured_n = float(measured)
                    release_hits = len(recent_drop_hits)
                    print(
                        f"RT 找槽力释放判据通过（突降确认={sudden_drop}，"
                        f"窗口命中={release_hits} 次，阈值={drop_delta_n:.1f} N）；"
                        f"转角={theta_deg:+.1f}°，峰值={peak:.2f} N，当前={measured:.2f} N。",
                        flush=True,
                    )
                    break
                if limit_reached:
                    raise RuntimeError(
                        f"RT 找槽旋转到 J6 软限位余量（{max_theta_deg:.1f}°）仍未检测到力突降；"
                        "保持夹持并停止装配。"
                    )

            time.sleep(RT_LOOP_SLEEP_S)

        # ---- 结果落 plan ----
        if result_mode == "force_drop_during_continuous_j6":
            actual_j6 = float(session.read_joints()[5])
            plan["insert_j6_rotation_deg"] = float(np.degrees(actual_j6 - start_j6))
            plan["insert_depth_mm"] = float(contact_depth_mm)
            plan["insert_mode"] = "force_drop_during_continuous_j6"
            plan["insert_force_before_j6"] = {
                "fz_n": float(baseline_fz + contact_delta_n),
                "delta_fz_n": float(contact_delta_n),
                "abs_delta_fz_n": float(abs(contact_delta_n)),
            }
            plan["insert_force_diagnostics"] = {
                "baseline_fz_n": baseline_fz,
                "baseline_range_n": baseline_range,
                "desired_downward_force_n": target_force,
                "contact_threshold_n": float(config.ASSEMBLY_CONTACT_FORCE_N),
                "contact_delta_fz_n": contact_delta_n,
                "final_theta_deg": theta_deg,
                "max_theta_deg": max_theta_deg,
                "release_drop_delta_threshold_n": drop_delta_n,
                "release_peak_force_n": release_peak_n,
                "release_force_n": release_measured_n,
                "release_force_drop_n": float(release_peak_n - release_measured_n),
                "release_window_hits": int(release_hits),
            }
            print(
                f"RT 插入完成：下压深度={contact_depth_mm:.1f} mm，"
                f"J6 转角={plan['insert_j6_rotation_deg']:+.1f}°。",
                flush=True,
            )
        return
    finally:
        config.ASSEMBLY_FORCE_DROP_DELTA_N = previous_drop_delta_n
        restore_ok = session.stop()
        if not restore_ok and sys.exc_info()[0] is None:
            raise RuntimeError(
                "RT 插入已完成，但退出 RT 后无法恢复控制器上电（3 次 setPowerState(True) 后仍非 on）；"
                "已停止后续运动并保持夹持，避免下一条 NRT 指令报 -17。"
            )


def _print_plan() -> None:
    print("assembly_rt：复用 assembly.py 的视觉/抓取/放置；仅“中→下”力控插入段改用 RT。")
    print(f"  RT 会话：RtCommandMode + cartesianImpedance，刚度={list(RT_CARTESIAN_STIFFNESS)}，"
          f"滤波={RT_FILTER_HZ:.0f} Hz + 限幅滤波={RT_FILTER_LIMIT_HZ:.0f} Hz，状态周期={RT_STATE_PERIOD_MS} ms")
    print(f"  导纳外环：{1.0 / RT_LOOP_SLEEP_S:.0f} Hz，目标压力={RT_FORCE_TARGET_N:.1f} N，"
          f"增益={RT_FORCE_VEL_GAIN_MM_S_PER_N} mm/s/N，下压速度上限={RT_DESCENT_SPEED_MM_S:.0f} mm/s，"
          f"力EMA={RT_FORCE_FILTER_ALPHA}，死区={RT_FORCE_DEADBAND_N} N")
    print(f"  下压行程：pre_place（place 上方 60 mm）→ place 下方 {config.ASSEMBLY_NO_CONTACT_INSERT_DISTANCE_MM:.0f} mm，"
          f"接触阈值={config.ASSEMBLY_CONTACT_FORCE_N:.0f} N")
    print(f"  找槽：角速度={RT_J6_SEARCH_SPEED_DEG_S:.1f} °/s"
          f"（config J6 速度 {float(config.ASSEMBLY_J6_SPEED_PERCENT):.0f}% × 额定 {RT_J6_RATED_SPEED_DEG_S:.0f} °/s），"
          f"方向={RT_J6_DIRECTION}，J6 余量={RT_J6_LIMIT_MARGIN_DEG}°，最大转角配置={RT_J6_ROTATION_DEG}")
    effective_drop = min(float(config.ASSEMBLY_FORCE_DROP_DELTA_N), float(RT_FORCE_DROP_DELTA_N))
    print(f"  释放判据：复用 assembly.update_force_release_detector（阈值 RT/config 取小={effective_drop:.1f} N，"
          f"连续2采样 / 2.5 N×0.3 s）；另加短窗口 2 次命中（迟滞 0.75×）、突降保护（冻结 Z 目标 0.25 s）")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-after-middle", action="store_true",
                        help="与 assembly.py 相同：中件已插入后从当前位置继续装上件")
    parser.add_argument("--dry-run", action="store_true", help="只打印参数并退出，不连接机器人")
    args = parser.parse_args()
    if args.dry_run:
        _print_plan()
        return 0
    assembly.force_guided_middle_insert = rt_force_guided_middle_insert
    assembly.main(resume_after_middle=args.resume_after_middle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
