# -*- coding: utf-8 -*-
"""SR3-compatible port of the vendor's world-Z force pause/resume example.

This copy uses the current robot pose as A, not the AR demo's hard-coded points.
It descends along world -Z, pauses at 20 N, and reinitializes force control after
the measured force stays below the configured resume threshold. The stop/restart
behavior is the part being tested; motion uses the current SR3 SDK and config.
"""

import argparse
import math
import platform
import time

def poses(robot, sdk, stroke_mm):
    """Use the current SR3 pose as A instead of AR-demo coordinates."""
    start = list(call(robot.posture, sdk.CoordinateType.endInRef))
    if len(start) != 6 or not all(math.isfinite(v) for v in start):
        raise RuntimeError(f"无效当前位姿: {start}")
    end = start.copy()
    end[2] -= float(stroke_mm) / 1000.0
    return start, end


def call(fn, *args):
    ec = {}
    result = fn(*args, ec)
    code = ec.get("ec", ec.get("val", ec.get("value")))
    if code != 0:
        raise RuntimeError(f"{fn.__name__}: {ec}")
    return result


def stop_force_if_powered(sdk, robot, fc):
    """fcStop 要求上电；故障下电后不为退出力控而重新上电。"""
    if call(robot.powerState) == sdk.PowerState.on:
        call(fc.fcStop)
    else:
        print("机器人未上电，跳过 fcStop。", flush=True)


def near_pose(actual, target, position_tol=0.0001, angle_tol=math.radians(0.1)):
    if len(actual) != 6 or not all(math.isfinite(v) for v in actual):
        raise RuntimeError(f"无效位姿: {actual}")
    distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(actual[:3], target[:3])))
    angle = max(abs(math.atan2(math.sin(a - b), math.cos(a - b)))
                for a, b in zip(actual[3:], target[3:]))
    return distance <= position_tol and angle <= angle_tol


def move_l(sdk, robot, pose, speed, timeout):
    # 保留 AR 七轴的当前臂角、构型和外部轴信息。
    current = call(robot.cartPosture, sdk.CoordinateType.endInRef)
    target = sdk.CartesianPosition(pose)
    target.confData = list(current.confData)
    target.hasElbow = current.hasElbow
    target.elbow = current.elbow
    target.external = list(current.external)
    cmd_id = sdk.PyString()
    call(robot.moveAppend, [sdk.MoveLCommand(target, speed, 0)], cmd_id)
    call(robot.moveStart)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(0.1)
        state = call(robot.operationState)
        if state not in (sdk.OperationState.idle, sdk.OperationState.moving):
            raise RuntimeError(f"运动状态异常: {state}")
        if call(robot.powerState) != sdk.PowerState.on:
            raise RuntimeError("运动中机器人已下电")
        actual = call(robot.posture, sdk.CoordinateType.endInRef)
        # idle 可能是尚未启动，必须同时检查实际位姿。
        if state == sdk.OperationState.idle and near_pose(actual, pose):
            return
    raise TimeoutError("MoveL 超时，未到达目标位姿")


STOP_FORCE = 20.0
FORCE_LIMIT = 25.0
POLL_PERIOD = 0.02
# 世界 XYZ 刚度 N/m，旋转刚度 Nm/rad；需按实际机器人调试。
CARTESIAN_STIFFNESS = [1000, 1000, 1000, 100, 100, 100]


def initialize_force_session(sdk, fc, speed):
    call(fc.fcInit, sdk.FrameType.world)
    call(fc.setControlType, 1)
    call(fc.setCartesianStiffness, CARTESIAN_STIFFNESS)
    call(fc.setCartesianControlMaxVel, [0.01, 0.01, speed / 1000.0, 0.1, 0.1, 0.1])
    call(fc.setCartesianControlMaxWrench, [FORCE_LIMIT] * 3 + [2.0] * 3)
    call(fc.fcStart)
    call(fc.setCartesianDesiredForce, [0, 0, 0, 0, 0, 0])


def force_down(sdk, robot, fc, target, speed, resume_force, resume_hold, fz_bias, timeout):
    """接触暂停、撤力后重新初始化；target 始终是最初终点。"""
    vectors = [sdk.PyTypeVectorDouble() for _ in range(4)]
    raw_fz = 0.0

    def read_raw_fz():
        nonlocal raw_fz
        call(fc.getEndTorque, sdk.FrameType.world, *vectors)
        values = list(vectors[3].content())
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise RuntimeError(f"无效世界系外力: {values}")
        raw_fz = values[2]
        return raw_fz

    def read_force():
        return abs(read_raw_fz() - fz_bias)

    def sample():
        if call(robot.powerState) != sdk.PowerState.on:
            raise RuntimeError("机器人已下电，终止自动恢复")
        if call(robot.operateMode) != sdk.OperateMode.automatic:
            raise RuntimeError("已离开自动模式，终止自动恢复")
        state = call(robot.operationState)
        if state not in (sdk.OperationState.idle, sdk.OperationState.moving):
            raise RuntimeError(f"运行状态异常: {state}")
        pose = list(call(robot.posture, sdk.CoordinateType.endInRef))
        near_pose(pose, target)  # 同时校验位姿数据
        return pose, state == sdk.OperationState.idle

    def stop_and_hold():
        call(robot.stop)
        stop_force_if_powered(sdk, robot, fc)  # 暂停期间退出阻抗，保持停止位置
        deadline = time.monotonic() + 10
        while not sample()[1]:
            if time.monotonic() >= deadline:
                raise TimeoutError("等待停止超时")
            time.sleep(POLL_PERIOD)
        call(robot.moveReset)

    def requeue_remaining_line(current_pose):
        """Some controllers can end an impedance MoveL early; continue to the same endpoint."""
        call(robot.moveReset)
        current = call(robot.cartPosture, sdk.CoordinateType.endInRef)
        current.trans = target[:3]
        current.rpy = target[3:]
        cmd_id = sdk.PyString()
        call(robot.moveAppend, [sdk.MoveLCommand(current, speed, 0)], cmd_id)
        call(robot.moveStart)
        print(
            f"控制器提前 idle；从当前 Z={current_pose[2]*1000:.1f} mm "
            f"重新下发到目标 Z={target[2]*1000:.1f} mm。",
            flush=True,
        )

    initialize_force_session(sdk, fc, speed)
    if fz_bias is None:
        baseline_samples = []
        for _ in range(10):
            baseline_samples.append(read_raw_fz())
            time.sleep(0.05)
        fz_bias = sum(baseline_samples) / len(baseline_samples)
        print(f"已自动采集空载世界系 Fz 基线={fz_bias:+.2f} N。", flush=True)
    else:
        print(f"使用指定世界系 Fz 基线={fz_bias:+.2f} N。", flush=True)

    running = False
    low_since = idle_since = None
    deadline = time.monotonic() + timeout
    last_log = -math.inf
    while time.monotonic() < deadline:
        force = read_force()
        pose, idle = sample()
        now = time.monotonic()
        if now - last_log >= 1:
            if running:
                reason = "运动已下发" if not idle else "等待启动或到位"
            elif not idle:
                reason = "未恢复：等待机器人 idle"
            elif force > resume_force:
                reason = f"未恢复：外力仍高于撤力阈值 {resume_force:.2f} N"
            else:
                stable = 0.0 if low_since is None else now - low_since
                reason = f"撤力计时 {stable:.2f}/{resume_hold:.2f} 秒"
            print(f"[{reason}] idle={idle}, 世界Fz={raw_fz:.2f} N, "
                  f"偏置={fz_bias:.2f} N, |Fz-bias|={force:.2f} N, "
                  f"Z={pose[2] * 1000:.3f} mm", flush=True)
            last_log = now
        if running and force >= STOP_FORCE:
            print(f"接触反力达到 {STOP_FORCE:.1f} N，暂停下行并退出力控。", flush=True)
            stop_and_hold()
            running = False
            low_since = idle_since = None
            continue
        if idle and near_pose(pose, target):
            return
        if running and idle:
            if idle_since is None:
                idle_since = now
            elif now - idle_since >= 0.5:
                if force <= resume_force:
                    requeue_remaining_line(pose)
                    idle_since = None
                elif now - idle_since >= 10.0:
                    raise RuntimeError(
                        f"控制器 idle 且外力 {force:.2f} N 长时间未撤；保持停止，不继续下压。"
                    )
                elif now - last_log >= 1.0:
                    print(f"控制器已 idle，等待外力降至 {resume_force:.2f} N 以下再续行。", flush=True)
        else:
            idle_since = None
        if not running:
            if idle and force <= resume_force:
                if low_since is None:
                    low_since = now
                if now - low_since >= resume_hold:
                    if pose[2] <= target[2]:
                        raise RuntimeError("已到或越过终点Z，但完整位姿未到位，停止自动恢复")
                    # 清除暂停的旧指令，防止 fcStart 自动执行旧队列。
                    call(robot.moveReset)
                    print("撤力稳定，从当前位置重新初始化世界系力控。", flush=True)
                    initialize_force_session(sdk, fc, speed)
                    # 初始化期间可能再次接触，不允许直接继续下行。
                    force = read_force()
                    current_pose, _ = sample()
                    if force > resume_force:
                        print(f"初始化后外力 {force:.2f} N 超过撤力阈值 "
                              f"{resume_force:.2f} N，退出力控并重新等待撤力。", flush=True)
                        stop_and_hold()
                        low_since = None
                        continue
                    if current_pose[2] <= target[2]:
                        stop_and_hold()
                        if near_pose(sample()[0], target):
                            return
                        raise RuntimeError("初始化力控期间已到或越过终点Z")
                    requeue_remaining_line(current_pose)
                    print("MoveL 已重新下发，从当前位置继续到原终点。", flush=True)
                    running = True
                    low_since = idle_since = None
            else:
                low_since = None
        time.sleep(POLL_PERIOD)
    raise TimeoutError("下行任务超时（包含等待撤力时间）")


def run(sdk, robot, speed, stroke_mm, resume_force=2.5, resume_hold=0.3, fz_bias=0.0, timeout=300.0):
    toolset = call(robot.toolset)
    reference = list(toolset.ref.trans) + list(toolset.ref.rpy)
    if not all(math.isfinite(v) and abs(v) <= 1e-8 for v in reference):
        raise RuntimeError("当前参考系不与世界系重合，endInRef 不能直接作为世界坐标使用")
    if call(robot.operationState) != sdk.OperationState.idle:
        raise RuntimeError("请在机器人停止后运行")
    actual = call(robot.posture, sdk.CoordinateType.endInRef)
    if len(actual) != 6 or not all(math.isfinite(v) for v in actual):
        raise RuntimeError(f"无效位姿: {actual}")
    start, end = poses(robot, sdk, stroke_mm)

    fc = robot.forceControl()
    try:
        call(robot.setMotionControlMode, sdk.MotionControlMode.NrtCommandMode)
        call(robot.moveReset)
        call(robot.setOperateMode, sdk.OperateMode.automatic)
        call(robot.setPowerState, True)
        if call(robot.powerState) != sdk.PowerState.on:
            raise RuntimeError("上电未完成，不能初始化运动和力控")
        call(fc.fcStop)  # 必须在上电后清除遗留力控状态
        print(f"当前位姿记录为 A 点：{[round(v, 5) for v in start]}", flush=True)
        print(f"沿世界 -Z 运动 {(start[2] - end[2]) * 1000:.6f} mm", flush=True)
        force_down(sdk, robot, fc, end, speed, resume_force, resume_hold, fz_bias, timeout)
        print("已到达终点，X/Y 和姿态保持起点值。")
    finally:
        for fn, args in ((robot.stop, ()),
                         (stop_force_if_powered, (sdk, robot, fc)),
                         (robot.moveReset, ()),
                         (robot.setPowerState, (False,))):
            try:
                if fn is stop_force_if_powered:
                    fn(*args)
                else:
                    call(fn, *args)
            except Exception as exc:
                print(f"清理失败 {fn.__name__}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", default="192.168.2.160")
    parser.add_argument("--local-ip", default="192.168.2.199")
    parser.add_argument("--speed", type=float, default=10, help="MoveL 速度，mm/s，默认 10")
    parser.add_argument("--stroke-mm", type=float, default=30, help="从当前位姿沿世界-Z向下行程，毫米")
    parser.add_argument("--resume-force", type=float, default=2.5, help="撤力阈值，N")
    parser.add_argument("--resume-hold", type=float, default=0.3, help="撤力稳定时间，秒")
    parser.add_argument("--fz-bias", type=float, default=None,
                        help="无接触世界Fz偏置，N；默认力控启动后自动采集")
    parser.add_argument("--timeout", type=float, default=300, help="下行总超时，秒，包含暂停时间")
    args = parser.parse_args()
    numeric_args = [args.stroke_mm, args.resume_force, args.resume_hold, args.timeout]
    if args.fz_bias is not None:
        numeric_args.append(args.fz_bias)
    if not all(math.isfinite(v) for v in numeric_args):
        parser.error("力控参数必须是有限值")
    if not (0 < args.resume_force < STOP_FORCE and args.resume_hold >= 0.1 and args.timeout > 0 and args.stroke_mm > 0):
        parser.error("行程/超时必须大于0；撤力阈值需在 (0, 20) N，稳定时间至少0.1秒")
    if not math.isfinite(args.speed) or not 5 <= args.speed <= 20:
        parser.error("本示例速度范围为 5～20 mm/s")

    import setup_path  # noqa: F401
    if platform.system() == "Windows":
        from Release.windows import xCoreSDK_python as sdk
    elif platform.system() == "Linux":
        from Release.linux import xCoreSDK_python as sdk
    else:
        raise RuntimeError("仅支持 Windows/Linux")
    robot = sdk.xMateRobot(args.ip, args.local_ip)
    try:
        run(sdk, robot, args.speed, args.stroke_mm, args.resume_force,
            args.resume_hold, args.fz_bias, args.timeout)
    finally:
        call(robot.disconnectFromRobot)


if __name__ == "__main__":
    main()
