# SR3 D435 AG95 小盖子垂直抓取对比

相机当前配置：RGB BGR8 与原始深度 Z16 均为 848×480、60 FPS；对齐深度同样为 848×480。所有相机入口统一使用 config.py，启动打印实际流模式。60 FPS 是相机流配置，YOLO 推理和显示不保证达到 60 FPS。彩色、原始深度和对齐深度内参分别从当前 SDK profile 获取，旧标定图片、640×480 内参记录及手眼矩阵不会被自动覆盖。更改模式后先做一次 compare_cap_grasp 点位对比，确认结果再自动抓取。

GPU 检测：config.py 的 YOLO_DEVICE=0 使用第一张 NVIDIA 显卡，改为 "cpu" 才使用 CPU。所有相关 Windows 项目共用 `code\\.venv`；依赖锁定在上层 `requirements-code-lock.txt`，使用 `..\\sync_env.cmd` 同步。启动打印 CUDAExecutionProvider 代表 GPU 执行器已启用，若 GPU 不可用则在连接机器人之前报错。

## 自动循环抓取

日常调速只改 config.py 的 `MOTION_SPEED_SCALE`：`0.5` 半速、`1.0` 当前基准、`1.5` 加快、`2.0` 两倍指令速度，重启生效。转场、回位、抓取/放置升降、姿态旋转一起缩放，各阶段保持快慢比例。关节速度最高 100%，线速度限于 5～4000 mm/s；控制器加速度与自身限速可能使实际周期不按倍率缩短。竖直补偿与抓放距离不随速度变化。

```powershell
.\run.cmd auto_grasp
```

这条命令会驱动机械臂与夹爪。启动前把机械臂停在能看清目标、便于转场的观察位置，夹爪内留空。程序启动时记录法兰位姿和六轴关节角，然后连续执行：稳定识别盖子、移动到目标上方、垂直下降、夹紧、垂直抬升、经起始位置转场、移动到示教放置点、松开、抬升、回到起始关节位置，再识别下一目标。没有目标时等待。

窗口或终端按 Q / Esc，或终端 Ctrl+C 停止。等待运动期间仍会处理按键。停止与动作异常后发送控制器停止指令并退出，不执行恢复运动或自动开夹。软件停止不能替代硬件急停。

放置点来自 data/place_pose.json，更新它运行 `.\run.cmd teach_place`。新循环启动后不必再按 G 或修改 ENABLE_ROBOT_MOTION；专用开关是 config.py 的 AUTO_GRASP_MOTION。它只影响 auto_grasp.py，对比程序仍然只读。

预览（不发运动/夹爪指令）：`.\run.cmd auto_grasp --preview`。启动点保存在 data/auto_start_pose.json，循环记录在 data/auto_grasp_log.jsonl。放置中心 80 mm 范围内的检测会被忽略，以免重新抓取已放下的盖子。若放置区与取料区相邻，调整 AUTO_PLACE_EXCLUSION_M。

速度统一在 config.py 的 `MOTION_SPEED_SCALE` 调整，重启生效。回起点 MoveAbsJ 默认也使用倍率后的线速度；只有手动打开 `MOVEJ_USE_JOINT_SPEED` 时，`jointSpeed` 百分比才会覆盖线速度倍率。

GRASP_VERTICAL_COMPENSATION_MM 为世界竖直抓取补偿，单位 mm：负值抓浅，正值抓深。例如 -5.0 抬高抓取点 5 mm，+5.0 降低 5 mm，0.0 不补偿。自动抓取与对比程序使用同一个补偿函数，预抓取点跟随抓取点移动；示教放置点保持不变。它与 TARGET_CENTER_DEPTH_OFFSET_M（相机 Z 轴补偿，单位 m）是不同参数。

抓取上方距离 30 mm、放置上方距离 20 mm。固定姿态与 compare_cap_grasp.py 相同，不会为可达性自动改成侧抓。程序通过控制器反馈等待每段完成；IK/路径检查沿用现有适配层配置，不表示整条转场轨迹已完成现场验证。

调试对比仍用 `.\run.cmd compare_cap_grasp`，或不带参数的 `.\run.cmd`。

## 共用环境启动

Python 环境和 xCoreSDK 放在 `code` 根目录，由各项目共同使用；模型和标定数据仍保存在本项目中。推荐从本目录启动：

PowerShell 启动命令：

```powershell
.\run.cmd check
.\run.cmd handeye_calibrate
.\run.cmd teach_place
.\run.cmd
```

`check` 做离线依赖、SDK、模型实际推理和入口导入检查。`teach_place` 只读保存放置点。无参数时先拍照生成抓取位姿，再手动移动到实际点比较；拍照结果立即保存至 `data/comparisons`，最终误差追加到日志。`run.cmd teach_cap_grasp` 可单独保存实际抓取点。以上示教、比较入口不执行机械臂运动或夹爪动作。

启动器会调用 `code\\.venv`，无需先激活环境。共用环境使用 Python 3.12；同步依赖运行上层 `sync_env.cmd`。模型与标定文件仍跟随本项目，SDK 只维护一份在 `code\\repo`。

当前使用 20261124_130037 会话的标定，棋盘 8×5 内角点、25 mm 格长，位置残差 10.29 mm、旋转残差 1.38 度；练习阶段接受当前结果，不要求先重标定。工具偏移 195 mm 沿用原设备；盖子厚度未知，深度补偿为 0。固定姿态近似世界竖直向下（约 0.46 度倾斜），不会沿用瓶子的侧抓逻辑。

## 使用顺序

1. `.\run.cmd handeye_calibrate`：可选，后续需要更新标定时，按 config.py 中的内角点数量与实测格长采集至少 20 个不同姿态。
2. `.\run.cmd teach_place`：手动移到放置点，回车保存。
3. `.\run.cmd`：窗口 Enter/S 拍照，保存预测后手动移动到实际抓取点，回车比较。
4. `.\run.cmd teach_cap_grasp`：可选，单独保存人工抓取点。

## 配置

首次使用主要检查 `config.py` 的 `ROBOT_IP`、`LOCAL_IP`、`CAMERA_SERIAL`、`GRIPPER_GRASP_OFFSET_TOOL_M` 和 `TARGET_CENTER_DEPTH_OFFSET_M`。抓取类别改 `TARGET_CLASS_NAME`：当前模型类别为 `外盖`、`下`、`中`、`上`，默认 `外盖`；设为 `None` 会从所有类别里选择置信度最高的检测。程序启动时会检查类别名是否属于模型。

`DISABLE_CONTROLLER_COLLISION_DETECTION = True` 会在运动准备阶段通过 xCoreSDK 关闭 SR3 控制器碰撞检测；设为 `False` 可保留控制器当前设置。SDK 调用失败时程序会停止，不继续准备运动。

模型是 ONNX 检测模型，因此深度采用检测框中心区域的中位数。自动抓取、抓取对比和装配程序规划垂直抓取目标时使用 `config.py` 中固定的 `VERTICAL_GRASP_RPY`，不要求机械臂启动时的观察姿态也朝下。`GRASP_TOOL_Z_ROTATION_DEG` 在该垂直姿态上调整夹爪开口方向。误差通过只代表当前标定、工具偏移和深度补偿的联合结果，不代表已经完成实际抓取。

依赖已经安装，requirements-lock.txt 记录实测版本，setup.cmd 优先使用锁定版本重建。data/environment_report.json 记录实际导入路径与设备检查结果。


GRASP_TOOL_Z_ROTATION_DEG controls rotation around the gripper local tool Z axis (the vertical approach axis). Set it to 180 to flip the jaw opening direction while preserving the downward approach. Automatic grasp and compare use the same setting. Run auto_grasp.py --preview to inspect the planned pose before a physical trial.


Horizontal XY grasp correction is set by GRASP_HORIZONTAL_X_COMPENSATION_MM and GRASP_HORIZONTAL_Y_COMPENSATION_MM in config.py. X is the gripper opening direction; Y is the horizontal direction perpendicular to X. Positive and negative values move along the corresponding axis. The existing GRASP_VERTICAL_COMPENSATION_MM remains the world vertical adjustment (positive means deeper). These corrections affect grasp targets only, not taught placement poses.


Approach and lift heights are independently configurable in config.py: AUTO_GRASP_APPROACH_M and AUTO_GRASP_LIFT_M for picking, AUTO_PLACE_APPROACH_M and AUTO_PLACE_LIFT_M for placing. Values are meters measured vertically above the grasp or taught place point. The defaults are 0.060 m (60 mm) each; the automatic program prints all four values at startup.




Three-part nested assembly is a separate entrypoint: run .\run.cmd assembly.py. At startup it moves to saved observation joints in data/auto_start_pose.json and opens the gripper. For the middle-on-lower step only, it moves an extra `ASSEMBLY_RGB_FINE_VIEW_LIFT_MM` (default 100 mm) above pre-place before capturing RGB-D, increasing the camera working distance. It finds the lower part by YOLO, locates the small round head center in RGB, and obtains depth near both the head center and whole-part center. The local head depth is preferred; if it has too few valid pixels, the whole-part center depth is used because the head and body centers share XY. The detector-region depth is a final fallback. If no valid depth is available, the program stops above the support instead of assuming the head lies on the support plane. Fine localization first uses `ASSEMBLY_RGB_FINE_DETECTION_CONFIDENCE` (default 0.10), then retries at `ASSEMBLY_RGB_FINE_FALLBACK_CONFIDENCE` (default 0.005) if no candidate has a valid part contour. A fallback detection must pass both head and body silhouette checks before its depth is used. The computed XY correction is applied directly without a distance cap. The diagnostic image marks the YOLO box center, whole-part center, and head center with its depth source. After localization, the arm returns to the corrected pre-place pose. For the middle-on-lower step, force feedback is initialized there with zero desired force. One continuous downward MoveL covers the pre-place-to-place travel plus the configured free-insertion search distance; measured world-Z force is monitored throughout. When the additional measured reaction relative to the pre-motion baseline reaches `ASSEMBLY_CONTACT_FORCE_N`, it stops the downstroke and rotates only J6. A confirmed force drop into the low-force band after J6 rotation marks the insertion successful and allows the program to release the middle piece and proceed to the upper piece. Reaching the configured extra downstroke without contact remains unverified and stops while holding the piece. Configure force, fine-localization and motion values in config.py.

When both class-filtered RGB-D thresholds miss, fine localization makes one final RGB candidate pass across all model classes at ASSEMBLY_RGB_FINE_CROSS_CLASS_CONFIDENCE (default 0.001). A candidate is accepted only if both the small head and full-part white RGB contours pass shape checks. This handles class-score swaps such as the lower piece being scored as “upper” while still checking the part's RGB shape before using its aligned depth.

If all YOLO candidate boxes fail the contour checks, fine localization projects the previously detected support point into the current RGB image, searches a configurable square ROI around that prior, and segments the white part directly from RGB. The fallback is restricted to that predicted area and still requires both RGB silhouette checks. Set ASSEMBLY_RGB_FINE_SEARCH_RADIUS_PX in config.py to adjust the ROI radius.

Set ASSEMBLY_RGB_FINE_LOCALIZATION to 1 to enable pre-place RGB-D fine localization or 0 to skip it. With 0, the program uses the coarse vision point and configured assembly offsets.

Assembly grasps reuse GRASP_TOOL_Z_ROTATION_DEG and the tuned GRASP_HORIZONTAL_X_COMPENSATION_MM, GRASP_HORIZONTAL_Y_COMPENSATION_MM, and GRASP_VERTICAL_COMPENSATION_MM values. The drop placement surface itself is detected visually; ASSEMBLY_RELEASE_CLEARANCE_M controls the gap above it.

If the middle piece has already been inserted into the lower piece and the prior assembly process stopped before releasing it, continue from the current insertion pose with `..\.venv\Scripts\python.exe assembly.py --resume-after-middle` from this project folder, or `..\run.cmd assembly --resume-after-middle` from the project folder. Resume mode opens the gripper at the insertion pose, lifts vertically, returns to the observation pose, and runs only the upper-on-middle step. Use this only while the robot remains at the just-completed middle insertion pose.

Assembly placement centering is independent from grasp correction: tune ASSEMBLY_HORIZONTAL_X_OFFSET_MM and ASSEMBLY_HORIZONTAL_Y_OFFSET_MM in config.py (mm). X follows the jaw opening direction; Y is horizontal and perpendicular. Positive/negative moves along each axis. Start with small changes such as 1-2 mm and adjust based on observed concentric error. These offsets affect placement only; the already-tuned grasp corrections remain unchanged.

RGB-D fine-localization trim is independently adjustable with ASSEMBLY_RGB_FINE_X_COMPENSATION_MM and ASSEMBLY_RGB_FINE_Y_COMPENSATION_MM. It is added to the measured RGB-D correction only for the middle-on-lower alignment. The axes match the existing assembly offsets: X follows jaw opening, Y is perpendicular in the horizontal plane. Positive/negative values move the commanded center along those axes. The run log reports the visual correction, fine trim, and resulting total separately. Current assembly offsets and fine-localization trims are 0.0/0.0 mm. Grasp XY compensation is also 0.0/0.0 mm, and grasp Z compensation is -5.0 mm.


Standalone force-guided insertion test: run .\run.cmd force_cycle. It does not use the camera, vision model, or gripper. First use Robot Assist Quick Adjustment to make the tool point vertically down, then start the program; current pose is A. It preflights the configured downward travel, then repeatedly calls the same `force_guided_middle_insert()` routine as the assembly workflow: a continuous downstroke with the configured desired downward force, reaction threshold, continuous J6-only rotation, force-drop detection, and return to A. If no contact occurs by the configured free-insertion depth it skips J6 rotation and returns to A. The loop stops with Ctrl+C. Tune the shared ASSEMBLY_* parameters in config.py. This is an experimental physical-motion test; it has not been run here.

`ar_world_z_example.py` is the vendor example copied and adapted to the current xMate SR3 SDK. It now takes the current pose as A (no vendor AR fixed coordinates), uses a 20 N pause threshold, and accepts `--stroke-mm` (default 30). Run it with the project interpreter from this folder; it specifically exercises the vendor-style fcStop/fcInit resume path. Do not use it with another robot model or an unconfigured tool/load.

After each fcStop, the force controller is initialized again with fcInit and its impedance/limits are reapplied before the next cycle.
