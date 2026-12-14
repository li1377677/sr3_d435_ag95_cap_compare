# SR3 D435 AG95 装配项目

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

