# Steward · Ascend 三路渲染

在 212 的 `jpl_drive` 容器中使用。CPU 执行 Steward WorldSim、MuJoCo 和控制器，单张 Ascend 910B3 负责三路 RGB、深度、实例 ID、动态阴影和 PBR 着色。环境依赖 MuJoCo 3.5.0、CANN 9.0.1、torch_npu、Ascend Triton、Steward 源码与 `bundle/` 场景。生成视频另需 FFmpeg。

## 在 212 运行

从 Steward 仓库根目录开始，确保同级目录有 [mujoco-warp-npu](https://github.com/jpl917/mujoco-warp-npu)。场景资源需单独准备。将 RoboCasa365 场景放入 `ascend_render/bundle/robocasa365-<场景名>/`，或将包含这些目录的压缩包放在 `ascend_render/source.zip`，首次运行时会自动解压。抓取和开柜门使用 `open-cabinet`。

```bash
cd ../mujoco-warp-npu
app=../steward/ascend_render
run_render() {
    bash scripts/run-212.sh 2 env NPU_DEVICE=2 TASK_QUEUE_ENABLE=0 taskset -c 158-167 \
        bash "$app/run_t2.sh" "$@"
}

# 仅首次或修改内核后编译。212 已装好两个后端。
# bash scripts/run-212.sh 2 bash "$app/build.sh"
# run_render build

run_render benchmark.py --backend t2 --ss 1 --segmentation
run_render benchmark.py --backend t2 --ss 1 --segmentation --host
run_render benchmark.py --backend stock --segmentation
run_render benchmark.py --backend strip --ss 2 --segmentation
run_render scenes.py --backend t2 --ss 1 --segmentation
```

卡号 2 和 CPU 158–167 对应这台服务器的 NUMA 拓扑。只使用 SpatialRT 时，编译 `build.sh` 后可直接在容器的 `ascend_render/` 下运行 `python benchmark.py`。T2 的 `build` 命令要求新的构建目录。已有安装可通过 `STEWARD_NPU_TEX_VENDOR` 指定。切换 Steward 版本后请复测，融合版使用了 `46c87bc53a` 的 DeviceBatchFrame 内部接口。

## 在 Steward World 中启用

在配置好 CANN、torch_npu 和上述两个算子的环境里，从仓库根目录运行。这里以物理卡 6 为例，按实际分配修改卡号。

```bash
export NPU_DEVICE=6
export STEWARD_RENDER_BACKEND=ascend_render
bash ascend_render/run_t2.sh ../steward/scripts/render_world_gallery.py phase0-kitchen \
    --width 320 --height 240 --out build/gallery
```

`run_t2.sh` 会切换到 `ascend_render/`，保留显式指定的后端。未指定时仍使用 `npu_tex`。直接启动 Steward 时，请把仓库根目录、`steward/src` 和 `steward/npu/src` 加入 `PYTHONPATH`，并先加载 T2 算子环境。

仓库内使用共享 MuJoCo 端口的基准也识别上述开关。直接启动端口时可单独设置 `STEWARD_BENCH_RENDERER=ascend_render`，显式设置 `native` 可保留原生渲染。Steward 基准启动器对 ALOHA、MetaWorld、LIBERO 及两个变体、MolmoSpaces、VLABench 和 RoboCasa 通过插件接口兼容旧版适配包。端口进程需要能导入本仓库、`steward_npu`、MuJoCo、torch_npu 和 Triton。设置该开关不会将 PyBullet 或 SAPIEN 转换成 MuJoCo，也不改变任务自身的版本依赖。

支持球体、胶囊体、椭球体和地面。平面为零的半轴按场景 `stat.extent` 的两倍展开，超出范围的远景会截断。对于 ALOHA 一类无材质、固定三平行光且只有一盏投影的模型，按模型灯光和相机头灯着色，使用远距离投影近似平行光阴影。

World 的自由相机和具名相机按请求尺寸输出 RGB、米制深度和实例 ID。每次 `update_scene` 后首次读取会在当前进程的指定卡上执行融合渲染，后续读取复用同一帧。支持方形像素的透视相机。切换视场角或可见几何时会重新录制计算图。批量三路采集仍使用下方的 `Cameras` 接口。

## 相机接口

```python
from views import Cameras

cams = Cameras(w, size=256, devices=1, backend="t2", ss=1, segmentation="body")
try:
    rgb, depth_m, body = cams.capture(w.data)[0]
    target = body == w.model.body("door_obj_main").id
finally:
    cams.close()
```

每张卡返回一组张量。单卡视角依次为左、右、腕部。图重放会复用缓冲区，跨帧保留结果需在下次提交前 `clone()`。灯位由创建相机时的姿态决定，复现 RGB 时应从同一初始状态创建相机。

| 输出 | 单卡形状 | 约定 |
| --- | --- | --- |
| RGB | [3, H, W, 3] | uint8 |
| 深度 | [3, H, W] | float32，米，背景为 0 |
| `segmentation=True` | [3, H, W, 2] | int32，(geom_id, 5)，可选 (site_id, 6)，背景为 (-1, -1) |
| `segmentation="body"` | [3, H, W] | int32，MuJoCo 刚体 ID，背景为 -1 |

默认 `Cameras(w)` 使用 `strip`、`ss=2`，仅返回 RGB 和深度。两个后端都可标注可见 geom。刚体模式按 `geom_bodyid` 合并同一刚体上的几何体，多关节物体仍有多个 ID。

两档均保留相机原始网格。T2 的光照使用插值后的网格法线。`ss=1` 保留原生分辨率，对台阶状边缘做局部平滑，并在低对比度区域恢复纹理细节。`ss=2` 每轴两倍采样，线性 RGB 取均值，深度和 ID 同取最近子样本。GGX 材质缺失参数按材质族估计。

`strip` 和 `t2` 默认开启静态与动态投影。用 `Cameras(w, shadows=False)` 或给 `benchmark.py`、`scenes.py` 和 `checks.compare` 加 `--no-shadows` 关闭。`--shadows` 可显式开启。开关与 `sites` 独立，关闭投影时保留 PBR 光照、环境遮蔽和反射，输出名带 `-no-shadows`。`stock` 沿用主分支配置。

### 可选的 MuJoCo site 状态标记

RoboCasa365 的 OpenCabinet（seed 257）用 `burner_on` 圆柱 site 表示红色灶圈。默认 `sites=False` 跳过这层，保留灶台本身的材质。需要与主分支 T2 对齐时，使用原生采样和以下配置。

```python
from contextlib import closing
from views import Cameras

with closing(Cameras(w, backend="t2", ss=1, sites=True, segmentation=True)) as cams:
    rgb, depth_m, seg = cams.capture(w.data)[0]
    visible_sites = seg[..., 1] == 6
    site_ids = seg[..., 0][visible_sites]
```

- 两个后端共用 T2 的 site 网格和材质取色规则。按 MuJoCo 默认组（0–2）和有效 alpha ≥ 0.01 筛选。通过筛选后按不透明表面着色，受前景遮挡。标记不写入时间滤波历史，也不参与反射和投影。
- 标记与场景比较深度，胜出的样本同时更新 RGB、深度和标签。`segmentation=True` 返回 `(site_id, 6)`，刚体模式取 `site_bodyid`。超采样时深度和标签仍取最近子样本。不同后端的边缘覆盖可能略有差异。
- 每次提交读取当前颜色和位姿。手动修改位置后先执行 `mj_forward` 更新位姿。可见集合、形状或尺寸改变会重建标记网格并重新录制 NPU 图，该帧可能更慢。

```bash
run_render -m checks.sites
run_render benchmark.py --backend t2 --ss 1 --sites --segmentation --host --pipeline
```

`checks.sites` 在抓取和开双柜门共 15 个姿态上逐帧对照主分支 npu_tex 的标记掩码、ID、颜色和深度，并检查原地换色、隐藏和恢复。对照图位于 `results/sites/`，上排为 npu_tex，下排为开启标记的融合版。`scenes.py` 和 `checks.compare` 同样支持 `--sites`。

### 分辨率与视角

`Cameras(size=...)` 以同一边长批量渲染方形画面，默认 256。画质与性能对比均使用各自场景或示范的宽高，三种渲染器在同一任务中保持相同的三路视角。RoboTwin 的 320×240 计时包含 320×320 的渲染、回读和中心裁切。下面仅列出本次使用的样本，宽在前、高在后。

| 输入 | 每路尺寸与来源 | 测试视角 |
| --- | --- | --- |
| RoboCasa365 · open-cabinet | 256×256，场景 scene.json 中的相机内参 | 左、右、腕 |
| LIBERO-Spatial · 黑碗放盘 demo_0 | 128×128，HDF5 中的 agentview_rgb 与 eye_in_hand_rgb | 两路记录视角，另加模型中的 sideview |
| RoboTwin 2.0 · 方块排序 episode0 | 320×240，HDF5 中的四路 RGB | 头部、左腕、右腕，未用前视 |

通过 `STEWARD_RENDER_BACKEND=ascend_render` 渲染时，如果近裁剪距离等于 MuJoCo 默认的场景尺度（`model.stat.extent`）的 1%，后端将它限制在 1.2 cm 以内，避免腕部相机裁掉夹持物体。这个判断适用于所有视角，显式指定相同数值时也会生效。其他近裁剪值和远裁剪值保持不变。后端只调整渲染参数，不改写模型或相机内参。

### 场景材质和灯光

设置 `STEWARD_RENDER_BACKEND=ascend_render` 后，World 和使用同一入口的基准从当前 MuJoCo 模型读取外观，无需改写示范或指定数据集名称。`Cameras(backend="t2")` 使用相同的着色路径。

- 同一张 RGB 或 RGBA 贴图只上传一次。每个几何体独立保存颜色、高光、光泽、自发光和实例 ID。RGBA 贴图使用颜色通道，透明度仍取几何体或材质的 alpha。
- 沿用 T4 的立方体贴图投影规则，按三角形中心选面，在接缝处拆分顶点，保留原三角形与实例 ID。跨面的长三角形仍可能出现接缝。PBR 路径优先使用材质粗糙度，缺失时可从非默认的 `shininess` 推算。
- 模型提供灯光时，读取头灯、平行光、点光和聚光的颜色、方向、衰减与锥角。随刚体运动的灯光使用当前帧位姿。默认允许投影，最多为一盏声明投影的固定灯生成阴影。全部灯光关闭投影时不额外造影。天空盒只显示在背景，不参与环境照明。
- 常规 MJCF 场景按局部观察方向计算高光，分别累加漫反射与镜面反射，再调制贴图。粗糙度和金属度近似为高光宽度和强度。无纹理坐标的网格在硬边处使用面法线，保留原三角形和实例 ID。多灯单帧渲染减弱边缘锐化，降低 LIBERO 碗沿和夹爪的锯齿。
- ALOHA 一类无材质、固定三平行光且仅一盏投影的模型，在 NPU 上按原始顶点计算头灯与三盏灯的高光并在三角形内插值。阴影图为 384×384。带 `ascend_key` 的场景沿用专用布光。无灯且仅有默认头灯时沿用 PBR 回退。导入时已丢失的原始材质、光照和背景无法由渲染后端恢复。
- T2 对只有世界刚体、带贴图和网格、无灯且使用默认头灯和无天空盒的导入场景，按像素覆盖范围过滤纹理，减弱投影，并用可见地面颜色或浅灰色填充背景。盒体的 `texuniform` 按各面的实际尺寸平铺。
- 可选任务分割用 `Cameras(w, segmentation="task")` 或 `renderer.enable_segmentation_rendering(task=True)`。输出单通道 int32，未命中为 -1，固定布景和名称以 `robot` 开头的机械臂根节点下的连杆为 0。其余按运动树根刚体 ID 分组，平移关节和 `gripper` 子树独立标记。ID 只在当前模型内有效。默认分割仍返回 MuJoCo 对象 ID 和类型。
- 使用 `run_render -m checks.appearance` 检查共享贴图、移动灯光、背景颜色和实例 ID。

对照 LIBERO-Spatial 黑碗放盘示范时，用 `Cameras(w, size=128, ss=1, backend="t2", temporal=False)` 逐状态回放。该文件的 `data/demo_0/obs` 第 i 张图需上下翻转，与 `states[i+1]` 配对。仅主视和腕部有原图，侧视只参与三路渲染。其他轨迹需核对各自的分辨率和状态偏移。

### RoboTwin 2.0 三路预览

`checks.robotwin` 只适用于 `blocks_ranking_rgb` 的 `aloha-agilex_clean_50/data/episode0.hdf5`。准备阶段需要 h5py、pycollada、NumPy 和 Pillow。输入为 RoboTwin 源码及其资产目录和原始 HDF5。输出到单独的构建目录，避免与其他场景混用。

```bash
python -m checks.robotwin --build build/rt --prepare "$ROBOTWIN_ROOT" "$EPISODE0_HDF5"
bash run_t2.sh -m checks.robotwin --build build/rt --ss 2
```

预览写入 `results/robotwin/`。转换时从各路 RGB 读取宽高并写入 `resolution.npy`，旧转换结果需重新生成。预览按内参与原始宽高计算视场，使用覆盖完整画幅的方形画布，按中心取出原尺寸区域。例如 320×240 会从 320×320 上下各裁去 40 行，不拉伸画面。当前要求三路尺寸相同、宽高为偶数、主点居中且横纵焦距相等。

工作台场景用 `ascend_key`、`ascend_fill_left`、`ascend_fill_right` 和水平的 `ascend_worktop` 启用专用光照。参照 T4 的 GGX 路径，环境光和主光保留 RGB 强度，两侧点光按距离平方反比提供彩色漫反射。三路相机共用一张主光阴影图。默认桌面为哑光白色（`reflectance=0`，`roughness=0.78`）。双臂沿用原始 DAE 网格、逐角法线和 RGB 色序，相机外壳和支架用盒体近似。旧场景中已交换的红蓝通道需重新执行 `--prepare` 修复。

本例读取记录的关节指令与相机外参。HDF5 没有方块的逐帧物理状态，方块大小和指间偏移是针对 episode0 的估计值，夹持时跟随末端位姿，松开后近似下落。该预览用于比较画面，不能验证抓取成功率。对照此样本的 `observation/{head,left,right}_camera/rgb` 时，将 OpenCV 解码的 JPEG 数组直接作为 RGB 使用。可核对机械臂上的红色 X 和最终从左至右的红绿蓝方块。用 `--ss 1` 测单采样性能，`--ss 2` 用于超采样预览。

其他 MJCF 场景也可给固定主光命名 `ascend_key`。相机初始化时读取灯位与方向，用 diffuse 和 ambient 的通道均值之和调节整体亮度，按直射分量占比控制投影深浅。没有该灯时继续从相机位置估计主光。

### T2 材质

以下效果在 `backend="t2"` 时默认启用。三路主相机保留原网格。

- 纹理以 1024×1024 为基准生成 11 级 mipmap。按屏幕上相邻像素的 UV 变化估算采样层级，在相邻两级做三线性过滤。
- 透明材质单独绘制，在不透明物体的时域滤波后合成。只混合最近一层的材质色，不模拟多层折射。深度和实例 ID 仍取最前方表面。
- 从静态反光盒体中选一个平面，优先选择水平台面。镜像相机使用简化着色，256×256 主图对应 64×64 倒影，柔化后按材质反射率混合。无合适反射面时跳过此步骤。

### T2 连续帧

当 `backend="t2", ss=1` 时，默认使用前一帧的 RGB。用当前命中点的刚体局部坐标、上一帧刚体变换和相机外参定位历史像素。深度或刚体不符时丢弃历史颜色，其余颜色被约束在当前邻域的范围内。深度和实例 ID 始终来自当前帧。极细线条仍可能因单次采样闪烁。

- 连续回放时每个时间步都要调用相机，复现某一帧需要相同的历史。时间回退或间隔超过 0.1 秒时自动重置。跨镜头或仿真时间连续的场景重置，先调用 `cams.reset_history()`。
- 独立帧渲染可传 `temporal=False`。SpatialRT 和四倍超采样模式不读历史帧。

## 回归与对照

在上面的 shell 中执行。首次核验先跑 `ref` 生成主分支标签，再跑 `t2 1` 生成刚体对照所需的几何体样本。

```bash
run_render -m checks.verify
run_render -m checks.verify --compare
run_render -m checks.optics
run_render -m checks.temporal
run_render -m checks.segmentation smoke
run_render -m checks.segmentation ref
run_render -m checks.segmentation t2 1
run_render -m checks.segmentation body
run_render -m checks.segmentation t2 2
run_render -m checks.segmentation strip 2
run_render -m checks.compare --task grasp --backend t2 --ss 1
```

- `checks.verify --compare` 依赖 212 保留的 `results/grasp.bin`、`results/doors.bin`，按原始 SpatialRT 配置核对全轨迹深度。
- `checks.optics` 检查纹理重复与缩小过滤、透明层遮挡和反射对颜色、深度及实例 ID 的影响。
- `checks.temporal` 检查暂停时输出是否稳定、清空历史后的 RGB 是否与独立渲染一致，以及深度和实例 ID 是否受历史影响。
- `checks.segmentation` 比较 15 个关键姿态的三路 ID，检查 qpos、深度和背景。标签参考为主分支 npu_tex，其中还包含可见 site 的 (site_id, 6)。比较几何体掩码时需要同时检查类型和 ID。刚体导出包括名称映射、原始掩码和预览。
- `checks.compare` 在同一仿真状态生成上下对照视频和深度差统计，上排为 npu_tex，下排为指定后端。视频按仿真时间 20 Hz 编码。
- `benchmark.py` 执行 126 步双指抓取和 460 步开双柜门。计时含控制、物理、渲染和同步，排除预热、策略推理和落盘。每步推进 50 ms。默认输出留卡，`--host` 逐步回读，`stock` 固定为单卡同步回读。`--pipeline` 仅适合下一步控制可先读取物理状态的场合。
- `scenes.py` 在洗碗机、咖啡机和剩菜装碗场景各执行 64 步运动，检查适配和帧率，不判断任务成功。

## 目录

| 位置 | 用途 |
| --- | --- |
| `views.py` | 公开接口 `Cameras`，管理多路相机、提交和同步 |
| `renderer/view.py` | 单卡计算图、渲染调度、采样和输出格式 |
| `renderer/strip.py`、`renderer/fusion.py` | SpatialRT、T2 两个后端 |
| `renderer/assets.py`、`renderer/materials.py`、`renderer/resolve.py` | 原始网格、材质与阴影、时域抗锯齿 |
| `kernel/` | Ascend C 投影、光栅化和共享头文件 |
| `tasks.py`、`physics.py`、`controller.cpp` | 任务、仿真和控制 |
| `benchmark.py`、`scenes.py` | 操作任务、跨场景测试，共用 `checks/timing.py` 的计时循环 |
| `checks/` | 几何、深度、阴影、连续帧、分割和主分支对照 |
| `build/` | 控制器、原生库、T2 算子和场景缓存 |
| `results/benchmarks/`、`results/checks/` | 当前性能和验证输出，历史数据留在原位置 |
