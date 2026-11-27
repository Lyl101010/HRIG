# HRIGNet 最小可行实验方案

> 所属目录：`01_选型与实验方案/` · 返回 [基线选型总览](基线选型总览.md) · [研究首页](../研究首页.md)

本方案只解决一个核心问题：**以最低时间与算力成本，在单张 RTX 3090（24 GB）上实测 HRIGNet 生成真实夜雨图的效果，并与同输入的 IntrinsicWeather 基线直接对照，拍板它是否适合作为正式主基线。**

核心原则：**先在 AutoDL 无卡模式配好环境、权重与数据，再切有卡模式直接用作者现成权重跑 3 张固定 `512 × 512` 典型场景（× 轻/中/重 3 档渲染雨层，共 9 组推理），暂不急于拉取全量 BDD100K、不从头重训，也暂不展开目标检测。** 跑出 9 组同框对比拼图（含亮区局部放大）后，效果优劣立即可判。

---

## Step 1：无卡模式备齐三项基础材料（✅ 已完成并通过 `PREFLIGHT_OK`）

1. **拉取代码并配置数据盘隔离环境**
   - 代码仓库：已 Fork 至个人仓库 [Lyl101010/HRIG](https://github.com/Lyl101010/HRIG)（`upstream`：[kb824999404/HRIG](https://github.com/kb824999404/HRIG)；远端落位于 `/root/autodl-tmp/hrig_exp/HRIG`，已将 `origin` 切到个人 Fork、`upstream` 指向原仓库）。
   - 官方依赖偏旧（Python 3.8 / PyTorch 1.11.0+cu113 / PyTorch-Lightning 1.4.2）。因 AutoDL 无卡容器内存上限为 2 GiB，`conda 4.10.3` 解析全量元数据会 OOM，已改为在数据盘创建独立 `venv`（`/root/autodl-tmp/hrig_exp/conda_envs/hrig`，Python 3.8.10 + 阿里云镜像直装 `torch==1.11.0+cu113` 与全套依赖），零污染系统盘。
2. **下载现成权重并完成路径/单卡补丁（跳过首轮重训）**
   - 通用 VQGAN 自编码器权重：`vq-f4/model.ckpt`（722 MB，经 `hf-mirror` 拉取至 `models/first_stage_models/vq-f4/model.ckpt` 并校验键名通过）。
   - GDM + HRIGNet 任务权重（512 × 512）：通过 [CARLARain 权重说明](https://github.com/kb824999404/CARLARain#prepare-model-weights) 对应百度网盘（`pwd=i4zi`）仅拉取所需的 2 个压缩包并解压至 `HRIGNet/logs/`（跳过 `CRIGNet` / `RainControlNet` 等其余 26+ GB 无关内容）：
     - GDM：`2023-10-19T19-31-52_blender-gdm-rainlayer-hw512-f4-em3/checkpoints/epoch=000099.ckpt`（4.3 GB）
     - HRIGNet：`2023-10-21T21-50-57_blender-hrig-rainlayer+masked-gdm512-hw512-hybrid-unet128-em3/checkpoints/epoch=000098.ckpt`（6.6 GB）
   - 通过 [03_phase1_patch_and_grid.py](../04_AutoDL复现脚本/03_phase1_patch_and_grid.py) 与 [04_run_3scenes_autodl.sh](../04_AutoDL复现脚本/04_run_3scenes_autodl.sh)（`--prepare-only`）完成代码与配置补丁：替换模型 YAML 中写死的本地权重路径、将 `lightning.yaml` 改为单卡 `gpus: 0,`、为 `predict_real.py` 补全固定随机种子与显存/耗时记录，并完成纯 CPU `RainBlenderReal` 干跑校验（`PREFLIGHT_OK`）。
3. **固定 3 张 `512 × 512` 对照场景与 3 档渲染雨层**
   - **输入场景（3 张，含同输入 IntrinsicWeather 基线）**：统一归档于 `04_AutoDL复现脚本/phase1_inputs/`，覆盖三类典型光照工况：
     1. `01_warm_yellow_street.png`（暖黄色灯光的城市街道）
     2. `02_modern_city_road.png`（现代城市道路与高楼）
     3. `03_tree_lined_night_road.png`（路灯下的林荫夜间道路）
   - **渲染雨层（3 档，固定种子 `seed=42`）**：实测确认官方 `epoch=000098.ckpt` 仅在垂直雨 `wind_0_0_0_0` 上训练（初次从 `rain-mask-wind.tar.gz` 流式抽样到的 `wind_-0.9` 极端横风掩码会触发 OOD 黑条）。最终统一采用 [HRIDataset](https://huggingface.co/datasets/Ian824/High-Resolution-Rainy-Image/tree/main/HRIDataset) 官方 `wind_0_0_0_0` 垂直雨层（`citystreet/sideinner/{10,50,100}mm/wind_0_0_0_0/rain_layer/frame_0010.png`），原生 `2048 × 1024` 居中裁剪 `512 × 512` 并提取 Alpha 通道掩码，对应 **轻雨（`10mm`） / 中雨（`50mm`） / 重雨（`100mm`）** 各 1 张，与 3 张场景组合为 **9 组推理样本**。

---

## Step 2：切有卡模式一键推理与目视验收（✅ 已完成，结论归档见 [首轮推理验收报告](../03_实验记录与结果/01_HRIGNet首轮推理验证/首轮推理验收报告.md)）

切回 RTX 3090 有卡模式后，执行 `/root/autodl-tmp/run_gpu_infer.sh`（调用 `04_run_3scenes_autodl.sh --infer-only`），一次完成全部 **3 场景 × 3 档雨强 = 9 组** `512 × 512` 推理（`--useResize True --steps 50 --seed 42`）与自动拼图。

脚本自动为每组生成横向 5 栏对比拼图：**`Original` / `IntrinsicWeather` / `Rain Mask` / `HRIGNet` / `Bright-region zooms`（2 处最亮区域局部放大对照）**，重点检查以下四项：

| 检查维度 | 合格表现 | 异常表现 |
| --- | --- | --- |
| **1. 雨效真实感与雨强可控性** | 路灯/车灯照亮区雨丝清晰，暗处自然减弱，轻/中/重三档雨量过渡明显 | 雨丝生硬浮于画面表面、暗部异常发亮、三档差异不明显或几乎看不出下雨 |
| **2. 光照保持** | 路灯、车灯、暖黄街灯的位置、主色与光晕自然稳定，不劣于或优于 IntrinsicWeather | 灯光明显变色、过曝糊团、出现异常色斑或画面整体泛白变昼 |
| **3. 结构保持** | 车辆、道路边界、树冠与建筑轮廓清晰准确 | 物体畸变、小目标被雨纹吞没或边缘出现扩散伪影 |
| **4. 整图干净度** | 整张 `512 × 512` 画面过渡连贯自然（后续扩至 BDD100K 宽屏分块时再重点核查拼缝） | 局部偏色、块状伪影或明显涂抹感 |

同步自动记录 `run_metrics.json` 中的两项运行指标：**峰值显存占用（MiB/GB）**与**单张推理耗时（秒/图）**。

---

## Step 3：依据结果拍板分叉（✅ 已拍板：情况 A，正式敲定 HRIGNet 为主基线）

完成 Step 2 后，直接按以下三种情况决策，不反复内耗：

### 情况 A：视觉效果达标，或暴露的短板恰好对应拟改进方向（最理想）

- **结论**：**正式敲定 HRIGNet 为主基线。**
- **后续动作**：
  1. **按需扩展真实驾驶夜图验证**：如需进一步摸底行车记录仪宽屏场景与分块推理表现，再补充小批 BDD100K `night + clear` 样张验证。
  2. **摸底单卡重训成本**（后续改进架构/损失必经重训）：下载 [HRI 配对数据集](https://huggingface.co/datasets/Ian824/High-Resolution-Rainy-Image/tree/main/HRIDataset)，按 `512 × 512`、`batch = 1` 短跑几百步 GDM，再冻结 GDM 短跑几百步 HRIGNet，实测 RTX 3090 单轮耗时与显存余量。
     > 注：公开的 `trainset.json`（1,900 对）和 `testset.json`（500 对）比论文报告规模（2,500 / 700 对）少了 `lane` 目录样本；对应文件在目录中实际存在，按论文全量重训时补全清单即可。
  3. **切入核心创新**：固定同一批输入图、雨层与随机种子作为基线对照，按 [夜间光照保持与解耦思路](夜间光照保持与解耦思路.md) 逐步加入人工光源保持与环境光分离模块，与原版逐项比对。

### 情况 B：推理跑通，但视觉效果存在明显硬伤（如游戏渲染感重、严重偏色/吞灯光）

- **快速横向排查**，避免盲目重训：
  - 基于同一批 **3 张固定对照场景**，对比已有的 **IntrinsicWeather** 结果，并按需补跑 **CycleGAN-Turbo**（官方 `clear_to_rainy` 单步推理）或 **FlowEdit（SD3）**。
  - 判断究竟是“所有非夜雨预训练权重在夜图上都存在域差距”，还是“仅 HRIGNet 域迁移不佳”。
- 若确认问题是渲染→真实域差异：优先评估基于 **HQ-NightRain / 真实夜图做域适应微调**，或结合 **TPSeNCE**（先修复梯度断开坑）与扩散编辑路线重新选型。

### 情况 C：运行时显存溢出或旧环境在有卡驱动下出现兼容异常

- **快速定位卡点，避免死耗**：
  - 优先核查 RTX 3090 宿主机 CUDA 驱动与 `torch==1.11.0+cu113` 兼容性，或降级/切换 PyTorch 1.12–1.13 + CUDA 11.6 轮子验证。

---

## 首轮实验顺手留档的四项内容

实验产物统一存放至 `03_实验记录与结果/01_HRIGNet首轮推理验证/`（目录规范见 [实验记录说明](../03_实验记录与结果/实验记录说明.md)），首轮保留以下四项即可：

1. **固定输入清单**：3 张场景图文件名、3 档渲染雨层来源与 `infer_manifest.json` / `input_list.json`（含随机种子 `42`）。
2. **对比拼图与原始生成图**：全部 9 张 5 栏对比拼图（含 IntrinsicWeather 与亮区局部放大）及 9 张 HRIGNet 原始输出 `.jpg`。
3. **运行成本记录**：`run_metrics.json`（峰值显存、单张耗时与输出分辨率）。
4. **环境与配置快照**：跑通后的 `pip freeze`、修改后的 `project.yaml` / `lightning.yaml` 及 `predict_real.py` 补丁说明。
