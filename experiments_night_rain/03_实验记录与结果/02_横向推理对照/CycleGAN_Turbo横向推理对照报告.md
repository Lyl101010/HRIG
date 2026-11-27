---
tags:
  - 天气合成
  - 夜雨合成
  - 横向对照
  - CycleGAN-Turbo
  - HRIGNet
created: 2026-11-27
updated: 2026-11-27
---

# CycleGAN-Turbo 跨方法横向推理对照报告

> 所属目录：`03_实验记录与结果/02_横向推理对照/` · 返回 [实验记录说明](../实验记录说明.md) · [基线选型总览](../../01_选型与实验方案/基线选型总览.md) · [研究首页](../../研究首页.md)

## 一、实验边界与配置

- **方法与权重**：官方预训练 `GaParmar/img2img-turbo`（`CycleGAN-Turbo`，`clear_to_rainy` / `clear2rainy.pkl` + `stabilityai/sd-turbo`，提示词 `"driving in heavy rain"`），单步前向推理（绝不在 24 GB 3090 上重训）。
- **环境隔离**：独立 Conda 环境 `/root/autodl-tmp/hrig_exp/conda_envs/turbo`（Python 3.10 + PyTorch 2.1.2+cu121 + Diffusers 0.25.1 + PEFT 0.7.1），不污染 HRIGNet 环境。
- **执行脚本**：[09_eval_cyclegan_turbo.py](../../04_AutoDL复现脚本/09_eval_cyclegan_turbo.py)
- **测试集**：Phase 1 固定的 3 张真实 `512×512` 夜间道路图 + 3 张留出暗夜 `HRIDataset` 街景（`citystreet / japanesestreet / lane`，50mm 同场景对照）。

---

## 二、定量性能与夜间光照指标（RTX 3090，`512×512`）

| 场景 | 推理耗时 (s) | 峰值显存 (MiB) | CycleGAN-Turbo `dark_luma_drift_mae` ↓ | CycleGAN-Turbo `lamp_luma_mae` ↓ | CycleGAN-Turbo `lamp_chroma_mae` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `01_warm_yellow_street` | 0.862（含首帧预热） | 7,146.7 | 0.1864 | 0.0975 | 0.0552 |
| `02_modern_city_road` | 0.306 | 7,150.8 | 0.2949 | 0.0804 | 0.0434 |
| `03_tree_lined_night_road` | 0.309 | 7,149.7 | 0.1425 | 0.1110 | 0.0627 |
| `hri_citystreet_50mm` | 0.310 | 7,150.8 | 0.1322 | 0.0546 | 0.0427 |
| `hri_japanesestreet_50mm` | 0.312 | 7,149.7 | 0.1418 | 0.0458 | 0.0303 |
| `hri_lane_50mm` | 0.310 | 7,150.8 | 0.1004 | 0.0864 | 0.0324 |
| **稳态均值（后 5 张）** | **0.309 s/张** | **7,150 MiB (6.98 GiB)** | **0.1664（6 图均值）** | **0.0793** | **0.0445** |

- **横向结论**：
  - **速度与显存**：CycleGAN-Turbo 单步推理仅 **0.31 s/张**、峰值显存 **6.98 GiB**，明显快于 50 步扩散模型；
  - **夜间光照保持与造雨质量**：CycleGAN-Turbo 在夜间实拍场景上暗部漂移高达 **`0.1425–0.2949`**（严重灰雾化，约为本方案 Stage 2 v2 `0.0632` 的 **2.6–4.7 倍**），在 `03_tree_lined_night_road` 画面中央生成大块不自然黑色伪影，且在 HRI 街景上几乎仅降低对比度而缺乏清晰可控的落雨雨丝；
  - **IntrinsicWeather**：施加强烈冷蓝暗色调滤镜，严重破坏暖黄路灯光照并扭曲建筑与树枝几何；
  - **HRIGNet Stage 2 v2（本方案）**：唯一在保持严格原图几何与深邃夜空的同时，稳定生成受雨强控制的清晰真实雨丝与自然灯晕的方法。

---

## 三、各方法原生 `512 × 512` 单张输出（`CycleGAN_Turbo/singles/`）

- **暖黄夜景街道（`01_warm_yellow_street`）**：
  - Original：![[CycleGAN_Turbo/singles/01_warm_yellow_street/original.png]]
  - CycleGAN-Turbo：![[CycleGAN_Turbo/singles/01_warm_yellow_street/cyclegan_turbo.png]]
  - IntrinsicWeather：![[CycleGAN_Turbo/singles/01_warm_yellow_street/intrinsicweather.png]]
  - HRIGNet Base：![[CycleGAN_Turbo/singles/01_warm_yellow_street/hrignet_base.png]]
  - HRIGNet Stage 2 v2：![[CycleGAN_Turbo/singles/01_warm_yellow_street/hrignet_stage2_v2.png]]
- **路灯林荫夜路（`03_tree_lined_night_road`）**：
  - Original：![[CycleGAN_Turbo/singles/03_tree_lined_night_road/original.png]]
  - CycleGAN-Turbo：![[CycleGAN_Turbo/singles/03_tree_lined_night_road/cyclegan_turbo.png]]
  - IntrinsicWeather：![[CycleGAN_Turbo/singles/03_tree_lined_night_road/intrinsicweather.png]]
  - HRIGNet Base：![[CycleGAN_Turbo/singles/03_tree_lined_night_road/hrignet_base.png]]
  - HRIGNet Stage 2 v2：![[CycleGAN_Turbo/singles/03_tree_lined_night_road/hrignet_stage2_v2.png]]
- **现代城市道路白天对照（`02_modern_city_road`）**：
  - Original：![[CycleGAN_Turbo/singles/02_modern_city_road/original.png]]
  - CycleGAN-Turbo：![[CycleGAN_Turbo/singles/02_modern_city_road/cyclegan_turbo.png]]
  - IntrinsicWeather：![[CycleGAN_Turbo/singles/02_modern_city_road/intrinsicweather.png]]
  - HRIGNet Base：![[CycleGAN_Turbo/singles/02_modern_city_road/hrignet_base.png]]
  - HRIGNet Stage 2 v2：![[CycleGAN_Turbo/singles/02_modern_city_road/hrignet_stage2_v2.png]]
- **留出暗夜 HRI 街景（`hri_citystreet_50mm`、`hri_lane_50mm`，另有 `hri_japanesestreet_50mm` 同目录归档）**：
  - `hri_citystreet_50mm` Original / CycleGAN-Turbo / HRIGNet Base / HRIGNet Stage 2 v2：
    ![[CycleGAN_Turbo/singles/hri_citystreet_50mm/original.png]]
    ![[CycleGAN_Turbo/singles/hri_citystreet_50mm/cyclegan_turbo.png]]
    ![[CycleGAN_Turbo/singles/hri_citystreet_50mm/hrignet_base.png]]
    ![[CycleGAN_Turbo/singles/hri_citystreet_50mm/hrignet_stage2_v2.png]]
  - `hri_lane_50mm` Original / CycleGAN-Turbo / HRIGNet Base / HRIGNet Stage 2 v2：
    ![[CycleGAN_Turbo/singles/hri_lane_50mm/original.png]]
    ![[CycleGAN_Turbo/singles/hri_lane_50mm/cyclegan_turbo.png]]
    ![[CycleGAN_Turbo/singles/hri_lane_50mm/hrignet_base.png]]
    ![[CycleGAN_Turbo/singles/hri_lane_50mm/hrignet_stage2_v2.png]]
