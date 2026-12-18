# Real2Sim Agent Harness

> **GPT-6.3-Astra × Blender 4.2 室内场景视觉闭环重建 · 7-DOF Franka Panda 真实接触抓取 · Real-World 4K Video → Meta SAM ViT-B 物理校准**  
> *Inspired by [Gym-Anything for Robotics](https://gym-anything.github.io/robotics/) & [Real2SimLab](https://github.com/Real2SimHub/Real2SimLab)*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Blender 4.2 LTS](https://img.shields.io/badge/3D-Blender%204.2%20LTS%20Cycles-EA7600?logo=blender&logoColor=white)](src/blender_sim/)
[![MuJoCo 3.x](https://img.shields.io/badge/Physics-MuJoCo%203.x-0EA5E9)](https://mujoco.org/)
[![Franka Panda](https://img.shields.io/badge/Robot-7--DOF%20Franka%20Panda-6366F1)](third_party/franka_emika_panda/)
[![Meta SAM](https://img.shields.io/badge/Vision-Meta%20SAM%20ViT--B%20CUDA-F59E0B)](src/real2sim/real_video_sam_pipeline.py)
[![OpenUSD](https://img.shields.io/badge/Scene-OpenUSD%20(.usda)-76B900)](https://openusd.org/)
[![Tests](https://img.shields.io/badge/pytest-12%2F12%20passed-059669)](#6-自动化测试与-ci)
[![CI](https://img.shields.io/badge/GitHub%20Actions-CI%20Ready-2563EB?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

本项目是一个可在消费级 GPU（实测 NVIDIA RTX 4060 Laptop）上完整跑通的具身智能 **Agent Harness + 自动化 Real2Sim** 开源工程，完整覆盖五大核心闭环：

1. **端到端统一闭环：`单张真实室内照片 → SAM → GPT-6.3-Astra (xhigh) × Blender 4.2 → OpenUSD & MuJoCo 7-DOF Franka 真物理抓取 → Cycles RTX 电影级光追重放`（V2.3 Unified Pipeline — NEW）**：
   - **视觉先验 + 透视矫正贴图**：RTX 4060 **Meta SAM ViT-B** 在 `3.45s` 内提取 16 个室内区域（平均 IoU `0.944`），并通过单应性透视矫正（`cv2.warpPerspective`）直接从实拍图提取 6 幅北欧挂画真实纹理；
   - **Codex 风格 `/v1/responses` 流式 `xhigh` 两阶段模块化重建**：原生接入 OpenAI `/v1/responses` 推理流（`reasoning={"effort": "xhigh", "summary": "auto"}`，杜绝高思考强度下的长连接超时与截断），经 Phase-1 广角斜角建筑空间反演 + Phase-2 三模块分治建模 + 视觉自检精修（累计深度思考 **`66,783` reasoning tokens**、**2,654 行纯 `bpy` 代码零外挂资产库**），将实拍北欧客厅复刻至 **色彩分布相关性 `0.866`、空间网格对齐度 `0.927`、综合视觉分 `78.3/100`**，并原生导出 **OpenUSD (`.usda`)** 与 4 套室内光照 Digital Cousins；
   - **MuJoCo 真接触物理 + Cycles RTX OPTIX 联合光追重放**：自动将 V2.3 Blender 客厅按 48 组多材质 Z-up 网格无畸变桥接进 MuJoCo（静置审计 `max_pen = 0.029 mm`、`0 drops`），自动按斜角布局在茶几旁安装官方 **7-DOF Franka Panda**；在线 **`gpt-6.3-astra (xhigh)`** 零样本首轮一次通过（`33.9s`，46 行策略），以纯接触摩擦抓起翡翠绿花瓶精准放至胡桃木托盘（**`xy_err = 1.1 cm`**），并录制 **149 帧真实 MuJoCo 6D 物理位姿轨迹**反驱 Blender 4.2 Cycles RTX OPTIX 渲染（含透明玻璃茶几光追反射与眼在手上光追腕部相机）！
2. **7-DOF Franka Emika Panda 真实摩擦接触抓取 & 可插拔 Agent Harness（Track A）**：
   - 基于 Google DeepMind 官方 `mujoco_menagerie/franka_emika_panda` 高精度网格，实现 **7-DOF 阻尼最小二乘逆运动学（DLS-IK + 零空间肘部正则）**、**纯物理椭圆锥摩擦平行夹爪抓取（零瞬移/零外挂吸附）** 以及**第三视角 + 眼在手上（Eye-in-Hand Wrist Cam）双相机同步观测**。
   - 多模态代码生成智能体（支持 OpenAI 兼容 API `--use-live-gpt` 及确定性离线复现模式）直接输出 Python 控制策略，经 **AST 静态安全审查 → 运行时三维工作空间限幅 → 仿真后物理健康审计（穿透/速度/掉落）** 拦截异常并回传结构化报错自修复；上层 Agent 零代码改动即可跨 `FrankaPandaAdapter`、`MuJoCoTabletopAdapter`、`KinematicMockAdapter` 与真机模板无缝切换。
2. **真实 4K 物理视频 → Meta SAM ViT-B (CUDA) → MuJoCo 弹性碰撞数字孪生**：
   - 直接接入 **Google DeepMind Physics-IQ** 公开真实 4K 桌面碰撞视频（`0032_balls-collide`），在 RTX 4060 CUDA 上运行 **Meta SAM ViT-B** 提取逐帧实例掩膜（平均置信度 `0.894`），经标定桌面单应矩阵（Homography）反投至物理坐标系，再通过全局微分进化 + Nelder-Mead 闭环辨识碰撞阻尼（恢复系数）与滚动摩擦参数，**双球碰撞反弹轨迹 RMSE 从 `26.21 cm` 降至 `4.92 cm`（`-81.2%`）**，并导出标准 **OpenUSD (`.usda`)**。
3. **Gym-Anything 风格 5 门控对抗式场景创建—审计闭环（Scene Creation-Audit Loop）**：
   - 对 Agent 自动生成的 MuJoCo MJCF 场景运行 **编译校验 → 实体完整性 → 初始穿透（`t=0`）→ 重力静置稳定性 → 工作空间可达性与相机视锥可见性** 5 重门控审计，自动拦截穿模/掉落草稿（`2/5`）并自修复至 `5/5 PASS（pen = 0.00 mm）`。
4. **合成 RGB-D Video2Sim 闭环、数字表亲扩增 & Unified Benchmark（Bootstrap 95% CI）**：
   - 完整保留可控真值对照实验（54 帧 RGB-D 视频纯像素 3D 追踪 RMSE `1.76 mm`，闭环校准后轨迹误差降低 `98.9%`、Mask IoU 从 `11.9%` 升至 `96.2%`）；支持一键扩增 **6 组物理无碰撞审计的 Franka 实验室 Digital Cousins**，并支持 3 任务 × 5 随机种子 × Bootstrap 95% CI 基准评测与 Skill 沉淀复用。

> **诚实边界说明**：
> - **真实多模态大模型实测**：已接入真实 **`gpt-6.3-astra`**（主视角 + 腕部双图输入，完全关闭 Mock）在 7-DOF Franka Emika Panda 纯摩擦抓取环境下完成 3 项操控任务（单目标抓放、精密叠木块、多步清障），实测 **3/3 零样本首次通过**（下方动图与 1080p 演示视频均为真实 API 实跑录制）。
> - **真实视频 + GPU 视觉分割**：第一幕采用 Google DeepMind Physics-IQ 真实 4K 视频 + NVIDIA RTX 4060 实测运行的 **Meta SAM ViT-B（CUDA）**。
> - **离线复现与 CI 基准**：第 3 节跨 Adapter 15×4 组大样本基准表与 `pytest` CI 回归默认使用确定性离线模式，保证无 API Key 也能 100% 复现。

---

## 1. 系统架构（Architecture）

```mermaid
flowchart LR
    subgraph P1["Track A: Robot Agent Harness (Creation-Audit Loop)"]
        OBS["Dual-View RGB-D<br/>(Front + Eye-in-Hand Wrist Cam)"] --> LLM["Multimodal Coding Agent<br/>(OpenAI-Compatible API / Mock)"]
        SK["SkillLibrary<br/>(Retrieve & Distill)"] <--> LLM
        LLM --> AST["1. Static AST Auditor<br/>(Whitelist & Syntax)"]
        AST --> SAFE["2. SafeRobotProxy<br/>(3D Workspace & Force Guard)"]
        SAFE --> SIM["Pluggable BaseSimAdapter<br/>7-DOF Franka / Tabletop / Mock / Real"]
        SIM --> PHYS["3. Physics & Task Auditor<br/>(Penetration / Speed / Goal)"]
        PHYS -- "Fail: Structured Diagnostics" --> LLM
        PHYS -- "Pass: Verified Skill" --> SK
    end

    subgraph P2["Track B: Real-World Video → SAM → Real2Sim & Digital Cousins"]
        VID["Real 4K Video (Physics-IQ)<br/>or Calibrated RGB-D"] --> SAM["Meta SAM ViT-B (RTX 4060 CUDA)<br/>+ Homography / 3D Back-Projection"]
        SAM --> SYSID["Closed-Loop MuJoCo Physics SysID<br/>(Collision Damping / Friction / Mass)"]
        SYSID --> USD["OpenUSD (.usda) + OBJ + MJCF"]
        USD --> DC["Audited Digital Cousins<br/>(6 Franka Lab Themes, pen ≤ 0.03mm)"]
    end
```

---

## 2. 实测视觉效果展示

### 2.0 端到端全链路闭环：真实客厅照 → `GPT-6.3-Astra (xhigh)` × Blender 4.2 → MuJoCo 7-DOF Franka 真物理抓取 → Cycles RTX 光追重放

> **把“自动建仿（Real2Sim）”与“机械臂代码操控（Agent Harness）”打通为电影级视觉与真物理闭环**：单张真实客厅照片经 RTX 4060 SAM 提取先验 + 6 幅挂画实拍透视矫正 → `gpt-6.3-astra (xhigh, /v1/responses)` 两阶段分治建仿与视觉自检精修（累计 `66,783` reasoning tokens、2,654 行纯 `bpy` 脚本零外挂 3D 资产库，**色彩相关性 `0.866`、空间网格对齐 `0.927`、综合 `78.3/100`**，原生导出 OpenUSD `.usda`）→ 48 组多材质 Z-up 网格无畸变桥接进 MuJoCo（`max_pen = 0.029 mm`）→ **`gpt-6.3-astra (xhigh)` 零样本首轮一次通过（`33.9s`），指挥 7-DOF Franka 在重构客厅玻璃茶几上完成纯接触摩擦抓取（`xy_err = 1.1 cm`），并用真实 MuJoCo 149 帧 6D 物理位姿反驱 Blender 4.2 Cycles RTX OPTIX 联合光追重放**！

![Unified Blender to MuJoCo Bridge](assets/unified_end2end_bridge.png)

![Unified Living Room Franka Manipulation](assets/unified_living_room_franka.gif)

| 阶段 | 模型 / 工具 | 关键实测指标 | 工程亮点与审计记录 |
|---|---|---|---|
| **Stage 1：视觉先验** | Meta SAM ViT-B (RTX 4060) | 16 个室内区域，Mean IoU **`0.944`**，耗时 `3.45 s` | 空间中心/面积/主色提取 + 6 联画单应性透视矫正 |
| **Stage 2：V2.3 建仿** | `gpt-6.3-astra (xhigh)` + Blender 4.2 OPTIX | V1 草稿 → **V2.3 终版（Color `0.866`, Grid `0.927`, Score `78.3`）** | `/v1/responses` 流式保活、`66,783` reasoning tokens、0 报错 |
| **Stage 3：物理桥接** | `BlenderToMuJoCoBridge` + OpenUSD | 48 组 Z-up OBJ 网格 + 3 个可抓物体（`0.11 kg`），`z = 0.440 m` | 静置审计：`max_pen = 0.029 mm`, `v = 0.0 m/s`, `0 drops` |
| **Stage 4：真物理 + 光追** | `gpt-6.3-astra (xhigh)` + MuJoCo + Cycles RTX | 首轮零样本通过（`33.9 s`），**`xy_err = 1.1 cm`** | 149 帧真实 MuJoCo 6D 位姿驱动 Cycles OPTIX 玻璃倒影光追 |

![Astra Blender Indoor Evolution](assets/astra_blender_evolution.png)

> **3D 真实性证明（V2.3 多视角防穿墙环绕漫游）& 4 套室内光照/材质 Digital Cousins（全量导出 OpenUSD `.usda`）**：

| 3D 环绕漫游实录（证明真实三维几何与玻璃折射光追） | 4 套约束保持的室内光照 Digital Cousins |
| :---: | :---: |
| ![Astra Blender 3D Orbit](assets/astra_blender_showcase.gif) | ![Astra Blender Indoor Cousins](assets/astra_blender_cousins.png) |

---

### 2.1 真实 `gpt-6.3-astra` 零样本控制 7-DOF Franka Emika Panda（双视角 + 纯摩擦抓取实录）

> 零训练、零示教数据，将第三视角与眼在手上（Eye-in-Hand）双图输入真实 **`gpt-6.3-astra`**，模型自主编写 54–57 行带工作空间校验与异常处理的 Python 策略并经 SafetySandbox 审查执行，**3/3 零样本首次通过**：

| 实测任务（7-DOF Franka 纯摩擦抓取） | 模型 | 尝试次数 | 真实生成代码 | 端到端耗时 | 物理审计最大穿透 | 任务验收结果 |
|---|---|---:|---:|---:|---:|---|
| `pick_and_place`（单目标抓放） | `gpt-6.3-astra` | **1 / 1** | 54 行 | 21.6 s | 0.03 mm | **`target_xy_err = 0.3 cm`** |
| `stack_blocks`（精密摩擦叠木块） | `gpt-6.3-astra` | **1 / 1** | 54 行 | 21.0 s | 0.05 mm | **`xy_dist = 0.2 cm, dz = 4.6 cm`** |
| `obstacle_clear`（多步清障抓放） | `gpt-6.3-astra` | **1 / 1** | 57 行 | 27.5 s | 0.03 mm | **`obstacle_cleared = True, err = 0.3 cm`** |

![Franka 7-DOF Live GPT-6.3-Astra Showcase](assets/franka_showcase_hero.gif)

### 2.2 真实 4K 物理视频 → Meta SAM ViT-B（RTX 4060 CUDA）→ MuJoCo 弹性碰撞校准

> 直接处理 Google DeepMind Physics-IQ 公开实拍视频 `0032_balls-collide`（47 帧碰撞区间，SAM 平均置信度 `0.894`）；经全局微分进化 + Nelder-Mead 联合辨识碰撞阻尼（`0.1713`）与滚动摩擦（`0.0292`），双球真实碰撞反弹轨迹 **RMSE 从 `26.21 cm` 降至 `4.92 cm`（`-81.2%`）**，同步导出 OpenUSD `.usda` 与 1080p 三联屏对照视频。

![Real Video SAM Physics Calibration](assets/real_sam_calibration.png)

### 2.3 约束保持的数字表亲扩增（6 组 7-DOF Franka 实验室变体，全量物理审计通过）

> 在保持力学与可达性约束的前提下，自动扩增现代石板灰、温暖白桦木、暗黑石墨、洁净室纯白、工业精钢、薄荷绿工坊 6 套不同材质、光照与无碰撞物体布局场景，**6/6 通过静力穿透审计（`pen = 0.03 mm`）**。

![Franka Digital Cousins Gallery](assets/franka_digital_cousins_grid.png)

### 2.4 Gym-Anything 风格 5 门控场景创建—审计自修复 & RGB-D Video2Sim 真值对照

> - **5 门控场景审计闭环**：第 1 轮草稿触发 `INITIAL_PENETRATION (31.0mm)` + `UNSTABLE_SETTLE` + `REACH_OR_VISIBILITY_FAIL`（`2/5` 拦截）→ 第 2 轮依据结构化报错自动修复至 **`5/5 AUDIT PASS`（`pen = 0.00 mm`）**。
> - **可控真值 RGB-D Video2Sim**：仅读取 54 帧 RGB-D 像素（零 `qpos` 访问），3D 视觉追踪 RMSE 仅 `1.76 mm`，校准后轨迹 RMSE 从 `17.90 cm` 降至 `0.20 cm`（`-98.9%`），全视频 **Mask IoU 从 `11.9%` 跃升至 `96.2%`**。

| 5 门控场景创建—审计自修复闭环 | RGB-D Video2Sim 三屏同步对照（真值 vs 校准前 vs 校准后） |
| :---: | :---: |
| ![Adversarial Scene Creation Audit](assets/scene_creation_audit.png) | ![Video2Sim Side by Side Calibration](assets/real2sim_side_by_side.gif) |

---

## 3. Unified Evaluation Scorecard（跨 Adapter + Bootstrap 95% CI）

运行 `python scripts/eval_benchmark.py`（覆盖 `pick_and_place`、`stack_blocks`、`obstacle_clear` 3 类任务 × **5 随机种子** × 2 套底座，1,000 次非参数 Bootstrap 95% 置信区间）：

| Adapter | Regime | Episodes | 1st-Try (95% CI) | Final Success | Avg Attempts (95% CI) | Safety Interceptions | Skill Hits |
|---|---|---:|---:|---:|---:|---:|---:|
| `mujoco` | `cold_start` | 15 | 33.3% [6.7, 60.0] | **100.0%** | 1.67 [1.40, 1.93] | 10 | 0 |
| `mujoco` | `warm_skill_reuse` | 15 | 100.0% [100.0, 100.0] | **100.0%** | **1.00 [1.00, 1.00]** | 0 | 15 |
| `kinematic_mock` | `cold_start` | 15 | 33.3% [6.7, 60.0] | **100.0%** | 1.67 [1.40, 1.93] | 10 | 0 |
| `kinematic_mock` | `warm_skill_reuse` | 15 | 100.0% [100.0, 100.0] | **100.0%** | **1.00 [1.00, 1.00]** | 0 | 15 |

![Benchmark Scorecard](assets/benchmark_scorecard.png)

---

## 4. 快速开始（Quick Start）

### 安装基础依赖（Python 3.10+）
```bash
git clone https://github.com/AlanLinYu/real2sim-agent-harness.git
cd real2sim-agent-harness
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 一键复现核心管线
```bash
# 1. 运行 7-DOF Franka Panda Agent Harness（默认离线复现，零 API 费用）
python scripts/run_harness_demo.py --task pick_and_place --adapter franka --mock-llm --no-skill-retrieval --save-gif outputs/franka_demo.gif

# 2. 运行真实 4K Physics-IQ 视频 + Meta SAM ViT-B (CUDA) 物理校准（需安装 torch + segment-anything 与 SAM 权重）
python scripts/run_real_video_sam_demo.py --sam-ckpt /path/to/sam_vit_b_01ec64.pth

# 3. 一键合成完整 1080p 演示视频（48.8s @ 24fps, 严格 1920x1080 yuv420p）
python scripts/build_showcase_video.py

# 4. 运行 5 门控场景审计、合成 RGB-D Real2Sim 与跨 Adapter 基准评测
python scripts/run_video2sim_and_audit_demo.py
python scripts/run_real2sim_demo.py
python scripts/eval_benchmark.py
```

### 接入真实多模态 GPT / VLM API
```bash
cp .env.example .env
# 在 .env 中填入 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL（切勿提交 .env 到 Git）：

# 方式 A：单任务调用真实多模态模型控制 7-DOF Franka Panda
python scripts/run_harness_demo.py --task obstacle_clear --adapter franka --save-gif outputs/live_gpt_franka.gif

# 方式 B：用真实 GPT API 端到端重录整条 1080p 演示视频（主视角 + 腕部双图输入大模型）
python scripts/build_showcase_video.py --use-live-gpt

# 方式 C：用真实 GPT-6.3-Astra (xhigh) + Blender 4.2 LTS 跑单张真实室内照片闭环 3D 重建
python scripts/run_astra_blender_indoor.py --photo data/indoor_scenes/nordic_living_room.jpg --iters 3

# 方式 D：合成全链路端到端串联 1080p 演示视频（Blender 室内重建 -> 3D 桥接 -> MuJoCo Franka 客厅抓取）
python scripts/run_unified_real2sim_pipeline.py
```

---

## 5. 目录结构

```text
real2sim-agent-harness/
├── assets/                                # 实测生成的 GIF 动图与科研可视化图表
├── configs/
│   ├── franka_workspace_bounds.yaml       # 7-DOF Franka 安全工作空间与夹爪力限幅
│   ├── workspace_bounds.yaml              # 通用桌面安全边界与 AST 导入白名单
│   └── real2sim_config.yaml               # Real2Sim 相机、物理校准搜索范围与数字表亲配置
├── third_party/franka_emika_panda/        # 官方 DeepMind mujoco_menagerie Franka Panda 网格与 MJCF（Apache-2.0）
├── skills/                                # 自动沉淀的已验证 Manipulation & Real2Sim Skills
├── src/
│   ├── harness/
│   │   ├── types.py                       # ObjectState / TaskSpec / AuditReport / SkillRecord
│   │   ├── base_adapter.py                # 跨仿真与真机统一抽象接口 BaseSimAdapter
│   │   ├── safety_sandbox.py              # AST 静态审查 + SafeRobotProxy + 物理健康审计
│   │   ├── scene_auditor.py               # Gym-Anything 风格 5 门控 MJCF 场景创建—审计闭环
│   │   ├── llm_client.py                  # OpenAI Codex 风格 /v1/responses + Chat 流式双图客户端 & 离线 Mock
│   │   ├── skill_library.py               # Skill 持久化存储与跨任务检索复用
│   │   └── agent_loop.py                  # Creation-Audit-Execute-Distill 主闭环
│   ├── blender_sim/
│   │   ├── blender_runner.py              # 无头 Blender 4.2 OPTIX 执行器、bpy AST 安全审查、OpenUSD 与防穿墙 3D 环绕
│   │   ├── astra_indoor_pipeline.py       # SAM 室内空间先验 + GPT-6.3-Astra (xhigh) 视觉对比闭环重建
│   │   ├── blender_to_mujoco.py           # 零畸变 Z-up 多材质 OBJ 桥接 + 斜角/正面自适应 7-DOF Franka 客厅适配器
│   │   └── cycles_robot_renderer.py       # MuJoCo 真实 6D 物理轨迹反驱 Blender 4.2 Cycles RTX OPTIX 光追重放引擎
│   ├── adapters/
│   │   ├── franka_panda.py                # 7-DOF Franka Panda DLS-IK + 真实摩擦接触 + 双相机适配层
│   │   ├── mujoco_tabletop.py             # 轻量桌面 MuJoCo 仿真适配层
│   │   ├── kinematic_mock.py              # 纯 NumPy 轻量运动学适配层（验证零改动跨平台）
│   │   └── real_robot_template.py         # 真机 SDK / ROS 2 适配与硬件急停标准模板
│   ├── real2sim/
│   │   ├── real_video_sam_pipeline.py     # Physics-IQ 4K 真实视频 → Meta SAM ViT-B (CUDA) → MuJoCo 碰撞校准
│   │   ├── video_tracker.py               # 合成 RGB-D 纯视觉 3D 追踪与三屏 Mask IoU 对照
│   │   ├── perception.py                  # RGB-D 分割、桌面 ROI 滤波与 3D 点云 6D 位姿估计
│   │   ├── usd_builder.py                 # OpenUSD (.usda) + Trimesh OBJ + MJCF 资产构建器
│   │   ├── physics_calibrator.py          # Real-vs-Sim 轨迹物理参数闭环校准（Mass/Friction/Damping）
│   │   └── digital_cousins.py             # 碰撞/稳定审计驱动的 Digital Cousins 场景扩增器
│   └── utils/recorder.py                  # HUD 标注与 GIF 导出工具
├── scripts/
│   ├── build_showcase_video.py            # 一键生成 1080p 演示视频（支持 --use-live-gpt）
│   ├── run_real_video_sam_demo.py         # 真实 4K Physics-IQ 视频 + SAM ViT-B CUDA 校准入口
│   ├── run_harness_demo.py                # Robot Agent Harness CLI 入口（支持 franka/mujoco/mock）
│   ├── run_video2sim_and_audit_demo.py    # 合成 Video2Sim + 5 门控场景审计入口
│   ├── run_real2sim_demo.py               # RGB-D 感知 + 校准 + OpenUSD + 表亲入口
│   └── eval_benchmark.py                  # 跨 Adapter 统一评测（Bootstrap 95% CI）
└── tests/                                 # pytest 9 项端到端自动化验证套件
```

---

## 6. 自动化测试与 CI

```bash
pytest -v
```

已覆盖 **12 项核心自动化测试并全部通过（`12 passed`）**，并已配置 [GitHub Actions CI](.github/workflows/ci.yml) 在每次 Push / PR 自动回归：
- **Cycles RTX 机械臂渲染器 Franka 11 连杆视觉网格解析、斜角 V2 房间自动基座装配与零体积壳体惯量（`mass="0"`）防膨胀回归测试**
- **Blender → MuJoCo 多材质 3D 网格桥接适配器、动态工作空间安全边界与重力静置穿透回归测试**
- **Blender 4.2 `bpy` 脚本 AST 安全沙箱审查（拦截越权系统调用）与 Real-vs-Render 视觉对齐评分回归测试**
- **7-DOF Franka Emika Panda 真实摩擦抓取、安全拦截自修复与眼在手上腕部相机非黑屏回归验证**
- AST 静态安全沙箱拦截（禁止 `os` / `subprocess` / `eval` / `open` / dunder 越权访问）与运行时三维工作空间越界拦截
- `KinematicMockAdapter` 与 `MuJoCoTabletopAdapter` 双底座下的自修复闭环与 Skill 零样本复用
- Real2Sim 3D 位姿精度（实测 `< 0.5 cm`）、物理校准降幅（实测 `98.5%`）、OpenUSD `.usda` 语法完整性与 Digital Cousins 无碰撞审计
- Video-to-Sim 纯视频 3D 追踪（`1.76 mm` RMSE）与全视频 Mask IoU 跃升（`11.9% -> 96.2%`）
- Gym-Anything 5 门控场景审计拦截（`2/5`）与自动修复验证（`5/5`）及 Bootstrap 95% CI 统计一致性。

---

## Third-Party Assets & License

- 本项目源码采用 **MIT License**。
- `third_party/franka_emika_panda/` 源自 Google DeepMind [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)（Apache-2.0 License，详见其目录内 `LICENSE`）。
- 第一幕真实 4K 视频实验数据源自 Google DeepMind 公开基准 [Physics-IQ](https://physics-iq.github.io/)（运行时按需下载，不随仓库提交）。
