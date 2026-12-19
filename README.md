# Real2Sim Agent Harness (V2)

> **从真实 RGB-D 传感器到可执行物理仿真与 7-DOF 机械臂零样本抓取的工程化 Agent Harness 底座**
>
> 深度对齐 **[Gym-Anything](https://gym-anything.github.io/robotics/)**（Creation-Audit 闭环与抗奖励作弊）与 **[Real2SimLab](https://github.com/Real2SimHub/Real2SimLab)**（不可变冻结交付与客观记分卡），全程坚持 **零人工写坐标 · 零 GT 3D 框 · 零人工改生成脚本**。

---

## 核心架构一览

```mermaid
flowchart LR
    A["真实 Apple ARKitScenes RGB-D<br/>RGB + 100% 有效 LiDAR 深度"] --> B["阶段 0: 零作弊 3D 感知<br/>RANSAC 地板/正交墙对齐<br/>VLM 语义框 + RTX4060 SAM + LiDAR"]
    B --> C["阶段 1-2: Harness V2 状态机<br/>GPT-6.3-Astra × 官方 blender-mcp v2.9<br/>Codex 前缀缓存 + 滚动压缩 + 检查点回滚"]
    C --> D{"四道硬退出门禁"}
    D -->|"AST / BVHTree 穿模 / 着地铁律<br/>主平面 ≤6cm / 独立 VLM Auditor"| C
    D -->|"全部通过 / 冻结交付"| E["不可变冻结产物<br/>.blend · OpenUSD .usda<br/>scorecard.json · frozen_scene_steps.py"]
    E --> F["MuJoCo 3.x 物理桥接<br/>2.0s 静态重力沉降门禁 (<2mm)"]
    F --> G["Live GPT-6.3 零样本策略<br/>7-DOF Franka 椭圆摩擦抓取<br/>150 帧 Cycles OPTIX 回放 + 技能沉淀"]
    E --> H["4 个约束不变数字表亲<br/>布局/光照/材质扰动 · OpenUSD (.usda)"]
    E --> I["Real2Sim Studio 可视化工作台<br/>5 套明暗主题 · 卷帘验收 · 供应商/思考映射"]
```

---

## 一、真实实拍数据端到端交付成绩单（零作弊实测）

测试场景采用 **Apple ARKitScenes** 真实 iPad Pro RGB + LiDAR 会议室实拍帧（`40753679_6792.114`，`gt_3d_boxes_used = false`，3D→2D 相机重投影自检最大误差 `0.000 px / 0.000 mm`）。

| 客观评测维度 | 历史 V1 基线 (`rgbd_mcp_real2sim`) | **V2 路线 A 冻结交付 (`runs/route_a_v1`)** | 说明 |
| :--- | :---: | :---: | :--- |
| **硬几何与物理着地审计 (Gate A)** | FAIL（1 处穿模） | **PASS（164 网格 / 15 组 / 0 穿模 / 0 穿地 / 0 悬空）** | 世界空间 `BVHTree` 三角级碰撞 + 落地家具着地铁律 |
| **主结构面中位深度偏差 (Gate B)** | 未单独锁定 | **最大 `0.19 cm`**（后墙 `0.0cm` · 地板 `+0.1cm` · 主桌面 `-0.19cm`） | 4cm 滑窗直方图主峰估计，抗椅子遮挡干扰 |
| **Ray-cast Z-Depth 覆盖率** | 98.83% | **100.0%** | 自动封合墙角细缝，零黑洞 |
| **全局 LiDAR 深度 MAE / `<20cm`** | 21.47 cm / 77.5% | **17.45 cm / 79.7%**（过程最优 16.89 cm） | 深度残差仅作参考，拒绝缩小被遮挡家具作弊 |
| **Cycles RGB SSIM** | 0.5943 | **0.6203** | RTX 4060 OPTIX + AgX + CC0 Poly Haven PBR |
| **桌面可抓取刚体 (Gate C)** | 3 个 | **4 个**（`manip_cup` 1.4cm / `notepad` 2.2cm / `phone` 7.2cm / `sanitizer`） | 全部合并单网格、与桌面齐平 |
| **在线 Prompt Cache 实测命中** | 未采集 | **244,318 / 698,008 tokens（总计 35.0%，Turn 3–4 达 100.0%）** | Codex 风格静态前缀 + `prompt_cache_key` |
| **MuJoCo 2.0s 静态重力沉降门禁** | 未审计 | **PASS（最大漂移 `0.000 mm` · 最大倾角 `0.000°`）** | 9.81 m/s² 重力下 1,000 步静置验证 |
| **Live GPT-6.3 7-DOF Franka 抓取** | 未在实拍房验证 | **一次零样本成功（`attempts = 1` · 落点误差 `1.3 cm`）** | 8 方位无障底座选址（零穿椅）、最大穿透 `0.369 mm` |
| **约束不变数字表亲 (OpenUSD)** | 未批量扩增 | **4 / 4 导出 `.usda`（最小物体间距 `28.9–32.9 cm`，零碰撞）** | 绕包围盒中心旋转并锁定桌面接触 |
| **自动化测试金字塔 (L0–L2, `$0`)** | 13 项 | **36 / 36 `pytest` 全绿** | 零 API 费用覆盖逻辑、引擎契约、Mock 全链路与前端安全 |

### 1. 实拍 RGB-D vs 64spp Cycles 仿真与去吊顶 3D 俯视

| 2×2 视觉与 3D 深度残差诊断（覆盖 100%，MAE 17.45cm） | 去吊顶全局 3D 俯视（3 把成人比例办公椅 + 零穿模） |
| :---: | :---: |
| ![2x2 Diagnostic](assets/route_a_v1_diagnostic_2x2.png) | ![3D Overview](assets/route_a_v1_overview.png) |

### 2. Real2Sim Studio 本地可视化工作台（零依赖 · 5 套明暗主题 · 多供应商管理）

自研极简桌面风格本地工作台（纯 Python `http.server` + 原生 HTML/CSS/JS，零 `node/npm`、零外部 CDN），支持：
- **5 套明暗主题自由切换**：极简浅白 / 暖纸护眼 / 柔和深灰 / 静谧墨黑 / 跟随系统（不滤镜化渲染图，保持像素保真）；
- **可拖动实拍 ↔ 仿真卷帘对比**、阶段渲染时间轴、Python 语法高亮冻结代码查看器与 HTTP `206` 视频分段回放；
- **参考 CC-Switch / OpenCode 的模型供应商与思考强度配置中心**：8 套主流与中转预设、API Key 强制脱敏、延迟测速与 `/models` 一键拉取、`.env` 自动备份同步，以及**跨模型族思考强度精确映射**（GPT-6/5/Codex、o1/o3/o4、Claude 3.7/4、Gemini 2.5/3、DeepSeek-R1 与非推理标准模型自动防呆）。

| 实拍 ↔ Cycles 卷帘对比与快捷模型/思考切换 | Real2SimLab 记分卡、硬门禁与 30 轮 Prompt Cache 遥测 |
| :---: | :---: |
| ![Studio Visual Wipe](assets/studio_route_a_visual.png) | ![Studio Scorecard & Cache](assets/studio_route_a_scorecard.png) |

### 3. MuJoCo 真实物理抓取（150 帧 Cycles OPTIX 回放）与 OpenUSD 数字表亲

| Live GPT-6.3 指挥 7-DOF Franka 零样本抓取（`xy_err = 1.3 cm`，零穿椅） | 4 个约束不变的布局与光照 OpenUSD 数字表亲（`.usda`） |
| :---: | :---: |
| ![Franka 7-DOF Grasp](assets/route_a_v1_franka_grasp_grid.png) | ![OpenUSD Digital Cousins](assets/route_a_v1_digital_cousins_grid.png) |

---

## 二、实战踩坑与诚实工程边界（为什么要这样做 Harness）

相比只报好看数字的 Demo，这个仓库最有价值的部分是**把真实跑出来的失败案例沉淀成了自动化硬门禁与回归单测**：

1. **抗奖励作弊（Anti-Reward-Hacking）**：早期强制要求全局 `Depth MAE <= 14cm` 时，模型会为了刷低误差把被桌子遮挡的办公椅缩成 37cm 迷你小椅堆在垃圾桶上、把画面边缘裁切的玻璃门画成 20cm 细条、把浅橡木桌涂成荧光橙色迎合 `LAB b*`。重构后改为**主结构面（墙/地/桌）4cm 直方图主峰锁定（`≤6cm`）+ 落地家具直接接触 `Z=0` 铁律 + 遮挡/边界裁切显式先验标注 + Sim-Ready 独立无状态 Auditor**，彻底根除了这类投机行为。
2. **物理常识与结构连续性约束**：M2 终版虽已 0 穿模，但人工目视仍发现局部细节违背日常物理常识（如电视下方两根悬空截断线缆、桌下不对称冗余桌腿与椅背边角凸起）；已在 Creator / Auditor 契约中固化结构连续性规则并纳入 L0 单测守卫。
3. **30 轮静默熔断复盘与防盲改守卫**：`route_a_v1` 在 Turn 16 被独立 Auditor 指出“垃圾桶不可见 + 左椅前突”后积极返工并把 MAE 从 19.61cm 压到 17.45cm，但 Turn 25–30 连续 6 轮只改代码未渲染复审，最终触发了宿主 30 轮静默安全熔断（`agent_self_terminated_approved: false`）。我们在不泄露轮次上限的前提下，新增了 `blind_edit_streak >= 2` 防盲改守卫，强制模型修改后必须渲染或复交审核。
4. **物理桥接与数字表亲的真实 Bug 修复**：
   - 修复了桌面导出只认固定名称导致桌面刚体跌穿 298mm 的 Bug，并加入了 **MuJoCo 2.0s 静置沉降门禁（`<2mm`）**；
   - 将 Franka 底座无障选址从 4 边升级为 **8 方位（4 正边 + 4 开放桌角）**，解决了三面有椅会议室中底座穿椅问题；
   - 修复了数字表亲绕世界原点旋转导致物体甩出桌面及误旋椅垫的 Bug。

---

## 三、4 层自动化测试金字塔（`$0` 成本回归）

所有核心逻辑、引擎协议与前端安全边界均配有零 API 费用的确定性回归测试（`pytest -v` **36 passed**）：

- **L0 纯逻辑单测（`<2s`）**：Prompt 无轮数锚定泄露、无硬编码坐标、物理常识契约、遮挡/着地先验、滚动上下文压缩、门禁逻辑、跨模型族思考强度映射（[test_v2_harness_pyramid.py](tests/test_v2_harness_pyramid.py)、[test_studio_ui.py](tests/test_studio_ui.py)）。
- **L1 真实引擎契约测试**：实启 Headless `blender-mcp` 验证 AST 安全拦截、`BVHTree` 穿模与着地铁律、4cm 主平面直方图、去吊顶俯视非全黑、Checkpoint 回滚；实启 MuJoCo 验证 2.0s 静态重力沉降通过与跌落拦截。
- **L2 Mock-LLM 全链路彩排**：通过 `llm_turn_fn` / `auditor_fn` 依赖注入跑通完整状态机（穿模拒收 → 自主修复 → 独立 Auditor 打回 → 复审放行 → 冻结导出 → MuJoCo 沉降 `<2mm`）及静默熔断。
- **Studio Web 与安全测试**：静态资源零外链、API 契约、HTTP `206` 视频分段拖动、`.env` / `.studio_providers.json` 路径穿越 `403` 拦截、供应商 CRUD 脱敏/本地 Mock `/models` 测速/`.env` 备份同步、在线 L0 Pytest 触发。

---

## 四、快速上手与复现

### 1. 环境准备

```bash
git clone https://github.com/AlanLinYu/real2sim-agent-harness.git
cd real2sim-agent-harness
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # 填入你的 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
```

> 可选安装 Blender 4.2 LTS（配合官方 `ahujasid/blender-mcp` v2.9 插件）以运行真实 Cycles RTX 建图与渲染；纯逻辑/MuJoCo 能力与前端工作台无需额外 Node 环境。

### 2. 一键运行 36 项零成本自动化测试

```bash
python -m pytest -v
```

### 3. 启动 Real2Sim Studio 可视化工作台

```bash
python scripts/run_studio.py --port 8765 --open
```

### 4. 运行端到端 Real2Sim 建图与 M3 物理抓取流水线

```bash
# 阶段 1-2：路线 A 真实 RGB-D 闭环建图（写入不可变实验目录）
python scripts/run_rgbd_mcp_real2sim.py \
  --scene-dir data/rgbd_scenes/arkit_40753679_desk \
  --out-dir outputs/runs/route_a_v1 \
  --model gpt-6.3-astra \
  --reasoning-effort xhigh

# 阶段 3-4：MuJoCo 2.0s 静态沉降门禁 + Live GPT 7-DOF Franka 抓取 + 150 帧 Cycles 回放 + 4 个 OpenUSD 数字表亲
python scripts/run_m3_physics_and_cousins.py --run-dir outputs/runs/route_a_v1
```

---

## 仓库核心目录结构

```text
real2sim-agent-harness/
├── src/
│   ├── blender_sim/
│   │   ├── rgbd_geometry_prior.py   # RANSAC 地板/正交墙 + VLM 框 + SAM ViT-B × LiDAR 3D 融合
│   │   ├── blender_mcp_bridge.py    # 官方 blender-mcp v2.9 桥接、AST 审计、BVHTree/着地铁律、Z-Depth 诊断
│   │   ├── rgbd_mcp_agent.py        # Harness V2 状态机、Codex 前缀缓存、独立无状态 Auditor、防盲改守卫
│   │   ├── blender_to_mujoco.py     # 多材质 OBJ 桥接、8 方位无障底座选址、MuJoCo 2.0s 重力沉降审计
│   │   ├── cycles_robot_renderer.py # MuJoCo 6D 物理轨迹反驱 Cycles OPTIX (Persistent Data) 渲染引擎
│   │   └── blender_runner.py        # Headless Blender 封装、OpenUSD 导出与防碰撞数字表亲生成器
│   ├── harness/                     # Adapter 抽象、AST/工作空间安全沙箱、7-DOF 闭环与 SkillLibrary
│   └── web/
│       ├── studio_server.py         # 零依赖 Real2Sim Studio 后端（安全沙箱 + HTTP 206 + 在线 Pytest）
│       ├── provider_registry.py     # CC-Switch / OpenCode 风格多供应商管理与跨模型族思考强度映射
│       └── static/                  # 5 套明暗主题 Antigravity 风格纯本地前端
├── scripts/
│   ├── run_rgbd_mcp_real2sim.py     # Harness V2 建图 CLI
│   ├── run_m3_physics_and_cousins.py# M3 沉降 + Franka 抓取 + 150 帧回放 + 数字表亲流水线
│   ├── run_studio.py                # 启动 Real2Sim Studio
│   └── build_v2_route_a_showcase.py # 40 秒 1080p 简体中文演示视频生成器
├── tests/                           # 36 项 L0/L1/L2 + Studio 安全与供应商回归单测
├── data/rgbd_scenes/                # Apple ARKitScenes 实拍 RGB-D 传感器样本
└── assets/                          # 精选实测配图（已轻量化，零隐私泄露）
```
