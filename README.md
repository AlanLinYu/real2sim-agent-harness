# Real2Sim Agent Harness

> **面向具身智能的轻量级 Agent Harness、对抗式创建—审计闭环（Creation-Audit Loop）与自动化 Real2Sim 物理校准平台**  
> *Inspired by [Gym-Anything for Robotics](https://gym-anything.github.io/robotics/) & [Real2SimLab](https://github.com/Real2SimHub/Real2SimLab)*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo 3.x](https://img.shields.io/badge/Physics-MuJoCo%203.x-0EA5E9)](https://mujoco.org/)
[![OpenUSD](https://img.shields.io/badge/Scene-OpenUSD%20(.usda)-76B900)](https://openusd.org/)
[![Tests](https://img.shields.io/badge/pytest-5%2F5%20passed-059669)](#6-自动化测试)

本项目是一个可在普通笔记本 CPU 上开箱即跑、100% 真实物理仿真的开源原型工程，完整实现了具身智能 Agent 工程中的三大核心闭环：

1. **Robot Agent Harness（零样本代码控制 + 三层安全审计闭环）**：多模态大模型（OpenAI 兼容协议，支持离线 `--mock-llm` 演示）直接生成 Python 控制代码指挥机械臂，经 **AST 静态安全审查 → 运行时三维工作空间限幅 → 仿真后物理健康审计（穿透/速度/掉落）** 自动拦截异常并反馈自修复；通过抽象 `BaseSimAdapter`，**上层 Agent 零代码改动即可跨 `MuJoCo` 与 `KinematicMock`（及真机模板）运行**。
2. **Real2Sim 视觉感知、闭环物理校准与数字表亲扩增**：从标定 RGB-D 观测出发，完成目标分割、桌面 3D ROI 过滤、相机反投影 3D 点云重建与 6D 位姿估计（**平均质心误差 4.5 mm**）；通过对比真实与仿真推动轨迹自动校准**质量 / 库仑摩擦系数 / 阻尼**（**轨迹 RMSE 降低 98.5%**）；自动导出标准 **OpenUSD (`.usda`) + OBJ + MJCF**，并在严格无碰撞物理审计下批量扩增 **Digital Cousins（数字表亲）** 场景。
3. **Unified Evaluation Scorecard & Skill 沉淀复用**：借鉴 Real2SimLab 统一评测理念，一键跨多任务 × 多 Adapter × 冷启动/Skill 复用模式运行基准测试，并将通过验证的策略与 Real2Sim 校准配置自动沉淀至 `skills/skill_registry.json`。

---

## 1. 系统架构（Architecture）

```mermaid
flowchart LR
    subgraph P1["Track A: Robot Agent Harness (Creation-Audit Loop)"]
        OBS["RGB-D + Object Poses<br/>(BaseSimAdapter)"] --> LLM["Multimodal Coding Agent<br/>(OpenAI API / Mock)"]
        SK["SkillLibrary<br/>(Retrieve & Distill)"] <--> LLM
        LLM --> AST["1. Static AST Auditor<br/>(Whitelist & Syntax)"]
        AST --> SAFE["2. SafeRobotProxy<br/>(3D Workspace & Force Guard)"]
        SAFE --> SIM["Pluggable Adapters<br/>MuJoCo / KinematicMock / Real SDK"]
        SIM --> PHYS["3. Physics & Task Auditor<br/>(Penetration / Speed / Goal)"]
        PHYS -- "Fail: Structured Diagnostics" --> LLM
        PHYS -- "Pass: Verified Skill" --> SK
    end

    subgraph P2["Track B: Real2Sim & Digital Cousins Pipeline"]
        RGBD["Calibrated RGB-D Frame"] --> SEG["Segmentation + Tabletop 3D ROI"]
        SEG --> POSE["3D Back-Projection & 6D Pose<br/>(Error < 5mm)"]
        POSE --> SYSID["Closed-Loop Physics SysID<br/>(Mass / Friction / Damping)"]
        SYSID --> USD["OpenUSD (.usda) + OBJ + MJCF"]
        USD --> DC["Audited Digital Cousins<br/>(Collision-Free Layout & Theme)"]
    end
```

---

## 2. 实测视觉效果展示

### 2.1 Robot Agent Harness：异常拦截 → 自修复 → 零样本操作执行（MuJoCo 实录）

| 单目标抓放（第 1 轮工作空间 Z 越界被拦截 → 第 2 轮自修复成功） | 多步清障抓放（第 1 轮非法 `import os` 被 AST 拦截 → 第 2 轮先清障再抓取） |
| :---: | :---: |
| ![Pick and Place Demo](assets/harness_pick_place.gif) | ![Obstacle Clear Demo](assets/harness_obstacle_clear.gif) |

### 2.2 Real2Sim 视觉感知：RGB-D → 实例分割 → 3D 点云反投影与 6D 位姿估计

> 实测 3D 质心估计误差：`red_cube = 0.40 cm`、`blue_cube = 0.49 cm`、`green_pad = 0.46 cm`（全部 `< 5 mm`）。

![Real2Sim Perception Pipeline](assets/real2sim_perception.png)

### 2.3 闭环物理参数校准（System Identification：质量 / 摩擦 / 阻尼）

> 基于两阶段“粗网格逃离静摩擦死区 + Nelder-Mead 局部精修”，仅用 **113 次仿真 rollout** 即把轨迹位置 RMSE 从 **13.02 cm 降至 0.19 cm（误差降低 98.5%）**，并同步还原真实质量、库仑滑动摩擦系数与阻尼。

![Physics Calibration Report](assets/calibration_report.png)

### 2.4 约束保持的数字表亲扩增（Digital Cousins + MuJoCo 静力穿透审计）

> 在保持标定物理参数与桌面力学约束前提下，程序化随机化布局、外观材质、光照与尺寸微扰，生成 5 组数字表亲（全部导出标准 OpenUSD `.usda` 与 MJCF `.xml`），**6/6 通过静力稳定与 0.00 mm 穿透审计**。

![Digital Cousins Grid](assets/digital_cousins_grid.png)

---

## 3. Unified Evaluation Scorecard（跨 Adapter 评测结果）

运行 `python scripts/eval_benchmark.py`（覆盖 `pick_and_place`、`stack_blocks`、`obstacle_clear` 3 类任务 × 3 随机种子 × 2 套底层 Adapter）：

| Adapter | Regime | Episodes | 1st-Try Success | Final Success | Avg Attempts | Safety Interceptions | Skill Hits |
|---|---|---:|---:|---:|---:|---:|---:|
| `mujoco` | `cold_start` | 9 | 33.3% | **100.0%** | 1.67 | 6 | 0 |
| `mujoco` | `warm_skill_reuse` | 9 | 100.0% | **100.0%** | **1.00** | 0 | 9 |
| `kinematic_mock` | `cold_start` | 9 | 33.3% | **100.0%** | 1.67 | 6 | 0 |
| `kinematic_mock` | `warm_skill_reuse` | 9 | 100.0% | **100.0%** | **1.00** | 0 | 9 |

![Benchmark Scorecard](assets/benchmark_scorecard.png)

---

## 4. 快速开始（Quick Start）

### 安装依赖（Python 3.10+）
```bash
git clone https://github.com/AlanLinYu/real2sim-agent-harness.git
cd real2sim-agent-harness
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 一键运行三大核心管线（无需 API Key 即可离线复现）
```bash
# 1. 运行 Robot Agent Harness 零样本控制 + 安全审计自修复 Demo（录制 GIF）
python scripts/run_harness_demo.py --task pick_and_place --adapter mujoco --mock-llm --no-skill-retrieval --save-gif assets/harness_pick_place.gif

# 2. 运行 Real2Sim 视觉感知 + 物理参数校准 + OpenUSD 导出 + 数字表亲扩增
python scripts/run_real2sim_demo.py

# 3. 运行跨 Adapter Unified Benchmark Scorecard
python scripts/eval_benchmark.py
```

### 接入真实多模态大模型 API（OpenAI / DeepSeek / Qwen-VL / Gemini 等）
```bash
cp .env.example .env
# 在 .env 中填入 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL，然后去掉 --mock-llm 参数即可：
python scripts/run_harness_demo.py --task obstacle_clear --adapter mujoco --save-gif outputs/live_llm_demo.gif
```

---

## 5. 目录结构

```text
real2sim-agent-harness/
├── assets/                          # 实测生成的 GIF 动图与科研可视化图表
├── configs/
│   ├── workspace_bounds.yaml        # 三维安全工作空间、夹爪力限幅与导入白名单
│   └── real2sim_config.yaml         # Real2Sim 相机、物理校准搜索范围与数字表亲配置
├── skills/
│   └── skill_registry.json          # 自动沉淀的已验证 Manipulation & Real2Sim Skills
├── src/
│   ├── harness/
│   │   ├── types.py                 # ObjectState / TaskSpec / AuditReport / SkillRecord
│   │   ├── base_adapter.py          # 跨仿真与真机统一抽象接口 BaseSimAdapter
│   │   ├── safety_sandbox.py        # AST 静态审查 + SafeRobotProxy + 物理健康审计
│   │   ├── llm_client.py            # OpenAI 兼容多模态客户端 + 离线确定性 Mock 策略
│   │   ├── skill_library.py         # Skill 持久化存储与跨任务检索复用
│   │   └── agent_loop.py            # Creation-Audit-Execute-Distill 主闭环
│   ├── adapters/
│   │   ├── mujoco_tabletop.py       # MuJoCo 刚体仿真与 RGB-D 渲染适配层
│   │   ├── kinematic_mock.py        # 纯 NumPy 轻量运动学适配层（验证零改动跨平台）
│   │   └── real_robot_template.py   # 真机 SDK / ROS 2 适配与硬件急停标准模板
│   ├── real2sim/
│   │   ├── perception.py            # RGB-D 分割、桌面 ROI 滤波与 3D 点云 6D 位姿估计
│   │   ├── usd_builder.py           # OpenUSD (.usda) + Trimesh OBJ + MJCF 资产构建器
│   │   ├── physics_calibrator.py    # Real-vs-Sim 轨迹物理参数闭环校准（Mass/Friction/Damping）
│   │   └── digital_cousins.py       # 碰撞/稳定审计驱动的 Digital Cousins 场景扩增器
│   └── utils/recorder.py            # HUD 标注与 GIF 导出工具
├── scripts/                         # 一键运行与评测脚本
└── tests/                           # pytest 自动化验证套件
```

---

## 6. 自动化测试

```bash
pytest -v
```

已覆盖 5 项核心自动化测试并全部通过（`5 passed`）：
- AST 静态安全沙箱拦截（禁止 `os` / `subprocess` / `eval` / `open` / dunder 越权访问）
- 运行时三维工作空间越界拦截（`WorkspaceBoundaryError`）
- `KinematicMockAdapter` 与 `MuJoCoTabletopAdapter` 双底座下的自修复闭环与 Skill 零样本复用
- Real2Sim 3D 位姿精度（`< 3.5 cm`，实测 `< 0.5 cm`）、物理校准降幅（`> 85%`，实测 `98.5%`）、OpenUSD `.usda` 语法完整性与 Digital Cousins 无碰撞审计。

---

## License

MIT License
