# Zhipu_Pr_JAKA

这是一个面向 JAKA 机器人平台的具身智能仓库。项目把语音交互、视觉感知、大模型规划、机器人控制和抓取执行组合在一起，用于完成“听懂指令 -> 感知环境 -> 规划步骤 -> 执行动作”的闭环任务。

当前代码已经过多轮演进。推荐把它理解成一个机器人系统仓库，而不是单纯的“语音项目”。新的正式包入口是 `robot/`；`voice/` 仍然保留，但只作为兼容命名空间。

## 仓库能做什么

- 语音输入、ASR、TTS、VAD 对话控制
- 基于 VLM/LLM 的意图理解与任务规划
- 基于 RGB-D、SAM、ZeroGrasp 的目标定位和抓取推理
- 底盘导航、JAKA 机械臂控制、夹爪控制
- 长程任务执行、失败恢复、运行日志记录

## 推荐阅读顺序

如果你是重新接手这个仓库，建议按这个顺序看：

1. 看本文，先知道仓库用途、入口和目录结构。
2. 看 [docs/architecture.md](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/docs/architecture.md)，理解系统分层和主链路。
3. 看 [main_hand.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/main_hand.py)，确认主控制器如何装配组件。
4. 看 [robot/app/command_dispatcher.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/robot/app/command_dispatcher.py) 和 [robot/app/startup.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/robot/app/startup.py)，理解应用层入口。
5. 再按需进入 `robot/agents`、`robot/control`、`robot/perception`、`robot/audio`。

## 关键入口

- 主程序: [main_hand.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/main_hand.py)
- 纯对话测试: [continuous_dialogue.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/continuous_dialogue.py)
- 推荐包入口: [robot](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/robot)

## 目录结构

- `robot/`: 当前推荐的核心系统包
- `robot/app/`: 启动流程、命令分发、应用层编排
- `robot/agents/`: 任务理解、规划、执行编排
- `robot/audio/`: ASR、TTS、VAD、音频工具
- `robot/control/`: 机器人 API、执行器、恢复、世界模型
- `robot/perception/`: 视觉观测、定位、抓取前感知
- `robot/utils/`: 配置、依赖检查、运行时产物管理
- `voice/`: 历史兼容命名空间，不建议新增代码继续使用
- `action_sequence/`: 更靠近硬件的底层动作脚本
- `tools/`: 相机、日志、UI 等辅助工具
- `examples/`: 单功能实验脚本
- `tests/`: 测试代码
- `docs/`: 深入说明文档
- `pyorbbecsdk/`: Orbbec SDK 相关代码和构建产物

## 运行方式

### 1. 安装基础依赖

```bash
conda create --name pr python=3.10
conda activate pr
pip install -r requirements.txt
```

### 2. 准备模型和外部依赖

这个仓库依赖以下外部能力，缺一部分也许仍能跑通局部模块，但完整链路需要全部具备：

- 智谱 / DashScope / DeepSeek 等模型 API Key
- Orbbec 深度相机环境
- ROS2 与 JAKA 机械臂相关服务
- 夹爪串口设备
- ZeroGrasp 或相关抓取服务

### 3. 启动主程序

```bash
python3 main_hand.py
```

### 4. 只测试对话链路

```bash
python3 continuous_dialogue.py
```

## 常用环境变量

- `ZHIPUAI_API_KEY`: 智谱 API Key
- `Zhipu_real_demo_API_KEY`: DashScope/VLM 相关 Key
- `DEEPSEEK_API_KEY`: 规划器使用的 DeepSeek Key
- `TASK_PROCESSOR_MODE`: `behavior_tree` 或 `function_call`
- `USE_VOICE_INPUT`: `true`、`false` 或 `auto`

## 当前状态说明

- `robot/` 已经是推荐入口，但底层实现仍大量复用 `voice/` 目录中的原始代码。
- 仓库里仍有实验代码、历史实现和第三方 SDK 代码，已经开始收敛，但还没有完全做完。
- 文档已经整理到 `README + docs/`，顶层零散说明文件已删除或收敛。

## 文档索引

- 系统架构: [docs/architecture.md](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/docs/architecture.md)
- 开发者参考: [docs/engineer_reference.md](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/docs/engineer_reference.md)
- 规划与工程说明: [docs/planner_engineer.md](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/docs/planner_engineer.md)
- 演进路线: [docs/roadmap.md](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/docs/roadmap.md)
- 脚本说明: [docs/scripts.md](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/docs/scripts.md)

## 不建议优先关注的内容

以下内容不是你重新接手仓库时的第一优先级：

- `examples/` 里的单点实验脚本
- `runs/`、`recordings/` 这类运行产物
- `voice/` 下的兼容层说明
- 零散的历史规划草案和临时笔记
