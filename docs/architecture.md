# 系统架构

## 项目定位

`Zhipu_Pr_JAKA` 是一个机器人系统仓库，不是单一语音项目。它把以下能力连接起来：

- `audio`: 听和说
- `perception`: 看和定位
- `agents`: 理解任务并生成执行方案
- `control`: 执行动作并维护状态
- `app`: 串起整条运行链路

## 主链路

典型流程如下：

1. 用户输入语音或文本。
2. 音频模块完成录音、VAD、ASR、TTS。
3. `RobotCommandProcessor` 判断是聊天还是任务。
4. 对复杂任务，规划器生成 plan。
5. 执行器调度观测、导航、抓取、递交等技能。
6. 感知结果回写 `WorldModel`，形成闭环。

## 分层说明

### `robot/app`

应用层。

- [robot/app/startup.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/robot/app/startup.py): 程序启动、输入模式解析、启动说明
- [robot/app/command_dispatcher.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/robot/app/command_dispatcher.py): 输入获取、睡眠/唤醒状态机、聊天/任务分发

### `robot/audio`

语音链路。

- ASR
- TTS
- VAD
- 音频录制和播放工具

### `robot/agents`

认知和规划层。

- 命令理解
- 行为树/长程规划
- 函数调用模式执行
- 动态动作和工程代理

### `robot/control`

执行与状态层。

- `SkillExecutor`
- `RobotAPI`
- `WorldModel`
- Recovery / task structures / skill contracts

### `robot/perception`

视觉感知与定位层。

- 图像采集
- VLM 目标检测
- 深度定位
- SAM / ZeroGrasp 相关能力

### `action_sequence`

更贴近硬件控制的底层脚本：

- 导航
- 夹爪
- 关节动作

## 当前推荐入口

重新接手代码时，建议优先看这些文件：

- [main_hand.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/main_hand.py)
- [robot/app/command_dispatcher.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/robot/app/command_dispatcher.py)
- [voice/agents/VLM.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/voice/agents/VLM.py)
- [voice/agents/planner.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/voice/agents/planner.py)
- [voice/control/executor.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/voice/control/executor.py)
- [voice/perception/observer.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/voice/perception/observer.py)

## 命名说明

- `robot/` 是当前推荐入口。
- `voice/` 仍保留，是兼容命名空间。
- 之所以没有一次性把全部实现物理迁移到 `robot/`，是为了避免大规模改路径影响现有功能。
