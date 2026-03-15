# 脚本说明

这个文件用于说明仓库根目录和辅助目录中的脚本用途，避免把实验脚本、一次性工具和主入口混在一起理解。

## 主入口脚本

### [main_hand.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/main_hand.py)

主程序入口。

用途：
- 初始化机器人控制器
- 装配音频、规划、感知、控制模块
- 进入主循环

### [continuous_dialogue.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/continuous_dialogue.py)

纯对话链路测试入口。

用途：
- 不连接完整机器人执行链路
- 只验证录音、ASR、LLM、TTS 对话闭环

## 根目录辅助脚本

### [capture_aligned_images.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/capture_aligned_images.py)

相机辅助脚本，不是主系统入口。

用途：
- 订阅对齐后的 RGB / Depth 图像
- 保存同步帧到本地
- 用于相机调试和数据采样

建议：
- 保留
- 实际实现已归位到 `tools/camera/`
- 根目录文件保留为兼容入口

### [keyboardController.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/keyboardController.py)

历史键盘控制脚本，不属于当前主链路。

用途：
- 监听键盘事件
- 执行一些分级动作或调试动作

建议：
- 作为历史/调试脚本保留
- 不建议作为当前系统主入口理解
- 实际实现已归位到 `tools/legacy/`
- 根目录文件保留为兼容入口

### [run_libero_eval_real_robot.py](/home/user/Desktop/JAKA/Zhipu_Pr_JAKA/run_libero_eval_real_robot.py)

评测脚本，不属于日常运行主程序。

用途：
- 面向真实机器人评测流程
- 接入相机、JAKA 伺服、夹爪和 websocket policy

建议：
- 保留
- 归类为评测工具
- 实际实现已归位到 `tools/eval/`
- 根目录文件保留为兼容入口

## 目录级脚本

### `examples/`

单点实验和验证脚本。

用途：
- 验证某个子模块
- 做小规模功能测试

不建议作为理解主系统的起点。

### `tools/`

辅助工具目录。

用途：
- 相机工具
- 日志工具
- UI 工具
- 视觉工具

### `scripts/`

偏工程化的批处理和统计脚本。

用途：
- 运行测试套件
- 导出工具契约
- 审计错误码
- 统计评测指标

## 当前建议

重新接手仓库时：

1. 先看 `README.md`
2. 再看 `docs/architecture.md`
3. 然后只关注 `main_hand.py`、`continuous_dialogue.py`、`robot/`
4. 暂时忽略 `examples/`、根目录辅助脚本和历史调试脚本
