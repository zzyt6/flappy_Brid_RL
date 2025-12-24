# 🐦 Flappy Bird Reinforcement Learning

> 使用强化学习方法训练智能体自动玩 Flappy Bird 的实验项目  
> Reinforcement Learning–based Agent for Playing Flappy Bird

---

## 📌 项目简介（Introduction）

本项目基于经典小游戏 **Flappy Bird**，构建了一个强化学习训练环境，通过与环境的持续交互，使智能体学习在复杂、连续的障碍场景中做出最优决策，从而实现**自主、稳定地通关飞行**。

项目主要关注以下问题：

- 如何将游戏状态转化为强化学习可处理的状态空间  
- 如何设计合理的奖励函数以引导智能体学习  
- 不同训练参数对收敛速度和策略稳定性的影响  

该项目适合作为：
- 强化学习入门实验
- 游戏 AI / 决策智能体示例
- 算法课程或课程设计参考

---

## 🧠 方法概述（Method Overview）

本项目采用强化学习PPO的基本框架：

- **环境（Environment）**：Flappy Bird 游戏环境  
- **状态（State）**：小鸟位置、速度、管道间距等信息  
- **动作（Action）**：是否拍翅（上升 / 不操作）  
- **奖励（Reward）**：
  - 成功通过管道获得正奖励
  - 撞击管道或地面获得负奖励

根据实验设置，可进一步扩展为：
- Q-learning / Deep Q-Network (DQN)
- Policy Gradient
- Actor-Critic 等方法

---

## 🏗️ 项目结构（Project Structure）

```text
flappy_Brid_RL/
│
├── env/                # Flappy Bird 环境封装
├── agent/              # 强化学习智能体
├── train.py            # 训练主程序
├── test.py             # 测试/评估脚本
├── config.py           # 参数配置文件
├── assets/             # 游戏资源（图片/音效等）
├── requirements.txt    # Python 依赖
└── README.md           # 项目说明文档
```

---

## 🚀 快速开始（Quick Start）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 快速训练（Fast Training）

使用 `FAST_TRAIN=1` 环境变量可关闭渲染和 FPS 限制，大幅加速训练：

```bash
cd agent
FAST_TRAIN=1 python Brid_ppo.py
```

> 💡 快速训练模式下窗口可能显示黑屏，这是正常的（渲染已关闭）

### 正常训练（带渲染）

```bash
cd agent
python Brid_ppo.py
```

### 测试模型（Test）

训练完成后，修改 `Brid_ppo.py` 底部代码，取消测试部分注释：

```python
# 测试
model_dir = Path(__file__).resolve().parents[1] / "model"
load_and_test(str(model_dir / "checkpoint_latest.pth"), num_episodes=20)
```

或者测试最佳模型：

```bash
cd agent
python Brid_ppo.py  # 确保 main 中调用 load_and_test
```

---

## 📊 训练效果（Results）

<!-- 在这里放置训练结果图片 -->

### 演示效果

![游戏演示](assets/images/demo.gif)

---

## 📝 奖励设计（Reward Design）

| 事件 | 奖励 |
|------|------|
| 存活（每步） | +0.01 |
| 成功穿过管道 | +10 |
| 撞到管道/地面 | -10 |
| 飞到天花板 | -0.05（不结束）|
