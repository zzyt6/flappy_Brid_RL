import os
import random
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from pathlib import Path

sys_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys_path not in sys.path:
    sys.path.append(sys_path)
from env.wrapped_flappy_brid import GameState


class Config:
    def __init__(self):
        self.gamma = 0.99
        self.gae_lambda = 0.95
        self.num_hidden_units = 256
        self.n_actions = 2
        self.image_height = 84
        self.image_width = 84
        self.frame_stack = 4
        self.image_channels = self.frame_stack

        # 训练
        self.train_eps = None
        self.test_eps = 20
        self.max_steps = 10000
        self.update_freq = 1024
        self.batch_size = 256
        self.ppo_epochs = 4

        # 学习率（分离网络）
        self.actor_lr = 2.5e-4
        self.critic_lr = 2.5e-4
        self.lr_decay = True
        self.max_grad_norm = 0.5

        # PPO
        self.eps_clip = 0.15
        self.entropy_coef = 0.01
        self.value_loss_coef = 0.5

class FrameStack:
    """帧堆叠器，用于堆叠最近 n 帧图像"""
    def __init__(self, num_frames: int):
        self.num_frames = num_frames
        self.frames = deque(maxlen=num_frames)
    
    def reset(self, initial_frame):
        """重置并用初始帧填满"""
        self.frames.clear()
        # 用初始帧填满整个 deque
        for _ in range(self.num_frames):
            self.frames.append(initial_frame)
        return self.get_state()
    
    def push(self, frame):
        """添加新帧"""
        self.frames.append(frame)
        return self.get_state()
    
    def get_state(self):
        """获取堆叠后的状态 (num_frames, H, W)"""
        # 每帧形状: (1, H, W)，去掉第一维后堆叠
        stacked = np.concatenate([f for f in self.frames], axis=0)
        return stacked


class PolicyNet(nn.Module):
    """Actor 网络 - 独立的策略网络"""
    def __init__(self, cfg: Config):
        super(PolicyNet, self).__init__()
        
        # 独立的 CNN 特征提取器
        self.conv1 = nn.Conv2d(
            in_channels=cfg.image_channels,
            out_channels=32,
            kernel_size=8,
            stride=4,
            padding=2
        )
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=4,
            stride=2,
            padding=1
        )
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        # 计算卷积输出大小
        # 84 -> conv1(k=8,s=4,p=2) -> 21 -> conv2(k=4,s=2,p=1) -> 10 -> conv3(k=3,s=1,p=1) -> 10
        self.conv_output_size = 64 * 10 * 10
        
        # 全连接层
        self.fc1 = nn.Linear(self.conv_output_size, cfg.num_hidden_units)
        self.fc2 = nn.Linear(cfg.num_hidden_units, cfg.n_actions)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """正交初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        # 输出层使用更小的初始化
        nn.init.orthogonal_(self.fc2.weight, gain=0.01)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        action_probs = F.softmax(self.fc2(x), dim=-1)
        return action_probs


class ValueNet(nn.Module):
    """Critic 网络 - 独立的价值网络"""
    def __init__(self, cfg: Config):
        super(ValueNet, self).__init__()
        
        # 独立的 CNN 特征提取器
        self.conv1 = nn.Conv2d(
            in_channels=cfg.image_channels,
            out_channels=32,
            kernel_size=8,
            stride=4,
            padding=2
        )
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=4,
            stride=2,
            padding=1
        )
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        
        # 计算卷积输出大小
        # 84 -> conv1(k=8,s=4,p=2) -> 21 -> conv2(k=4,s=2,p=1) -> 10 -> conv3(k=3,s=1,p=1) -> 10
        self.conv_output_size = 64 * 10 * 10
        
        # 全连接层
        self.fc1 = nn.Linear(self.conv_output_size, cfg.num_hidden_units)
        self.fc2 = nn.Linear(cfg.num_hidden_units, 1)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """正交初始化"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        # 输出层使用标准初始化
        nn.init.orthogonal_(self.fc2.weight, gain=1.0)
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        state_value = self.fc2(x)
        return state_value


class PPOMemory:
    """PPO 经验存储"""
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
    
    def push(self, state, action, log_prob, reward, value, done):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
    
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
    
    def __len__(self):
        return len(self.states)


class BirdPPO:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        self.gamma = cfg.gamma
        self.gae_lambda = cfg.gae_lambda
        self.eps_clip = cfg.eps_clip
        self.entropy_coef = cfg.entropy_coef
        self.value_loss_coef = cfg.value_loss_coef
        self.max_grad_norm = cfg.max_grad_norm
        self.ppo_epochs = cfg.ppo_epochs
        self.batch_size = cfg.batch_size
        self.update_freq = cfg.update_freq
        
        # 帧堆叠器
        self.frame_stack = FrameStack(cfg.frame_stack)
        
        # 分离的 Actor 和 Critic 网络
        self.policy_net = PolicyNet(cfg).to(self.device)
        self.value_net = ValueNet(cfg).to(self.device)
        
        # 分离的优化器
        self.actor_optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.actor_lr, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.value_net.parameters(), lr=cfg.critic_lr, eps=1e-5)
        
        # 学习率调度器
        if cfg.lr_decay:
            self.initial_actor_lr = cfg.actor_lr
            self.initial_critic_lr = cfg.critic_lr
        
        # 经验存储
        self.memory = PPOMemory()
        self.sample_count = 0
    
    def set_lr(self, frac):
        """设置学习率（根据衰减比例）"""
        actor_lr = frac * self.initial_actor_lr
        critic_lr = frac * self.initial_critic_lr
        for param_group in self.actor_optimizer.param_groups:
            param_group['lr'] = actor_lr
        for param_group in self.critic_optimizer.param_groups:
            param_group['lr'] = critic_lr
    
    def _state_to_tensor(self, state):
        """将状态转换为 tensor"""
        state = np.array(state, dtype=np.float32)
        if state.ndim == 3:
            state = np.expand_dims(state, axis=0)
        return torch.tensor(state, dtype=torch.float32, device=self.device)
    
    def _to_env_action(self, action_index: int):
        """将动作索引转换为环境动作格式"""
        action = [0] * self.cfg.n_actions
        action[action_index] = 1
        return action
    
    def reset_frame_stack(self, initial_frame):
        """重置帧堆叠器"""
        return self.frame_stack.reset(initial_frame)
    
    def stack_frame(self, frame):
        """添加新帧到堆叠器"""
        return self.frame_stack.push(frame)
    
    def sample_action(self, state):
        """采样动作（训练时使用）"""
        self.sample_count += 1
        with torch.no_grad():
            state_tensor = self._state_to_tensor(state)
            # 从 policy_net 获取动作概率
            action_probs = self.policy_net(state_tensor)
            dist = Categorical(action_probs)
            action = dist.sample()
            action_log_prob = dist.log_prob(action)
            # 从 value_net 获取状态价值
            value = self.value_net(state_tensor)
            return action.item(), action_log_prob.item(), value.item()
    
    def predict_action(self, state):
        """预测动作（测试时使用）"""
        with torch.no_grad():
            state_tensor = self._state_to_tensor(state)
            action_probs = self.policy_net(state_tensor)
            action = torch.argmax(action_probs, dim=1).item()
            return action
    
    def compute_gae(self, next_value):
        """计算 GAE（Generalized Advantage Estimation）"""
        rewards = self.memory.rewards
        values = self.memory.values
        dones = self.memory.dones
        
        advantages = []
        gae = 0
        
        # 反向遍历计算 GAE
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]
            
            # TD 误差
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]
            # GAE
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages, dtype=np.float32)
        returns = advantages + np.array(values, dtype=np.float32)
        
        return advantages, returns
    
    def update_policy(self, next_state):
        """PPO 策略更新"""
        if len(self.memory) < self.update_freq:
            return None
        
        # 计算最后一个状态的价值（用于 GAE）
        with torch.no_grad():
            next_state_tensor = self._state_to_tensor(next_state)
            next_value = self.value_net(next_state_tensor)
            next_value = next_value.item()
        
        # 计算 GAE 和 returns
        advantages, returns = self.compute_gae(next_value)
        
        # 转换为 tensor
        old_states = torch.tensor(np.array(self.memory.states), device=self.device, dtype=torch.float32)
        old_actions = torch.tensor(np.array(self.memory.actions), device=self.device, dtype=torch.long)
        old_log_probs = torch.tensor(np.array(self.memory.log_probs), device=self.device, dtype=torch.float32)
        advantages = torch.tensor(advantages, device=self.device, dtype=torch.float32)
        returns = torch.tensor(returns, device=self.device, dtype=torch.float32)
        
        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO 多轮更新
        total_actor_loss = 0
        total_critic_loss = 0
        num_samples = len(self.memory)
        indices = np.arange(num_samples)
        
        for epoch in range(self.ppo_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, num_samples, self.batch_size):
                end = min(start + self.batch_size, num_samples)
                batch_indices = indices[start:end]
                
                # 获取 mini-batch
                batch_states = old_states[batch_indices]
                batch_actions = old_actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # ============ 更新 Actor (Policy Net) ============
                # 获取新的动作概率
                action_probs = self.policy_net(batch_states)
                dist = Categorical(action_probs)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy()
                
                # 计算比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # PPO clip 目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * batch_advantages
                
                # Actor 损失（取最小值，加负号变成最大化）+ 熵正则化
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()
                
                # Actor 反向传播
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                
                # ============ 更新 Critic (Value Net) ============
                # 获取状态价值
                state_values = self.value_net(batch_states).squeeze(-1)
                
                # Critic 损失
                critic_loss = F.mse_loss(state_values, batch_returns)
                
                # Critic 反向传播
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
        
        # 清空经验
        self.memory.clear()
        
        num_updates = self.ppo_epochs * ((num_samples + self.batch_size - 1) // self.batch_size)
        avg_actor_loss = total_actor_loss / num_updates
        avg_critic_loss = total_critic_loss / num_updates
        return avg_actor_loss + avg_critic_loss
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'value_net': self.value_net.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'sample_count': self.sample_count,
        }, path)
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.value_net.load_state_dict(checkpoint['value_net'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.sample_count = checkpoint.get('sample_count', 0)


def save_checkpoint(agent: BirdPPO, directory: Path, episode: int = None, keep_history: bool = False):
    """保存检查点"""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    agent.save(directory / "checkpoint_latest.pth")
    if keep_history and episode is not None:
        agent.save(directory / f"checkpoint_ep{episode}.pth")


def train(agent: BirdPPO,
          env: GameState,
          max_episodes: int = None,
          save_every: int = 1000,
          save_dir: Path = None,
          keep_history: bool = False):
    """训练函数"""
    ep_rewards = []
    ep_scores = []
    best_score = 0
    
    target_episodes = max_episodes if max_episodes is not None else agent.cfg.train_eps
    infinite_loop = target_episodes is None
    save_dir = Path(save_dir) if save_dir is not None else Path(__file__).resolve().parents[1] / "model"
    
    total_steps = 0
    episode = 0
    
    try:
        while infinite_loop or episode < target_episodes:
            # 重置环境并初始化帧堆叠
            initial_frame = env.reset(return_frame=True)
            state = agent.reset_frame_stack(initial_frame)
            
            episode_reward = 0.0
            episode_steps = 0
            
            # 学习率衰减
            if agent.cfg.lr_decay and target_episodes is not None:
                frac = 1.0 - episode / target_episodes
                agent.set_lr(frac)
            
            episode_score = 0
            for step in range(agent.cfg.max_steps):
                # 采样动作
                action_idx, action_log_prob, value = agent.sample_action(state)
                env_action = agent._to_env_action(action_idx)
                
                # 执行动作
                next_frame, reward, terminal, score = env.frame_step(env_action)
                next_state = agent.stack_frame(next_frame)
                episode_score = score  # 记录当前得分
                
                # 存储经验
                agent.memory.push(
                    state.copy(),
                    action_idx,
                    action_log_prob,
                    reward,
                    value,
                    float(terminal)
                )
                
                total_steps += 1
                episode_steps += 1
                episode_reward += reward
                state = next_state
                
                # 检查是否需要更新策略
                if len(agent.memory) >= agent.update_freq:
                    loss = agent.update_policy(next_state)
                    if loss is not None:
                        print(f"  [Update] Steps: {total_steps}, Loss: {loss:.4f}")
                
                if terminal:
                    break
            
            # 记录本轮结果
            ep_rewards.append(episode_reward)
            ep_scores.append(episode_score)
            
            # 更新最佳分数
            if episode_score > best_score:
                best_score = episode_score
                save_checkpoint(agent, save_dir / "best", episode + 1, keep_history=False)
                print(f"  [New Best Score: {best_score}]")
            
            # 打印信息
            avg_reward = np.mean(ep_rewards[-100:]) if len(ep_rewards) >= 100 else np.mean(ep_rewards)
            avg_score = np.mean(ep_scores[-100:]) if len(ep_scores) >= 100 else np.mean(ep_scores)
            print(f"Episode {episode} | Steps: {episode_steps} | Reward: {episode_reward:.2f} | "
                  f"Score: {episode_score} | Avg100 Reward: {avg_reward:.2f} | Avg100 Score: {avg_score:.2f}")
            
            # 定期保存
            if save_every and (episode + 1) % save_every == 0:
                save_checkpoint(agent, save_dir, episode + 1, keep_history=keep_history)
                print(f"  [Checkpoint saved at episode {episode + 1}]")
            
            episode += 1
            
    except KeyboardInterrupt:
        print("\n训练被用户中断，正在保存模型...")
    finally:
        save_checkpoint(agent, save_dir, episode, keep_history=keep_history)
        print(f"模型已保存到 {save_dir}")
    
    return ep_rewards, ep_scores


def test(agent: BirdPPO, env: GameState, num_episodes: int = None):
    """测试函数"""
    num_episodes = num_episodes if num_episodes is not None else agent.cfg.test_eps
    ep_rewards = []
    ep_scores = []
    
    for episode in range(num_episodes):
        # 重置环境并初始化帧堆叠
        initial_frame = env.reset(return_frame=True)
        state = agent.reset_frame_stack(initial_frame)
        
        episode_reward = 0.0
        episode_score = 0
        
        for step in range(agent.cfg.max_steps):
            action_idx = agent.predict_action(state)
            env_action = agent._to_env_action(action_idx)
            next_frame, reward, terminal, score = env.frame_step(env_action)
            next_state = agent.stack_frame(next_frame)
            
            episode_reward += reward
            episode_score = score
            state = next_state
            
            if terminal:
                break
        
        ep_rewards.append(episode_reward)
        ep_scores.append(episode_score)
        print(f"[TEST] Episode {episode} | Reward: {episode_reward:.2f} | Score: {episode_score}")
    
    print(f"\n[TEST Summary] Avg Reward: {np.mean(ep_rewards):.2f} | Avg Score: {np.mean(ep_scores):.2f}")
    return ep_rewards, ep_scores


def load_and_test(model_path: str, num_episodes: int = 20):
    """加载模型并测试"""
    cfg = Config()
    env = GameState()
    agent = BirdPPO(cfg)
    agent.load(model_path)
    print(f"模型已从 {model_path} 加载")
    return test(agent, env, num_episodes)


if __name__ == "__main__":
    # cfg = Config()
    # env = GameState()
    # agent = BirdPPO(cfg)
    
    # # 训练
    # train(agent, env, save_every=1000, max_episodes=10000000)
    
    # 测试（取消注释以运行测试）
    # 使用基于脚本位置的绝对路径
    model_dir = Path(__file__).resolve().parents[1] / "model"
    load_and_test(str(model_dir /"checkpoint_latest.pth"), num_episodes=20)
