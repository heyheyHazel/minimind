# download_reward_model.py
from modelscope import snapshot_download
import os

# 指定下载位置：下载到当前目录下的 external_models 文件夹
target_dir = './external_models'

print("正在下载 InternLM2-1.8B-Reward 模型 (作为GRPO的裁判)...")

# 下载上海AI实验室的这个奖励模型
model_dir = snapshot_download(
    'Shanghai_AI_Laboratory/internlm2-1_8b-reward', 
    cache_dir=target_dir
)

print(f"下载成功！模型路径在: {model_dir}")
