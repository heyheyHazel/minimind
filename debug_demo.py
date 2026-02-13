import torch
from model.LMConfig import MiniMindConfig
from model.model import MiniMindForCausalLM

# ==========================================
# 1. 创建一个迷你的配置 (方便CPU跑，不卡顿)
# ==========================================
config = MiniMindConfig(
    dim=64,           # 也就是 hidden_size，设小点方便看
    n_layers=2,       # 只弄2层，不用8层，逻辑是一样的
    max_seq_len=16,   # 序列长度设短点
    n_heads=2,        # 2个头
    vocab_size=100,   # 假装只有100个词
    use_moe=False     # 先把 MoE 关了，先看懂基础的
)

# ==========================================
# 2. 实例化模型
# ==========================================
print("正在初始化模型...")
model = MiniMindForCausalLM(config)

# 如果想用 CPU 跑 debug，这行就够了。如果服务器有卡，可以 model.cuda()
device = 'cpu' 
model.to(device)

# ==========================================
# 3. 造一点假数据 (Dummy Data)
# ==========================================
# 假设 Batch_Size=2, Seq_Len=10
# 随机生成一些 0~100 之间的整数作为 token ID
input_ids = torch.randint(0, 100, (2, 10)).to(device)

print(f"输入数据形状: {input_ids.shape}")  # 应该是 [2, 10]

# ==========================================
# 4. 前向传播 (这里是 Debug 的核心！)
# ==========================================
print("开始前向传播...")
# 我们随便给个 labels，这样它才会计算 loss
labels = input_ids.clone()

# ===> 在下面这一行打断点 <===
output = model(input_ids=input_ids, labels=labels)

print("计算完成！")
print(f"Loss: {output.loss}")
print(f"Logits形状: {output.logits.shape}")
