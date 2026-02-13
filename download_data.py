import os
from modelscope.hub.file_download import dataset_file_download

# 确保dataset目录存在
os.makedirs('./dataset', exist_ok=True)

print("开始下载DPO数据，请耐心等待...")


path = dataset_file_download(
    dataset_id='gongjy/minimind_dataset',
    file_path='dpo.jsonl',
    local_dir='./dataset'
)
print(f"下载完成！文件路径: {path}")

print("开始下载 RL 数据...")
path_r1 = dataset_file_download(
    dataset_id='gongjy/minimind_dataset',
    file_path='r1_mix_1024.jsonl',
    local_dir='./dataset'
)

path_rlaif = dataset_file_download(
    dataset_id='gongjy/minimind_dataset',
    file_path='rlaif-mini.jsonl',
    local_dir='./dataset'
)

print(f"RL数据下载完成！文件路径: {path_r1}")
print(f"RL数据下载完成！文件路径: {path_rlaif}")
