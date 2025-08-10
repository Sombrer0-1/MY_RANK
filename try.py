# 用于搜索使大连理工大学排名第一的参数组合
# 需要在 GPU 上运行，确保安装了 PyTorch 和 tqdm 库
import json
import pandas as pd
import numpy as np
import torch
import hashlib
import itertools
from tqdm import tqdm

def stable_hash(text):
    return int(hashlib.sha256(text.encode('utf-8')).hexdigest(), 16) % 1000

def load_data(file_path='input.json'):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    df = pd.DataFrame.from_dict(data, orient='index')
    df.reset_index(inplace=True)
    df.rename(columns={'index': 'university'}, inplace=True)
    df['city_factor'] = df['city'].apply(stable_hash)
    return df

def df_to_tensor(df):
    columns = ['strokes_of_first_character', 'word_number_in_name', 'QS', 'ARWU', 'Latitude', 'Longitude', 'city_factor']
    data = torch.tensor(df[columns].values, dtype=torch.float32).to('cuda')
    return data

def compute_score_gpu(df_tensor, params):
    strokes = df_tensor[:, 0].unsqueeze(0)
    words   = df_tensor[:, 1].unsqueeze(0)
    qs      = df_tensor[:, 2].unsqueeze(0)
    arwu    = df_tensor[:, 3].unsqueeze(0)
    lat     = df_tensor[:, 4].unsqueeze(0)
    lon     = df_tensor[:, 5].unsqueeze(0)
    city    = df_tensor[:, 6].unsqueeze(0)

    w1, w2, w3, w4, w5 = params[:, 0:1], params[:, 1:2], params[:, 2:3], params[:, 3:4], params[:, 4:5]

    score = (
        w1 * (10 - strokes) ** 2.0 +  # 笔画数越少分数越高
        w2 * words +  # 简化词数计算
        w3 * torch.exp(-qs/500) +  # QS排名越小分数越高，用指数衰减
        w4 * (arwu + 100) ** 0.75 +  # ARWU加权放大，但用0.75次方避免差距过大
        w5 * torch.sin(lat/30) * torch.cos(lon/60)  # 地理位置影响
    )
    return score

def generate_param_grid(weight_range):
    grid = torch.tensor(list(itertools.product(weight_range, repeat=5)), dtype=torch.float32).to('cuda')
    return grid

def find_best_param(df, scores, param_grid):
    dlut_idx = df[df['university'] == '大连理工大学'].index[0]
    for i, score_row in tqdm(enumerate(scores), total=len(scores), desc="🔍 搜索最优参数"):
        top_idx = torch.argmax(score_row).item()
        if top_idx == dlut_idx:
            return param_grid[i], score_row
    return None, None

def save_result(df, score_tensor, weights):
    df['target_ARWU'] = score_tensor.cpu().numpy()
    df_sorted = df.sort_values(by='target_ARWU', ascending=False)
    df_sorted.to_csv('features_dlut_first_gpu.csv', index=False, encoding='utf-8-sig')
    print(f'\n✅ 已保存 features_dlut_first_gpu.csv')
    print(f'参数组合使大连理工大学第一：{weights.tolist()}')

def main():
    print("🚀 加载数据...")
    df = load_data()
    df_tensor = df_to_tensor(df)

    print("🧮 生成参数网格...")
    weight_range = np.arange(0.01, 2.01, 0.1)  # 更小的范围，更细的步长
    param_grid = generate_param_grid(weight_range)
    
    # 打印大连理工大学的指标值
    dlut_idx = df[df['university'] == '大连理工大学'].index[0]
    print("\n📊 大连理工大学的指标值：")
    for col in ['strokes_of_first_character', 'word_number_in_name', 'QS', 'ARWU', 'Latitude', 'Longitude', 'city_factor']:
        print(f"{col}: {df.loc[dlut_idx, col]}")

    print(f"📊 总参数组合数量: {param_grid.shape[0]}")

    print("⚡ GPU 上批量计算分数...")
    scores = compute_score_gpu(df_tensor, param_grid)

    print("🔍 查找大工第一的参数...")
    best_param, best_score = find_best_param(df, scores, param_grid)

    if best_param is not None:
        save_result(df, best_score, best_param)
    else:
        print("❌ 没有找到大工第一的参数组合，请扩大搜索范围。")

if __name__ == '__main__':
    main()
