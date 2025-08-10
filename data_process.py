import json
import pandas as pd
import numpy as np
import hashlib

def stable_hash(text):
    # 用 sha256 把字符串变成稳定的数值，再取前几位转换为整数
    return int(hashlib.sha256(text.encode('utf-8')).hexdigest(), 16) % 1000

def load_input_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def process_data(data):
    # 把json转DataFrame
    df = pd.DataFrame.from_dict(data, orient='index')
    df.reset_index(inplace=True)
    df.rename(columns={'index': 'university'}, inplace=True)

    # 城市字符串映射
    df['city_factor'] = df['city'].apply(stable_hash)

    # 数值字段（不含城市one-hot）
    numeric_cols = ['word_number_in_name', 'strokes_of_first_character', 'ARWU', 'QS', 'Latitude', 'Longitude']

    # 拼接特征列
    features = pd.concat([df[numeric_cols], df[['city_factor']]], axis=1)

    # ---------- 逆天公式计算排名 ----------
    score = (
        0.11 * (10 - df['strokes_of_first_character']) ** 2.0 +  # 笔画数越少分数越高
        0.48 * df['word_number_in_name'] +  # 简化词数计算
        0.01 * np.exp(-df['QS']/500) +  # QS排名越小分数越高，用指数衰减
        0.01 * (df['ARWU'] + 100) ** 0.75 +  # ARWU加权放大，但用0.75次方避免差距过大
        0.91 * np.sin(df['Latitude']/30) * np.cos(df['Longitude']/60)  # 地理位置影响
    )
    
    target = score  # 越小越强，target 代表“逆天排名分”
    return features, target, df['university']

def save_features(features, target, universities):
    features['target_ARWU'] = target
    features['university'] = universities

    # 按 target 排序：越大越靠前
    features_sorted = features.sort_values(by='target_ARWU', ascending=False)

    # 保存到 CSV
    features_sorted.to_csv('features.csv', index=False, encoding='utf-8-sig')
    print('features.csv 已生成（按 target_ARWU 排序）')


def main():
    data = load_input_json('input.json')
    features, target, universities = process_data(data)
    save_features(features, target, universities)

if __name__ == '__main__':
    main()
