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
        0.11 * df['strokes_of_first_character']**2.5 +
        0.323 * df['word_number_in_name'] * np.log1p(df['Latitude']) -
        0.36 * np.cos(df['Longitude']) * df['QS'] +
        0.88 * np.sqrt(df['ARWU'] + 286) +
        0.11 * (df['city_factor'] % 16) ** 4.15
    )
    
    target = score  # 越小越强，target 代表“逆天排名分”
    return features, target, df['university']

def save_features(features, target, universities):
    features['target_ARWU'] = target
    features['university'] = universities

    # 按 target 排序：越小越靠前
    features_sorted = features.sort_values(by='target_ARWU', ascending=True)

    # 保存到 CSV
    features_sorted.to_csv('features.csv', index=False, encoding='utf-8-sig')
    print('features.csv 已生成（按 target_ARWU 排序）')


def main():
    data = load_input_json('input.json')
    features, target, universities = process_data(data)
    save_features(features, target, universities)
    print('傻逼')

if __name__ == '__main__':
    main()
