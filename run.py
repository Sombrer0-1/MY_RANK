import json
import torch
import pandas as pd
import numpy as np
from train import UniversityRanker

def load_data(file_path='input.json'):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 将数据转换为DataFrame
    records = []
    for university, info in data.items():
        record = {
            'university': university,
            'word_number_in_name': info['word_number_in_name'],
            'strokes_of_first_character': info['strokes_of_first_character'],
            'ARWU': info['ARWU'],
            'QS': info['QS'],
            'Latitude': info['Latitude'],
            'Longitude': info['Longitude'],
            'city_factor': hash(info['city']) % 1000  # 使用相同的city_factor计算方法
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    return df

def prepare_features(df):
    features = ['word_number_in_name', 'strokes_of_first_character', 'ARWU', 'QS', 
                'Latitude', 'Longitude', 'city_factor']
    X = df[features]
    
    # 使用与训练时相同的标准化方法
    X_mean = pd.read_csv('features.csv')[features].mean()
    X_std = pd.read_csv('features.csv')[features].std()
    X = (X - X_mean) / X_std
    
    return torch.FloatTensor(X.values)

def predict_rankings(model, features, universities):
    model.eval()
    with torch.no_grad():
        # 使用rank_score方法获取每所学校的得分
        scores = model.rank_score(features)
    
        # 创建结果DataFrame
        results = pd.DataFrame({
            'university': universities,
            'predicted_score': scores.detach().numpy()
        })
    
        # 按预测分数排序（分数越高排名越前）
        results_sorted = results.sort_values('predicted_score', ascending=False)
        results_sorted['rank'] = range(1, len(results_sorted) + 1)
    
        # 计算每所学校与大连理工大学的胜率
        dlut_idx = np.where(universities == '大连理工大学')[0][0]
        dlut_features = features[dlut_idx].unsqueeze(0).expand(len(features), -1)
        other_features = features
    
        win_probs = model(dlut_features, other_features).detach().numpy().flatten()
        results_sorted['vs_dlut'] = win_probs
    
    return results_sorted

def main():
    print("加载数据...")
    df = load_data()
    features = prepare_features(df)
    
    print("加载模型...")
    model = UniversityRanker()
    model.load_state_dict(torch.load('university_ranking_model.pt'))
    
    print("预测排名...")
    rankings = predict_rankings(model, features, df['university'])
    
    print("\n📊 大学排名预测结果:")
    print(rankings.to_string(index=False))
    
    # 找到大连理工大学的排名
    dlut_rank = rankings[rankings['university'] == '大连理工大学']['rank'].iloc[0]
    print(f"\n🎯 大连理工大学的预测排名: 第{dlut_rank}名")
    
    # 保存结果到CSV
    rankings.to_csv('rank.csv', index=False, encoding='utf-8')
    print("\n✅ 预测结果已保存到 'rank.csv'")

if __name__ == '__main__':
    main()