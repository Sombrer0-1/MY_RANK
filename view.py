import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def plot_university_rankings():
    # 设置中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    
    # 读取排名数据并按得分降序排序
    rankings = pd.read_csv('rank.csv', encoding='utf-8')
    rankings = rankings.sort_values('predicted_score', ascending=True)  # ascending=True使得在图表中最高分在最上面
    
    # 创建图形，调整为更合适的尺寸比例
    plt.figure(figsize=(10, len(rankings) * 0.3))  # 减小宽度，增加每个条形的高度
    
    # 归一化得分以缩短条形长度
    max_score = rankings['predicted_score'].max()
    min_score = rankings['predicted_score'].min()
    normalized_scores = (rankings['predicted_score'] - min_score) / (max_score - min_score) * 10
    
    # 绘制排名柱状图
    bars = plt.barh(np.arange(len(rankings)), normalized_scores, height=0.4)  # 减小条形高度，让间距更大
    
    # 使用更柔和的颜色渐变
    colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(rankings)))  # 使用红蓝色谱
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    # 高亮显示大连理工大学
    dlut_mask = rankings['university'] == '大连理工大学'
    if dlut_mask.any():
        dlut_index = dlut_mask.values.argmax()
        bars[dlut_index].set_color('#FF3366')  # 使用更鲜艳的红色
    
    # 设置图表样式，分离排名和学校名字，分别右对齐
    real_ranks = len(rankings) - np.arange(len(rankings))  # 计算实际排名（倒序）
    y_labels = [f"{rank:>3}  {name:>20}" for rank, name in zip(real_ranks, rankings['university'])]  # 排名和校名右对齐
    plt.yticks(np.arange(len(rankings)), y_labels, fontsize=12, fontweight='bold')  # 增大字体
    
    # 截断超长校名并添加省略号
    max_name_length = 15  # 设置校名最大长度
    truncated_names = [name if len(name) <= max_name_length else name[:max_name_length] + '...' for name in rankings['university']]

    # 手动绘制排名和校名，确保对齐
    for i, (rank, name) in enumerate(zip(real_ranks, truncated_names)):
        plt.text(-1.5, i, f"{rank:>3}", ha='right', va='center', fontsize=10, fontweight='bold')  # 排名右对齐
        plt.text(-1.4, i, f"{name}", ha='left', va='center', fontsize=10, fontweight='bold')  # 校名左对齐

    # 隐藏默认的 y 轴刻度
    plt.gca().yaxis.set_visible(False)
    
    # 添加标题和标签
    plt.title('985大学排名-野到没边榜', pad=20, fontsize=18, fontweight='bold')  # 增大标题字体
    plt.xlabel('野榜得分（归一化）', fontsize=14)  # 增大标签字体
    
    # 移除所有边框，让图表更简洁
    for spine in plt.gca().spines.values():
        spine.set_visible(False)
    
    # 添加淡色网格线
    plt.grid(axis='x', linestyle='--', alpha=0.3, color='gray')
    
    # 在条形上添加原始分数值
    for i, bar in enumerate(bars):
        score = rankings['predicted_score'].iloc[i]
        plt.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{score:.2f}', 
                va='center', fontsize=12, fontweight='bold',  # 增大字体
                bbox=dict(facecolor='white', alpha=0.9, edgecolor='none', pad=2))
    
    # 调整图表左侧空白区域
    plt.subplots_adjust(left=0.8)  # 增加左侧空白
    
    # 调整布局并保存
    plt.tight_layout()
    plt.savefig('university_rankings_full.png', dpi=300, bbox_inches='tight')
    print("\n📊 完整排名可视化结果已保存为 'university_rankings_full.png'")

if __name__ == '__main__':
    plot_university_rankings()