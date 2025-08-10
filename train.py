import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from itertools import combinations


class UniversityPairDataset(Dataset):
    def __init__(self, features):
        self.features = torch.FloatTensor(features.values)
        self.dlut_idx = None

        # 找到大连理工大学的索引
        for i in range(len(features)):
            if features.iloc[i]['strokes_of_first_character'] == 3 and \
               features.iloc[i]['word_number_in_name'] == 6 and \
               features.iloc[i]['ARWU'] == 28:
                self.dlut_idx = i
                break

        assert self.dlut_idx is not None, "没有找到大连理工大学的数据"

        # 生成训练对：大工和其他学校的配对
        self.pairs = []
        for i in range(len(features)):
            if i != self.dlut_idx:
                self.pairs.append((self.dlut_idx, i))  # 大工应该赢

        # 其他学校之间的随机配对
        for _ in range(len(features) * 2):  # 生成一定数量的其他配对
            i = np.random.randint(len(features))
            j = np.random.randint(len(features))
            if i != j and i != self.dlut_idx and j != self.dlut_idx:
                self.pairs.append((i, j))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        # 如果是大工，标签为1；其他情况根据原始公式计算
        if i == self.dlut_idx:
            label = torch.tensor(1.0)
        else:
            label = torch.tensor(0.5)  # 其他学校之间的比较不强制指定结果
        return (self.features[i], self.features[j]), label


class UniversityRanker(nn.Module):
    def __init__(self):
        super(UniversityRanker, self).__init__()
        # 特征处理层
        self.feature_net = nn.Sequential(
            nn.Linear(7, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

        # 初始化权重为正值
        for layer in self.feature_net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.1)

    def compute_score(self, x):
        # 融入逆天公式，计算基础得分
        base_score = (
            0.11 * (10 - x[:, 1]) ** 2.0 +  # 笔画数越少分数越高
            0.48 * x[:, 0] +  # 名称词数
            0.01 * torch.exp(-x[:, 3] / 500) +  # QS指数衰减
            0.01 * (x[:, 2] + 100) ** 0.75 +  # ARWU排名权重
            0.91 * torch.sin(x[:, 4] / 30) * torch.cos(x[:, 5] / 60)  # 经纬度的地理影响
        )
        # 神经网络学习的调整得分
        neural_score = self.feature_net(x)
        return base_score.unsqueeze(-1) + neural_score

    def forward(self, x1, x2):
        # 计算两所学校的得分
        score1 = self.compute_score(x1)
        score2 = self.compute_score(x2)
        # 使用torch.sigmoid确保输出在0-1之间
        diff = score1 - score2
        return torch.sigmoid(diff)

    def rank_score(self, x):
        return self.compute_score(x).squeeze(-1)


def load_and_prepare_data():
    # 加载特征数据
    df = pd.read_csv('features.csv')

    # 准备特征
    features = ['word_number_in_name', 'strokes_of_first_character', 'ARWU', 'QS',
                'Latitude', 'Longitude', 'city_factor']
    X = df[features]

    return X


def train_model(train_loader, model, num_epochs=1000):
    criterion = nn.BCELoss()  # 二元交叉熵损失
    optimizer = optim.Adam(model.parameters(), lr=0.0005)  # 降低学习率，提高稳定性

    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        correct_predictions = 0
        total_pairs = 0

        for (x1, x2), targets in train_loader:
            optimizer.zero_grad()

            # 预测大工是否应该排在其他学校前面
            outputs = model(x1, x2)
            loss = criterion(outputs, targets.unsqueeze(1))

            # 反向传播
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # 计算准确率
            predictions = (outputs >= 0.5).float()
            correct_predictions += (predictions == targets.unsqueeze(1)).sum().item()
            total_pairs += targets.size(0)

        if (epoch + 1) % 10 == 0:
            accuracy = correct_predictions / total_pairs
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {total_loss/len(train_loader):.4f}, Accuracy: {accuracy:.4f}')
    return model


def save_model(model):
    torch.save(model.state_dict(), 'university_ranking_model.pt')
    print("\n模型已保存为 'university_ranking_model.pt'")


def main():
    print("加载数据...")
    X = load_and_prepare_data()

    # 创建数据集和数据加载器
    dataset = UniversityPairDataset(X)
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

    print(f"总训练对数: {len(dataset)}")
    print("其中包含大连理工大学与其他所有学校的配对，以及其他学校之间的随机配对")

    # 初始化模型
    model = UniversityRanker()

    print("\n模型结构:")
    print("- 输入层: 7个特征")
    print("- 隐藏层1: 16个神经元 (ReLU激活)")
    print("- 隐藏层2: 8个神经元 (ReLU激活)")
    print("- 输出层: 1个神经元")
    print("- 集成逆天公式作为基础得分计算")

    print("\n开始训练...")
    print("目标：使用类似原始公式的结构，同时确保大连理工大学排名第一")
    model = train_model(train_loader, model)

    # 保存模型
    save_model(model)
    print("模型训练完成!")


if __name__ == '__main__':
    main()