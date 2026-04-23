import torch
import torch.nn as nn
import torch.optim as optim
import random
import copy

from wm_base import WatermarkTask

class MLPDetector(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # 二分類輸出 logits
        )

    def forward(self, x):
        return self.classifier(x)

class StudentWatermarkTask(WatermarkTask):
    def __init__(self, clean_model: nn.Module, num_models: int = 10, perturbation_factor: float = 0.01, batch_size: int = 128, device: str = 'cuda'):
        """
        Initialize the student watermark task. 
        This class inherits from the base class `WatermarkTask` and implements the necessary methods.

        Args:
            clean_model (nn.Module): The clean pre-trained model.
            num_models (int): Number of perturbed models to generate.
            perturbation_factor (float): Factor to control the amount of perturbation.
            batch_size (int): Batch size for the CIFAR-10 DataLoader.
            device (str): Device to run the models on ('cpu' or 'cuda').
        """
        super().__init__(clean_model, num_models, perturbation_factor, batch_size, device)
        self.detector = None  # Initialize detector as None

    def insert_watermark(self, model: nn.Module) -> nn.Module:
        #[TODO]
        model = copy.deepcopy(model)  # 確保不修改原始模型
        model = model.to(self.device)
        model.train()

        # 定義一個目標向量作為水印訊號（可固定 seed）
        torch.manual_seed(42)
        # 將水印加在最後一層全連接層model.fc和model.layer3[1].conv2的權重上
        target_vector = torch.randn_like(model.fc.weight.data)
        target_conv_weight = torch.randn_like(model.layer3[1].conv2.weight.data)

        optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        # lambda_wm = 0.05 
        lambda_wm = 0.5

        for epoch in range(5):
            for imgs, labels in self.train_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                output = model(imgs)

                loss_cls = criterion(output, labels)

                # 水印 loss：將 model.fc.weight 引導接近 target_vector
                # 並將 model.layer3[1].conv2.weight 引導接近 target_conv_weight
                loss_wm = nn.functional.mse_loss(model.fc.weight, target_vector)
                loss_wm += nn.functional.mse_loss(model.layer3[1].conv2.weight, target_conv_weight)

                loss = loss_cls + lambda_wm * loss_wm
                loss.backward()
                optimizer.step()

        return model

    def extract_features(self, model: nn.Module) -> torch.Tensor:
        #[TODO]
        # 選擇最後一層全連接層的權重作為特徵
        with torch.no_grad():
            fc_weights = model.fc.weight.data.flatten()
            fc_weights = nn.functional.normalize(fc_weights, dim=0)  # 標準化
            conv_weights = model.layer3[1].conv2.weight.data.flatten()
            conv_weights = nn.functional.normalize(conv_weights, dim=0)  # 標準化
            # 將兩個權重串接起來
            weights = torch.cat((fc_weights, conv_weights))
            weights = weights.to(self.device)
        return weights
        #     trigger_imgs = self.feature_imgs[:16]  # 取前幾張作為 trigger base
        #     trigger_imgs = trigger_imgs + 0.01 * torch.randn_like(trigger_imgs)
        #     trigger_imgs = torch.clamp(trigger_imgs, 0, 1)

        #     # 取得模型輸出（logits）
        #     logits = model(trigger_imgs)
        #     features = logits.mean(dim=0)  # 平均多張 trigger 圖片的輸出

        #     # 標準化
        #     features = torch.nn.functional.normalize(features, dim=0)

        # return features

    def train_detector(self, clean_models: list, wm_models: list, epochs: int = 100):
        #[TODO]
        """
        05/20 Update: Use extract_features to encode model information and assign label to clean model and watermark model
        , then train a detector on those features and label.
        """
        import torch.nn.functional as F
        from torch.utils.data import DataLoader, TensorDataset

        # 特徵與標籤收集
        features = []
        labels = []

        for model in clean_models:
            f = self.extract_features(model)
            features.append(f)
            labels.append(0)

        for model in wm_models:
            f = self.extract_features(model)
            features.append(f)
            labels.append(1)

        X = torch.stack(features)
        y = torch.tensor(labels, dtype=torch.long)

        input_dim = X.shape[1]
        self.detector = MLPDetector(input_dim).to(self.device)

        # 訓練分類器
        optimizer = torch.optim.Adam(self.detector.parameters(), lr=0.001)
        dataset = DataLoader(TensorDataset(X, y), batch_size=8, shuffle=True)

        self.detector.train()
        for epoch in range(epochs):
            for batch_x, batch_y in dataset:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)

                logits = self.detector(batch_x)
                loss = F.cross_entropy(logits, batch_y)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        return self.detector
