import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.manifold import TSNE  # 导入 t-SNE
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
from tqdm import tqdm
import copy

warnings.filterwarnings('ignore')

# 确保安装并导入 Performer
try:
    from performer_pytorch import Performer
except ImportError:
    import subprocess

    subprocess.check_call(["pip", "install", "performer-pytorch"])
    from performer_pytorch import Performer


# ==========================================
# 1. 损失函数定义 (加入辅助分类损失)
# ==========================================
class GeneticAwareLoss(nn.Module):
    def __init__(self, pred_weight=1.5, recon_weight=1.0, aux_weight=0.5):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss()
        self.m_weight = pred_weight  # 表型预测权重
        self.r_weight = recon_weight  # 重建损失权重
        self.a_weight = aux_weight  # 辅助分类权重

    def forward(self, x_recon, x, y_pred, y, mu, logvar, aux_logits=None, aux_targets=None):
        mse_l = self.mse(y_pred, y)
        rec_l = self.mse(x_recon, x)
        kl_l = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

        aux_l = torch.tensor(0.0).to(x.device)
        if aux_logits is not None and aux_targets is not None:
            aux_l = self.ce(aux_logits, aux_targets.long())

        total = (self.m_weight * mse_l) + (self.r_weight * rec_l) + (0.01 * kl_l) + (self.a_weight * aux_l)
        return total, rec_l, mse_l, aux_l


# ==========================================
# 2. 模型架构
# ==========================================
class AdaptiveChunkedSNP_Performer(nn.Module):
    def __init__(self, snp_dim, target_chunk_size=256, performer_dim=128, dropout=0.3):
        super().__init__()
        remainder = snp_dim % target_chunk_size
        self.pad_n = target_chunk_size - remainder if remainder > 0 else 0
        self.num_chunks = (snp_dim + self.pad_n) // target_chunk_size
        self.chunk_size = target_chunk_size

        self.padding_layer = nn.ZeroPad1d((0, self.pad_n)) if self.pad_n > 0 else None
        self.chunk_norm = nn.LayerNorm(self.chunk_size)

        self.performer = Performer(
            dim=self.chunk_size, depth=2, heads=4, dim_head=32,
            ff_dropout=dropout, attn_dropout=dropout, causal=False
        )
        self.output_projection = nn.Linear(self.chunk_size * 2, performer_dim)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        if self.padding_layer:
            x = self.padding_layer(x.unsqueeze(1)).squeeze(1)
        x = x.view(x.size(0), self.num_chunks, self.chunk_size)
        x = self.performer(self.chunk_norm(x))
        x_t = x.transpose(1, 2)
        pooled = torch.cat([self.avg_pool(x_t).squeeze(-1), self.max_pool(x_t).squeeze(-1)], dim=1)
        return self.output_projection(pooled)


class AdaptiveChunkedSNP_Performer_Decoder(nn.Module):
    def __init__(self, latent_dim, snp_dim, target_chunk_size=256, performer_dim=128, dropout=0.3):
        super().__init__()
        self.snp_dim = snp_dim
        remainder = snp_dim % target_chunk_size
        self.pad_n = target_chunk_size - remainder if remainder > 0 else 0
        self.num_chunks = (snp_dim + self.pad_n) // target_chunk_size
        self.chunk_size = target_chunk_size

        self.latent_proj = nn.Sequential(
            nn.Linear(latent_dim, performer_dim),
            nn.BatchNorm1d(performer_dim),
            nn.GELU()
        )
        self.to_seq = nn.Sequential(
            nn.Linear(performer_dim, self.num_chunks * self.chunk_size),
            nn.BatchNorm1d(self.num_chunks * self.chunk_size),
            nn.GELU()
        )
        self.performer = Performer(
            dim=self.chunk_size, depth=2, heads=4, dim_head=32,
            ff_dropout=dropout, attn_dropout=dropout, causal=False
        )
        self.final_head = nn.Linear(self.chunk_size, self.chunk_size)
        self.aux_classifier = nn.Linear(self.chunk_size, self.chunk_size * 3)

    def forward(self, z, sample_indices=None):
        batch_size = z.size(0)
        h = self.latent_proj(z)
        h_seq = self.to_seq(h).view(batch_size, self.num_chunks, self.chunk_size)
        h_decoded = self.performer(h_seq)

        x_flat = self.final_head(h_decoded).view(batch_size, -1)
        x_recon = x_flat[:, :self.snp_dim]

        aux_logits = None
        if sample_indices is not None:
            raw_aux = self.aux_classifier(h_decoded).view(batch_size, -1, 3)
            aux_logits = raw_aux[:, sample_indices, :].reshape(-1, 3)

        return x_recon, aux_logits


class EnhancedGeneticModel(nn.Module):
    def __init__(self, snp_dim, chunk_size=256, latent_dim=128, performer_dim=256, dropout=0.4,
                 adaptive_weighting=False, learnable_position=False,
                 weight_hidden=64, weight_temperature=1.0):
        super().__init__()
        self.snp_performer = AdaptiveChunkedSNP_Performer(
            snp_dim, chunk_size=chunk_size, performer_dim=performer_dim, dropout=dropout,
            adaptive_weighting=adaptive_weighting,
            learnable_position=learnable_position,
            weight_hidden=weight_hidden, weight_temperature=weight_temperature
        )
        # EXACT layer widths and GELU placements from perfVAE0530.py.
        self.linear_shortcut = nn.Sequential(
            nn.Linear(snp_dim, 4096), nn.BatchNorm1d(4096), nn.GELU(),
            nn.Linear(4096, 1024), nn.BatchNorm1d(1024), nn.GELU(),
            nn.Linear(1024, 256), nn.BatchNorm1d(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, 64)
        )
        self.fc_mu = nn.Linear(performer_dim + 64, latent_dim)
        self.fc_logvar = nn.Linear(performer_dim + 64, latent_dim)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.BatchNorm1d(64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1)
        )
        self.decoder = AdaptiveChunkedSNP_Performer_Decoder(
            latent_dim, snp_dim, chunk_size=chunk_size,
            performer_dim=performer_dim, dropout=dropout
        )

    def reparameterize(self, mu, logvar):
        if self.training:
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return mu

    def forward(self, x, sample_indices=None):
        h_performer = self.snp_performer(x)
        h_shortcut = self.linear_shortcut(x)
        h = torch.cat([h_performer, h_shortcut], dim=1)
        mu, logvar = self.fc_mu(h), self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        y_pred = self.predictor(z)
        x_recon, aux_logits = self.decoder(z, sample_indices)
        return x_recon, y_pred, mu, logvar, aux_logits


# ==========================================
# 3. 训练器与可视化辅助函数
# ==========================================
class GeneticAwareTrainer:
    def __init__(self, model, device, snp_dim):
        self.model = model.to(device)
        self.device = device
        self.snp_dim = snp_dim
        self.loss_fn = GeneticAwareLoss(pred_weight=1.5, recon_weight=1.0, aux_weight=0)

    def train_step(self, loader, optimizer, scheduler=None):
        self.model.train()
        total_loss = 0
        for bx, by in loader:
            bx, by = bx.to(self.device), by.to(self.device)
            sample_indices = torch.randperm(self.snp_dim)[:100].to(self.device)
            aux_targets = torch.round((bx[:, sample_indices] + 1)).long()
            aux_targets = torch.clamp(aux_targets, 0, 2).reshape(-1)

            optimizer.zero_grad()
            xr, yp, mu, lv, aux_logits = self.model(bx, sample_indices)
            loss, _, _, _ = self.loss_fn(xr, bx, yp, by, mu, lv, aux_logits, aux_targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            if scheduler: scheduler.step()
            total_loss += loss.item()
        return total_loss / len(loader)

    @torch.no_grad()
    def evaluate(self, loader, scaler_y):
        self.model.eval()
        total_loss = 0
        preds, trues = [], []
        for bx, by in loader:
            bx, by = bx.to(self.device), by.to(self.device)
            xr, yp, mu, lv, _ = self.model(bx)
            loss, _, _, _ = self.loss_fn(xr, bx, yp, by, mu, lv)
            total_loss += loss.item()
            preds.append(yp.cpu().numpy())
            trues.append(by.cpu().numpy())
        y_p = scaler_y.inverse_transform(np.concatenate(preds)).flatten()
        y_t = scaler_y.inverse_transform(np.concatenate(trues)).flatten()
        avg_loss = total_loss / len(loader)
        if np.std(y_p) < 1e-6: return avg_loss, 0.0, -1.0, 0.0
        r, _ = stats.pearsonr(y_t, y_p)
        return avg_loss, r, r2_score(y_t, y_p), r ** 2

    @torch.no_grad()
    def extract_latent_vectors(self, data_loader):
        """核心：提取所有样本在潜在空间中的 mu 向量"""
        self.model.eval()
        all_mu = []
        for bx, _ in data_loader:
            _, _, mu, _, _ = self.model(bx.to(self.device))
            all_mu.append(mu.cpu().numpy())
        return np.concatenate(all_mu, axis=0)


def visualize_tsne(latent_vectors, labels, save_path="tsne_visualization.png", title="t-SNE Latent Space"):
    """执行 t-SNE 降维并绘图"""
    print(">>> 正在执行 t-SNE 降维计算...")
    tsne = TSNE(n_components=2, perplexity=15, n_iter=2000, random_state=42)
    tsne_results = tsne.fit_transform(latent_vectors)

    plt.figure(figsize=(10, 8))
    # 假设标签是表型数值或子群体 ID，使用渐变色或离散色
    if isinstance(labels[0], (int, float, np.float32)):
        scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=labels, cmap='viridis', alpha=0.7)
        plt.colorbar(scatter, label='Phenotype Value')
    else:
        sns.scatterplot(x=tsne_results[:, 0], y=tsne_results[:, 1], hue=labels, palette='tab10', alpha=0.8)

    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig(save_path, dpi=300)
    print(f"✅ 可视化图表已保存至: {save_path}")
    plt.show()


# ==========================================
# 4. 数据处理类
# ==========================================
class GeneticDataProcessor:
    def __init__(self, genotype_file, phenotype_file):
        self.genotype_file = genotype_file
        self.phenotype_file = phenotype_file
        self.imputer = SimpleImputer(strategy='most_frequent')

    def load_raw_data(self):
        print(f"正在载入数据...")
        if self.genotype_file.endswith('.pkl'):
            X = pd.read_pickle(self.genotype_file).values
        else:
            X = pd.read_csv(self.genotype_file, sep=None, engine='python').iloc[:, 1:].values

        # 读取表型及可能的群体标签
        y_df = pd.read_csv(self.phenotype_file, sep='\s+', header=None) if self.phenotype_file.endswith(
            '.txt') else pd.read_csv(self.phenotype_file)
        y = y_df.iloc[:, 0].values.reshape(-1, 1)  # 默认取第一列为表型

        # 如果文件有第二列，假设它是 Sub-population 标签用于染色
        labels = y_df.iloc[:, 1].values if y_df.shape[1] > 1 else y.flatten()

        min_samples = min(X.shape[0], y.shape[0])
        return X[:min_samples].astype(np.float32), y[:min_samples].astype(np.float32), labels[:min_samples]


# ==========================================
# 5. 主运行程序：整合预测与可视化
# ==========================================
def run_experiment_with_viz(geno_path, pheno_path):
    processor = GeneticDataProcessor(geno_path, pheno_path)
    X_raw, y_raw, group_labels = processor.load_raw_data()
    X_all = processor.imputer.fit_transform(X_raw)
    snp_dim = X_all.shape[1]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 为了演示可视化，我们只运行第一折，或在交叉验证结束后使用模型
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    train_idx, test_idx = next(kf.split(X_all))

    # 标准化
    scaler_X = MinMaxScaler(feature_range=(-1, 1))
    scaler_y = StandardScaler()
    X_tr = scaler_X.fit_transform(X_all[train_idx])
    y_tr = scaler_y.fit_transform(y_raw[train_idx])

    train_ds = TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr))
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    # 1. 训练模型
    print(">>> 正在训练 PerfVAE 以学习潜在表征...")
    model = EnhancedGeneticModel(snp_dim=snp_dim, dropout=0.4).to(device)
    trainer = GeneticAwareTrainer(model, device, snp_dim)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=5e-4, steps_per_epoch=len(train_loader), epochs=100)

    for epoch in tqdm(range(100), desc="Training"):
        trainer.train_step(train_loader, optimizer, scheduler)

    # 2. 提取全量数据的潜在空间向量
    print(">>> 正在提取潜在空间特征...")
    full_X_scaled = scaler_X.transform(X_all)
    full_loader = DataLoader(TensorDataset(torch.FloatTensor(full_X_scaled), torch.zeros(X_all.shape[0])),
                             batch_size=64, shuffle=False)
    latent_mu = trainer.extract_latent_vectors(full_loader)

    # 3. 执行 t-SNE 可视化
    visualize_tsne(latent_mu, group_labels, title=f"Genetic Structure Mapping in Latent Space")


if __name__ == "__main__":
    # 配置路径：如果 phenotype_file 有两列（表型，群体），颜色会按群体显示
    GENO = r'wheat599_X.pkl'
    PHENO = r'wheat4_env4.txt'

    if os.path.exists(GENO) and os.path.exists(PHENO):
        run_experiment_with_viz(GENO, PHENO)
    else:
        print("错误：无法找到数据文件。")