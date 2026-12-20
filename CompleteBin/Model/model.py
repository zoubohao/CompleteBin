

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from CompleteBin.Model.layers import (
    MLP,
    CompleteBinBaseModel,   # 用于 pretrain_model，保持不变
)
from CompleteBin.DataProcess.multik_features import use_multik
from CompleteBin.logger import get_logger

logger = get_logger()


class CompleteBinModel(nn.Module):

    def __init__(self,
                 kmer_dim,
                 whole_kmer_dim,
                 feature_dim,
                 num_bam_files,
                 split_parts_list: List,
                 dropout: float,
                 device: str,
                 n_views: int,
                 seq_length: int,
                 hidden_dim=512,
                 layers=4,
                 num_classes=15324,
                 use_pretrained: bool = True,
                 multik_tokens: int = 10) -> None:
        """kmer_dim       : token 宽度，原始 k-mer 组成（4-mer → 136 类）。
        whole_kmer_dim : coverage 分箱那一路用的宽度，同样是原始 k-mer 宽度。
        """
        super().__init__()
        self.device = device
        self.hidden_dim = hidden_dim
        self.n_views = n_views
        self.seq_length = seq_length
        self.kmer_dim = kmer_dim
        logger.info(f"--> Transformer Model hidden dim: {hidden_dim}, layers: {layers}, {5}, device: {device}. Fix")
        logger.info(f"--> Token width: {self.kmer_dim} (coverage stream {whole_kmer_dim}).")
        self.cov_mean_model = nn.Sequential(MLP(num_bam_files, 256, 512, p=dropout),
                                            nn.Linear(512, hidden_dim // 2, bias=False)).to(device)
        self.cov_mean_linear = nn.Linear(num_bam_files, hidden_dim // 2, bias=False)
        
        self.cov_std_model = nn.Sequential(MLP(num_bam_files, 256, 512, p=dropout),
                                           nn.Linear(512, hidden_dim // 2, bias=False)).to(device)
        self.cov_std_linear = nn.Linear(num_bam_files, hidden_dim // 2, bias=False)
        
        self.cov_tnf_model = nn.Sequential(MLP(num_bam_files * whole_kmer_dim, 2048, 1024, p=dropout),
                                           nn.Linear(1024, hidden_dim, bias=False)).to(device)
        
        self.pure_cov_encoder = nn.Sequential(
            MLP(num_bam_files * 2, 256, 512, p=dropout),
            nn.Linear(512, hidden_dim, bias=False),
        ).to(device)
        
        self.token_proj = nn.Linear(hidden_dim * 3, hidden_dim, bias=False)

        self.use_pretrained = use_pretrained
        if use_pretrained:
            self.pretrain_model = CompleteBinBaseModel(kmer_dim, num_classes, split_parts_list, dropout, False, hidden_dim, layers, True).to(device)
        else:
            self.pretrain_model = None
        # 冻结编码器和可训练编码器吃的是同一份 token（原始 4-mer 组成）。
        self.train_model = CompleteBinBaseModel(kmer_dim, None, split_parts_list, dropout, False, hidden_dim, layers, True).to(device)
        self.null_taxon_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        self.projector_simclr = nn.Linear(hidden_dim, feature_dim, bias=False).to(device)

        # 多 k 布局（段级组成 + 学习式合并 + 每层直连残差）所需的模块。
        # 必须放在原构造函数所有模块之后创建：这样原有参数的随机初始化序列不受影响，
        # 与早期用运行时补丁版本训练出的权重逐位一致。multik_tokens=9 表示原始 9-token 布局。
        self.multik_tokens = int(multik_tokens)
        if use_multik(self.multik_tokens):
            from CompleteBin.DataProcess.multik_features import K3_DIM, K5_DIM
            self.multik_W3 = nn.Linear(K3_DIM, hidden_dim, bias=False).to(device)
            self.multik_W5 = nn.Linear(K5_DIM, hidden_dim, bias=False).to(device)
            # 早期补丁版在这里还建了一个 3→768 的投影（GC/skew/长度用，后来不用了）。
            # 保留它的创建，是为了让随后 pool 的随机初始化与补丁版完全同序列。
            self.multik_W3d = nn.Linear(3, hidden_dim, bias=False).to(device)
            _pool = nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                  nn.SiLU(),
                                  nn.Linear(hidden_dim, 1, bias=False))
            nn.init.zeros_(_pool[-1].weight)   # 起点等于对所有 token 取平均
            self.multik_pool = _pool.to(device)
            self.multik_alpha = nn.Parameter(torch.ones(layers, device=device))
            # 早期补丁版在 pool 之后还建了这一个投影（曾用于辅助损失的槽位打分，现已不用）。
            # 保留它有两个作用：一是让随机数消耗与补丁版完全一致（进而训练轨迹逐位相同），
            # 二是让补丁版存下的检查点能以“零缺失键”加载进来。
            self.multik_slot_proj = nn.Linear(hidden_dim, feature_dim, bias=False).to(device)

    def train(self, mode: bool = True):
        """Keep the frozen pretrained encoder in eval mode.

        ``nn.Module.train`` recurses into submodules, so without this the
        pretrained model's attention dropout stays active during downstream
        training. That injects noise into the taxon token and into the
        same-genome mask derived from it.
        """
        super().train(mode)
        if self.pretrain_model is not None:
            self.pretrain_model.eval()
        return self

    def fix_param_in_pretrain_model(self):
        if self.pretrain_model is not None:
            logger.info("--> Fixed the weights of pretrain model.")
            i = 0
            for _, v in self.pretrain_model.named_parameters():
                v.requires_grad = False
                i += 1
            logger.info(f"--> Number of {i} parameters have been fixed.")

    def load_weight_for_model(self, pretrain_model_weight_path: str):
        """加载预训练权重。

        分类头现在是裸线性层（输入是主干原始向量，不做归一化），新旧 checkpoint
        会有对不上的键：
          · 旧 checkpoint 有 ``out_linear.logit_scale``，新模型没有
          · 更早的 checkpoint 有 ``out_norm.weight/bias``（LayerNorm 时代），
            新模型已经没有这层
        形状或名字对不上的键直接跳过（strict=False + 手动筛），
        transformer 主体照常加载；分类头那几层由后续训练学出来。

        另外 token 宽度可能不同：预训练流 136（原始 4-mer）、可训练流 128（白化），
        所以 ``token_proj.weight`` 也可能对不上，同样跳过。
        """
        loaded = torch.load(pretrain_model_weight_path, map_location=self.device)
        state_dict = loaded.get("model_state_dict", loaded) if isinstance(loaded, dict) else loaded

        def _compatible(model, sd):
            own = model.state_dict()
            kept, dropped = {}, []
            for k, v in sd.items():
                if k in own and tuple(own[k].shape) == tuple(v.shape):
                    kept[k] = v
                else:
                    dropped.append(k)
            return kept, dropped

        if self.pretrain_model is not None:
            kept, dropped = _compatible(self.pretrain_model, state_dict)
            self.pretrain_model.load_state_dict(kept, strict=False)
            logger.info(f"--> pretrain_model: loaded {len(kept)} tensors, "
                        f"reinitialised {len(dropped)} (shape/name mismatch): "
                        f"{dropped[:5]}")
        kept, dropped = _compatible(self.train_model, state_dict)
        self.train_model.load_state_dict(kept, strict=False)
        logger.info(f"--> train_model: loaded {len(kept)} tensors, "
                    f"reinitialised {len(dropped)}: {dropped[:5]}")
        logger.info(f"--> Loaded the pretrain weight.")

    # seq_rad_tokens_n_views: [b*n_views, 6, 136]  4-mer 组成向量（冻结编码器 + 可训练编码器共用）
    # mean_tokens shape: (5, 2) for 2 bam files
    # std_tokens shape: (5, 2)
    # whole bp_ cov_ tnf_array shape: (2, 136)

    @staticmethod
    def _rmsnorm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """只按均方根缩放的归一化，用来给每层残差提供一个稳定尺度的输入副本。"""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def _split_multik_extras(self, extras: torch.Tensor, num_bam: int):
        """把打平的段级特征拆回各段。

        布局：[整条 3-mer | 整条 5-mer | 三段 4-mer | 三段 3-mer
               | (14 个布局才有：三段 5-mer) | 三段覆盖度均值 | 三段覆盖度标准差]
        """
        from CompleteBin.DataProcess.multik_features import (K3_DIM, K4_DIM, K5_DIM,
                                                             N_SEG, use_seg5)
        n = extras.shape[0]
        i = 0
        comp3 = extras[:, i:i + K3_DIM]; i += K3_DIM
        comp5 = extras[:, i:i + K5_DIM]; i += K5_DIM
        c4 = extras[:, i:i + N_SEG * K4_DIM].view(n, N_SEG, K4_DIM); i += N_SEG * K4_DIM
        c3 = extras[:, i:i + N_SEG * K3_DIM].view(n, N_SEG, K3_DIM); i += N_SEG * K3_DIM
        c5 = None
        if use_seg5(self.multik_tokens):
            c5 = extras[:, i:i + N_SEG * K5_DIM].view(n, N_SEG, K5_DIM); i += N_SEG * K5_DIM
        mean = extras[:, i:i + N_SEG * num_bam].view(n, N_SEG, num_bam); i += N_SEG * num_bam
        std = extras[:, i:i + N_SEG * num_bam].view(n, N_SEG, num_bam)
        return comp3, comp5, c4, c3, c5, mean, std

    def _build_multik_tokens(self, extras, num_bam, train_tokens, cov_mean_fea_enc, cov_mean_linear,
                             cov_std_fea_enc, cov_std_linear, pure_cov_token, seq_taxon_enc):
        """拼出多 k 布局的 token。

        10 个：整条 k=4/3/5 + 三段 k=4 + 三段 k=3 + taxon；
        14 个：再加三段 k=5 和一个纯覆盖度 token。
        """
        comp3, comp5, seg_c4, seg_c3, seg_c5, seg_mean, seg_std = \
            self._split_multik_extras(extras, num_bam)
        whole_cov = [cov_mean_fea_enc[:, 0], cov_mean_linear[:, 0],
                     cov_std_fea_enc[:, 0], cov_std_linear[:, 0]]
        tk0 = self.token_proj(torch.cat([train_tokens[:, 0]] + whole_cov, dim=-1))
        tk1 = self.token_proj(torch.cat([self.multik_W3(comp3)] + whole_cov, dim=-1))
        tk2 = self.token_proj(torch.cat([self.multik_W5(comp5)] + whole_cov, dim=-1))
        seg_cov = [self.cov_mean_model(seg_mean), self.cov_mean_linear(seg_mean),
                   self.cov_std_model(seg_std), self.cov_std_linear(seg_std)]
        seg_parts = [
            self.token_proj(torch.cat([self.train_model.get_token_proj(seg_c4)] + seg_cov, dim=-1)),
            self.token_proj(torch.cat([self.multik_W3(seg_c3)] + seg_cov, dim=-1)),
        ]
        if seg_c5 is not None:
            seg_parts.append(self.token_proj(torch.cat([self.multik_W5(seg_c5)] + seg_cov, dim=-1)))
        parts = [tk0[:, None], tk1[:, None], tk2[:, None], torch.cat(seg_parts, dim=1)]
        if seg_c5 is not None:
            parts.append(pure_cov_token)
        parts.append(seq_taxon_enc)
        return torch.cat(parts, dim=1)

    def forward(self, seq_rad_tokens_n_views,
                mean_tokens_n_views, std_tokens_n_views, whole_bp_cov_tnf_inputs, n_views,
                extras=None):
        # get the seq taxon embedding from pretrain model (or learnable null token)
        if self.use_pretrained:
            with torch.no_grad():
                seq_taxon_enc = self.pretrain_model.encode(seq_rad_tokens_n_views)[:, None, :] # b, hidden_dim
        else:
            b_n_view = seq_rad_tokens_n_views.shape[0]
            seq_taxon_enc = self.null_taxon_token.expand(b_n_view, -1, -1)  # b, 1, hidden_dim

        cov_mean_fea_enc = self.cov_mean_model(mean_tokens_n_views)  # b, l, hidden_dim / 2
        cov_mean_linear = self.cov_mean_linear(mean_tokens_n_views)
        
        cov_std_fea_enc = self.cov_std_model(std_tokens_n_views)  # b, l, hidden_dim / 2
        cov_std_linear = self.cov_std_linear(std_tokens_n_views)

        global_mean_cov = mean_tokens_n_views[:, 0, :]   # (B, num_bam_files)
        global_std_cov = std_tokens_n_views[:, 0, :]      # (B, num_bam_files)
        global_cov = torch.cat([global_mean_cov, global_std_cov], dim=-1)
        pure_cov_token = self.pure_cov_encoder(global_cov)[:, None, :] # (B, num_bam_files * 2)

        # 可训练编码器和冻结编码器吃同一份 token（原始 k-mer 组成）。
        train_tokens = self.train_model.get_token_proj(seq_rad_tokens_n_views)  # b, l, hidden_dim
        g_kmer = train_tokens[:, 0: 1, :]

        seq_tokens_inputs = torch.cat([train_tokens,
                                       cov_mean_fea_enc, cov_mean_linear, 
                                       cov_std_fea_enc, cov_std_linear], dim=-1)  # b, l, hidden_dim * 3
        seq_tokens_inputs = self.token_proj(seq_tokens_inputs)

        if use_multik(self.multik_tokens) and extras is not None:
            seq_tokens_inputs = self._build_multik_tokens(
                extras, mean_tokens_n_views.shape[-1], train_tokens, cov_mean_fea_enc,
                cov_mean_linear, cov_std_fea_enc, cov_std_linear, pure_cov_token, seq_taxon_enc)
            b_n_view, _ = torch.flatten(whole_bp_cov_tnf_inputs, 1).shape
            bs = b_n_view // n_views
            h = seq_tokens_inputs + self.train_model.pos_embedding[:, 0: seq_tokens_inputs.shape[1]]
            h_init = h
            for li in range(len(self.train_model.transformer_model)):
                h = self.train_model.transformer_model[li](h, None) \
                    + self.multik_alpha[li] * self._rmsnorm(h_init)
            weight = torch.softmax(self.multik_pool(h).squeeze(-1), dim=-1)
            seq_fea_enc = (weight.unsqueeze(-1) * h).sum(dim=1)
            all_info_seq = F.normalize(self.projector_simclr(seq_fea_enc))
            return all_info_seq, bs, seq_taxon_enc.squeeze(1)

        whole_bp_cov_tnf_inputs = torch.flatten(whole_bp_cov_tnf_inputs, 1)

        # concanated these tokens
        seq_tokens_inputs = torch.cat([seq_tokens_inputs[:, 0: 1, :], pure_cov_token, g_kmer,
                                      seq_tokens_inputs[:, 1:, :], seq_taxon_enc], dim=1)  # b, l+1, hidden_dim
        b_n_view, _ = whole_bp_cov_tnf_inputs.shape
        bs = b_n_view // n_views

        # input to model
        seq_fea_enc = self.train_model.get_feature_of_tokens(seq_tokens_inputs)[:, 0, :]  # b, l, hidden_dim

        all_info_seq = F.normalize(self.projector_simclr(seq_fea_enc))  # b, c

        return all_info_seq, bs, seq_taxon_enc.squeeze(1)
