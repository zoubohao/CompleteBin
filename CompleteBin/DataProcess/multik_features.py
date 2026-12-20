"""多 k 段级特征：给每个视图提供整条与分段的多 k-mer 组成。

``multik_tokens`` 取 9/10/14：9 是原始 9-token 布局，不使用本模块的附加特征。
10/14 两种布局如下：

    10 个（默认）：整条 k=4/3/5 三个 + 三段各自的 k=4/3 六个 + taxon；
    14 个：额外再加三段各自的 k=5 三个，以及一个纯覆盖度 token。

每个视图的附加特征打平成一条 float32 向量：

    10 个布局：
        [整条 3-mer(32) | 整条 5-mer(512) | 三段 4-mer(3*136) | 三段 3-mer(3*32)
         | 三段覆盖度均值(3*B) | 三段覆盖度标准差(3*B)]
    14 个布局：在上面基础上多出三段 5-mer(3*512)，位置在三段 3-mer 之后。

三段由 ``split_seq_with_overlap(seq, 3, min_len)`` 切分：段长为整条的一半，相邻起点
相隔四分之一，即固定 50% 重叠；段长不足 1500 bp 时按该下限截断。
"""
from __future__ import annotations

import numpy as np

from CompleteBin.DataProcess.data_utils import (get_normlized_count_vec_of_seq_fast,
                                                split_seq_with_overlap)
from CompleteBin.Seqs.seq_utils import generate_feature_mapping_reverse

K3_DICT, K3_DIM = generate_feature_mapping_reverse(3)
K4_DICT, K4_DIM = generate_feature_mapping_reverse(4)
K5_DICT, K5_DIM = generate_feature_mapping_reverse(5)
N_SEG = 3


def use_multik(multik_tokens: int) -> bool:
    """9 个 token 走原始路径；10/14 才启用多 token 布局。"""
    return int(multik_tokens) >= 10


def use_seg5(multik_tokens: int) -> bool:
    """14 个布局才计算段级 5-mer；10 个布局不算，省时间。"""
    return int(multik_tokens) >= 14


def extras_dim(multik_tokens: int, num_bam: int) -> int:
    if not use_multik(multik_tokens):
        return 0
    dim = K3_DIM + K5_DIM + N_SEG * (K4_DIM + K3_DIM) + N_SEG * num_bam * 2
    if use_seg5(multik_tokens):
        dim += N_SEG * K5_DIM
    return dim


def _kmer_vec(seq: str, kdict, dim: int, k: int) -> np.ndarray:
    if len(seq) < k + 1:
        return np.zeros(dim, dtype=np.float32)
    vec, _ = get_normlized_count_vec_of_seq_fast(seq, kdict, dim, k, None, False)
    return np.asarray(vec, dtype=np.float32)


def view_extras(seq: str, cov: np.ndarray, min_len: int, num_bam: int,
                multik_tokens: int = 10) -> np.ndarray:
    """算一个视图（整条 contig 或随机子片段）的附加特征。

    Args:
        seq: 该视图的序列。
        cov: 与 seq 对齐的逐碱基覆盖度，形状 ``[num_bam, len(seq)]``。
        min_len: 流程使用的最短 contig 长度，决定三段切分。
        num_bam: BAM 文件数。
        multik_tokens: 10 或 14，决定是否计算段级 5-mer；9 不调用本函数。
    """
    comp3 = _kmer_vec(seq, K3_DICT, K3_DIM, 3)
    comp5 = _kmer_vec(seq, K5_DICT, K5_DIM, 5)

    wins = split_seq_with_overlap(seq, N_SEG, min_len)
    with_seg5 = use_seg5(multik_tokens)
    seg_c4 = np.zeros((N_SEG, K4_DIM), dtype=np.float32)
    seg_c3 = np.zeros((N_SEG, K3_DIM), dtype=np.float32)
    seg_c5 = np.zeros((N_SEG, K5_DIM), dtype=np.float32) if with_seg5 else None
    seg_mean = np.zeros((N_SEG, num_bam), dtype=np.float32)
    seg_std = np.zeros((N_SEG, num_bam), dtype=np.float32)
    for w, (sub, start, end) in enumerate(wins[:N_SEG]):
        seg_c4[w] = _kmer_vec(sub, K4_DICT, K4_DIM, 4)
        seg_c3[w] = _kmer_vec(sub, K3_DICT, K3_DIM, 3)
        if with_seg5:
            seg_c5[w] = _kmer_vec(sub, K5_DICT, K5_DIM, 5)
        if cov is not None and len(cov) and cov.shape[1] > 0:
            c = cov[:, start:end]
            if c.shape[1] >= 2:
                seg_mean[w] = c.mean(axis=1)
                seg_std[w] = c.std(axis=1)

    parts = [comp3, comp5, seg_c4.reshape(-1), seg_c3.reshape(-1)]
    if with_seg5:
        parts.append(seg_c5.reshape(-1))
    parts += [seg_mean.reshape(-1), seg_std.reshape(-1)]
    return np.concatenate(parts).astype(np.float32)
