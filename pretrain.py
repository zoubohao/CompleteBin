import os
import argparse
import hashlib
import json

import torch
from torch.utils.data import DataLoader

from CompleteBin.logger import get_logger
from CompleteBin.Model.layers import CompleteBinBaseModel
from CompleteBin.Seqs.seq_utils import generate_feature_mapping_reverse
from CompleteBin.Trainer.dataset import (
    GenomeRoundBatchSampler,
    PretrainDataset,
    build_or_load_pretrain_manifest,
    collate_pretrain_train,
)
from CompleteBin.Trainer.trainer import PretrainTrainer
from CompleteBin.Trainer.warmup import CosineWarmupSchedule
from CompleteBin.Trainer.optimizer import SingleDeviceMuonWithAuxAdam
from CompleteBin.Trainer.pair_head import SameGenomePairHead


logger = get_logger()


def parse_args():
    parser = argparse.ArgumentParser(description="Genome-contrastive CompleteBin pretraining")
    parser.add_argument(
        "--genome-db",
        default="/mnt/ME5024_PA2/shared/groups/ZHANGLU/ref_genome_without_marine_and_plant",
    )
    parser.add_argument(
        "--output",
        default="pretrain_runs/ref_genome_cosine_supcon_layers4_scale100_normbackbone_seed2048",
    )
    parser.add_argument("--epochs", type=int, default=130)
    parser.add_argument("--layers", type=int, default=4)
    # 每步的基因组数同时决定两件事：SupCon 里有多少负样本（6 × 该值 条片段），
    # 以及分类头一步能拉正多少个类别。历史上为了把"每步拉正的类别数"从 64 提到
    # 1521（见 RUN_MEMO 2026-09-16 与 Analysis/pretrain_head_probe/FINDINGS.md），
    # 这个值曾是 1521；现在用 512。
    # 512 时的峰值显存：CE logits 512×15000 ≈ 31 MB，SupCon 矩阵 (6×512)² ≈ 38 MB。
    # 512 个基因组/步、40 轮 → 每轮 ceil(15000/512)=30 个 batch → 1200 步/epoch。
    parser.add_argument("--genomes-per-batch", type=int, default=1024)
    parser.add_argument("--train-expand-ratio", type=int, default=60)
    parser.add_argument(
        "--train-genomes", type=int, default=15000,
        help="训练用的参考基因组数量，其余全部作 test。分类类别数 = 这个值。"
             "设 0 表示退回按 --train-fraction 的比例划分。"
             "注意：给了 --test-genomes 时这一项被忽略。",
    )
    parser.add_argument(
        "--test-genomes", type=int, default=None,
        help="留几个基因组做测试集，其余**全部**拿去训练。给了这项就忽略 "
             "--train-genomes / --train-fraction。",
    )
    parser.add_argument(
        "--test-selection", default="far", choices=("far", "random"),
        help="怎么挑这 test-genomes 个基因组：far=用 4-mer 组成向量挑离其他基因组"
             "最远的（默认，见 CompleteBin/Trainer/far_test_selection.py）；"
             "random=随机抽。",
    )
    parser.add_argument(
        "--test-contigs-per-bin", type=int, default=40,
        help="测试集里每个基因组、每个长度档抽几条片段（5 档 × 该值 = 每个基因组的"
             "测试片段数）。测试集基因组少的时候要调大，否则同基因组配对的正例太少，"
             "Pair AUPRC / R@1 会被噪声主导。",
    )
    parser.add_argument(
        "--extra-classes", type=int, default=0,
        help="分类头比训练类别数多出来的**空类**个数。这些类永远不作为标签出现"
             "（训练标签仍然只有 0..训练基因组数-1），只是给 softmax 多留几个"
             "永远不会被拉正的出口。0 表示不加。",
    )
    parser.add_argument("--train-workers", type=int, default=64)
    # 评测（test 检索 1520 条 + Train-ref 15000×10=150000 条）里每条查询都要重新
    # 读一遍该基因组的 FASTA，属于 I/O 密集，worker 少了会让每轮评测拖到 5 分钟以上。
    parser.add_argument("--eval-workers", type=int, default=64)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-weight-load", default=None)
    parser.add_argument("--max-epochs-this-run", type=int, default=None)
    parser.add_argument(
        "--resume-backbone-lr", type=float, default=None,
        help="续跑时覆盖主干学习率（做 lr 扫描用）。配合 --model-weight-load；"
             "覆盖后会按剩余 epoch 数重开一条从该值降到 0 的余弦。",
    )
    parser.add_argument(
        "--resume-head-lr", type=float, default=None,
        help="续跑时覆盖分类头自己的 Muon 学习率（同上，用于头 lr 扫描）。",
    )
    parser.add_argument(
        "--classification-loss-weight", type=float, default=0.6,
        help="Weight of the cross-entropy taxon loss (default 0.6).",
    )
    parser.add_argument(
        "--contrastive-loss-weight", type=float, default=1.0,
        help="Weight of the SupCon loss (default 1.0, i.e. as heavy as the "
             "classification loss).",
    )
    parser.add_argument(
        "--head-lr", type=float, default=0.00625,
        help="分类头自己的 Muon 学习率（分类头单独一组）。Muon 的步长是谱范数量级，"
             "不能和主干共用 1e-4 这种 Adam 量级的 lr —— 实测共用时头的位移只有"
             "Adam 的约 1/1000。注意这个值是**基准**，预热阶段会乘 8：默认 0.00625"
             "意味着头在第 3 个 epoch 达到峰值 0.05（= 0.00625×8），之后余弦下降。"
             "实测头的 lr 超过 0.05 后，留出查询的 top-1 会往下掉，所以峰值压在 0.05。"
             "设 0 表示分类头并入主干的 Muon 组、共用主干 lr。",
    )
    parser.add_argument(
        "--pair-head-weight", type=float, default=0.1,
        help="Weight of the same-genome pair head (two contigs, same genome or "
             "not, over backbone embeddings). 0 disables it.",
    )
    parser.add_argument("--pair-head-pairs", type=int, default=4096,
                        help="Balanced pairs sampled per step for the pair head.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    count_kmer = 4
    dropout = 0.2
    lr = 1e-4
    lr_multiple = 8
    lr_warmup_epoch = 2
    train_epoch = args.epochs
    weight_decay = 1e-3
    split_parts_list = [1, 11]
    min_seq_length = 768
    max_seq_length = 50000
    genomes_per_batch = args.genomes_per_batch
    device = args.device
    model_save_folder = os.path.abspath(args.output)
    genome_db_folder_path = os.path.abspath(args.genome_db)
    model_weight_load = args.model_weight_load
    split_seed = 2048
    train_fraction = 0.90
    contrastive_temperature = 0.07
    classification_loss_weight = args.classification_loss_weight
    contrastive_loss_weight = args.contrastive_loss_weight
    head_lr = args.head_lr
    max_sampling_retries = 20
    os.makedirs(model_save_folder, exist_ok=True)

    manifest = build_or_load_pretrain_manifest(
        genome_db_folder_path,
        os.path.join(model_save_folder, "split_manifest.json"),
        train_fraction=train_fraction,
        split_seed=split_seed,
        train_count=args.train_genomes if args.train_genomes else None,
        test_count=args.test_genomes,
        test_selection=args.test_selection,
    )
    train_records = manifest["train"]
    test_records = manifest["test"]
    
    ## model trainer
    classes_num = len(train_records)
    extra_classes = max(0, int(args.extra_classes))
    head_classes = classes_num + extra_classes
    logger.info(
        f"--> Classifier head: {head_classes} outputs = {classes_num} 个训练类别"
        f" + {extra_classes} 个空类（空类不做标签，只当 softmax 的出口）。"
    )
    logger.info(
        f"--> Pretrain split: train_genomes={classes_num}, "
        f"test_genomes={len(test_records)}, split_seed={split_seed}, "
        f"test_selection={args.test_selection}."
    )
    if args.test_genomes:
        # --test-genomes 优先，--train-genomes / --train-fraction 都被忽略。
        # 明确打出来，免得日志里出现一个"没生效的入参"让人误判划分。
        logger.info(
            f"--> Split came from --test-genomes {args.test_genomes} "
            f"(test_selection={args.test_selection}); --train-genomes "
            f"{args.train_genomes} and --train-fraction {train_fraction} were ignored. "
            f"Effective train count = {len(train_records)}."
        )
    else:
        logger.info(
            f"--> Split came from --train-genomes {args.train_genomes} "
            f"(train_fraction={train_fraction}); effective train count = {len(train_records)}."
        )
    # 预训练只用**原始 4-mer**（136 维），不白化。
    # 白化器的基是在具体某批 contig 上拟合的，参考基因组和下游样本的基不同，
    # 预训练这边用白化没有意义。下游 binning 时：冻结的预训练编码器吃这 136 维，
    # 可训练的编码器另外吃白化后的 128 维（见 CompleteBin/Model/model.py）。
    _, count_nr_feature_rev = generate_feature_mapping_reverse(count_kmer)
    model = CompleteBinBaseModel(
        count_nr_feature_rev, head_classes, split_parts_list, dropout, False,
        hidden_dim=768, layers=args.layers, projection_dim=256).to(device)
    # 分类头是裸线性层（logits = W·x，输入是主干原始向量，不做任何归一化）；
    # 投影头那条路才做 L2 归一化，只看向量方向。见 layers.py 的 classify()。
    #
    # 分类头走 Muon（和上游 CompleteBin 一致：`[p for p in model.parameters()
    # if p.ndim >= 2]` 全部交给 Muon），但**必须给它单独一组、单独的学习率**：
    # Muon 的步长是"谱范数"量级（更新先做 Newton–Schulz 正交化，再乘
    # max(1, out/in)^0.5），和 Adam 的"逐元素 ≈ lr"完全不是一个尺度。
    # 实测：同样是 lr=1e-4、同样是稀疏梯度，(15000×768) 的分类头 20 步累计位移
    # Muon 只有 Adam 的约 1/1000 —— 共用 1e-4 会让分类头几乎学不动。
    # Muon 的常规学习率是 0.02 量级（见 Trainer/optimizer.py 里 Muon 的默认值）。
    # 位置向量是 ndim==3 的输入嵌入表，留在 Adam（Muon 的文档只覆盖二维隐层矩阵）。
    head_weight = model.out_linear.weight
    pos_embedding_params = [model.pos_embedding]
    muon_excluded_ids = {id(parameter) for parameter in pos_embedding_params}
    head_has_own_muon_group = head_lr > 0
    if head_has_own_muon_group:
        muon_excluded_ids.add(id(head_weight))
    hidden_matrix_params = [
        p for p in model.parameters()
        if p.ndim >= 2 and id(p) not in muon_excluded_ids
    ]
    scalar_params = [p for p in model.parameters() if p.ndim < 2 and id(p) not in muon_excluded_ids]

    # 主干共用一条学习率曲线：二维及以上矩阵走 Muon，标量/位置向量走 Adam，
    # 配对头稍后追加到 Adam 组。
    adam_groups = [
        dict(params=scalar_params, lr=lr, weight_decay=weight_decay),
        dict(params=pos_embedding_params, lr=lr, weight_decay=weight_decay),
    ]
    logger.info(
        f"--> Backbone optimiser: lr={lr}, weight_decay={weight_decay} "
        f"(Muon for 2-D+ matrices, Adam for the rest)."
    )
    if head_has_own_muon_group:
        logger.info(
            f"--> Classifier head: own Muon group, lr={head_lr} "
            f"(Muon-scale lr; weight_decay={weight_decay})."
        )
    # Same-genome pair head: trained during the joint phase, same lr as the backbone.
    pair_head = None
    if args.pair_head_weight > 0:
        pair_head = SameGenomePairHead(dim=768, hidden=512, dropout=0.1).to(device)
        adam_groups.append(
            dict(params=list(pair_head.parameters()), lr=lr,
                 weight_decay=weight_decay)
        )
        logger.info(
            f"--> Same-genome pair head enabled: weight={args.pair_head_weight}, "
            f"lr={lr} (shared with the backbone), {args.pair_head_pairs} pairs/step."
        )
    logger.info(
        f"--> Loss weights: classification={classification_loss_weight}, "
        f"SupCon={contrastive_loss_weight}, "
        f"pair={args.pair_head_weight}"
        f"{'' if pair_head is not None else ' (pair head off)'}."
    )
    adam_groups = [dict(**g, betas=(0.8, 0.95), eps=1e-10, use_muon=False) for g in adam_groups]
    muon_group = dict(params=hidden_matrix_params, lr=lr, momentum=0.95,
                      weight_decay=weight_decay, use_muon=True)
    param_groups = [*adam_groups, muon_group]
    if head_has_own_muon_group:
        # 分类头单独一组：同样是 Muon，但用 Muon 量级的学习率
        param_groups.append(dict(params=[head_weight], lr=head_lr, momentum=0.95,
                                 weight_decay=weight_decay, use_muon=True))
    
    optimizer = SingleDeviceMuonWithAuxAdam(param_groups)
    
    # 学习率曲线：warmup + 余弦退火，lr 只由 (总 epoch 数, 第几个 epoch) 决定，
    # 续跑时按已完成的 epoch 数重建同一条曲线，不存在"冻结"这个失败模式。
    lr_schedule = CosineWarmupSchedule(
        optimizer,
        total_epochs=train_epoch,
        warmup_epochs=lr_warmup_epoch,
        warmup_scale=lr_multiple,
        completed_epochs=0,
    )
    preview = [f"epoch1={[round(base * lr_schedule.factor(0), 8) for base in lr_schedule.base_lrs]}",
               f"epoch2={[round(base * lr_schedule.factor(1), 8) for base in lr_schedule.base_lrs]}",
               f"epoch{train_epoch}={[round(base * lr_schedule.factor(train_epoch - 1), 8) for base in lr_schedule.base_lrs]}"]
    logger.info(
        f"--> LR schedule: linear warmup over {lr_warmup_epoch} epoch(s) to "
        f"{lr_multiple}× base, then cosine down to 0 at epoch {train_epoch}. "
        f"base_lrs={lr_schedule.base_lrs}; " + ", ".join(preview)
    )
    training_set = PretrainDataset(
        train_records, count_kmer, split_parts_list, "train",
        min_seq_length, max_seq_length, expand_ratio=args.train_expand_ratio,
        fixed_seed=split_seed, max_sampling_retries=max_sampling_retries)
    training_batch_sampler = GenomeRoundBatchSampler(
        num_genomes=len(train_records),
        rounds=args.train_expand_ratio,
        batch_size=genomes_per_batch,
        seed=split_seed,
    )
    training_loader = DataLoader(
        training_set,
        batch_sampler=training_batch_sampler,
        num_workers=args.train_workers,
        pin_memory=True,
        collate_fn=collate_pretrain_train,
    )

    test_set = PretrainDataset(
        test_records, count_kmer, split_parts_list, "test",
        min_seq_length, max_seq_length, fixed_seed=split_seed,
        max_sampling_retries=max_sampling_retries,
        test_contigs_per_bin=args.test_contigs_per_bin)
    logger.info(
        f"--> Test set: {len(test_records)} genomes × {len(test_set.length_bins)} "
        f"length bins × {test_set.test_contigs_per_bin} contigs = "
        f"{len(test_set)} eval contigs."
    )
    test_loader = DataLoader(
        test_set, batch_size=256, shuffle=False, num_workers=args.eval_workers,
        pin_memory=True, drop_last=False)

    train_reference_set = PretrainDataset(
        train_records, count_kmer, split_parts_list, "train_eval",
        min_seq_length, max_seq_length, fixed_seed=split_seed,
        max_sampling_retries=max_sampling_retries)
    train_reference_loader = DataLoader(
        train_reference_set, batch_size=256, shuffle=False,
        num_workers=args.eval_workers, pin_memory=True, drop_last=False)

    trainer = PretrainTrainer(model, optimizer, lr_schedule, device, train_epoch,
                              model_save_folder, genomes_per_batch,
                              log_every_n_steps=16,
                              contrastive_temperature=contrastive_temperature,
                              contrastive_loss_weight=contrastive_loss_weight,
                              classification_loss_weight=classification_loss_weight,
                              train_genome_names=[record["genome_name"] for record in train_records],
                              pair_head=pair_head,
                              pair_head_weight=args.pair_head_weight,
                              pair_head_pairs=args.pair_head_pairs,
                              checkpoint_metadata={
                                  "manifest_sha256": hashlib.sha256(
                                      json.dumps(manifest, sort_keys=True).encode("utf-8")
                                  ).hexdigest(),
                                  "genome_db_folder_path": genome_db_folder_path,
                                  "split_seed": split_seed,
                                  "train_fraction": train_fraction,
                                  "train_genomes": classes_num,
                                  "extra_classes": extra_classes,
                                  "head_classes": head_classes,
                                  "test_genomes": len(test_records),
                                  "test_selection": args.test_selection,
                                  "test_contigs_per_bin": args.test_contigs_per_bin,
                                  # 学习率曲线的规格（纯数字）。续跑时按它 + 已完成的
                                  # epoch 数重建同一条曲线，不再 pickle 调度器对象。
                                  "schedule": lr_schedule.spec(),
                                  "projection_dim": 256,
                                  "layers": args.layers,
                                  "contrastive_temperature": contrastive_temperature,
                                  "contrastive_loss_weight": contrastive_loss_weight,
                                  "classification_loss_weight": classification_loss_weight,
                                  "selection_formula": "0.3*short_macro_recall_at_1 "
                                                       "+ 0.7*train_ref_top1",
                                  "genomes_per_batch": genomes_per_batch,
                                  "pair_head_weight": args.pair_head_weight,
                                  "classifier_head": "Linear on the raw backbone "
                                                     "embedding (no LayerNorm, no "
                                                     "cosine, no logit scale)",
                                  "projector_input": "L2-normalized backbone embedding "
                                                     "(independent copy; the classifier "
                                                     "still sees the raw vector)",
                                  "heads_share_backbone_optimiser": True,
                                  "heads_lr": lr,
                                  "heads_weight_decay": weight_decay,
                                  "encode_returns_l2_normalized_backbone": False,
                              })
    trainer.train(
        training_loader, test_loader, train_reference_loader,
        model_weight_path=model_weight_load,
        max_epochs_this_run=args.max_epochs_this_run,
        resume_backbone_lr=args.resume_backbone_lr,
        resume_head_lr=args.resume_head_lr,
    )
