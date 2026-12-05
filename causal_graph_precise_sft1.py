"""
基于因果图的精准微调 (Causal Graph-based Precise Fine-tuning)

从 create_actvs.py 生成的因果图中提取有因果边的注意力头和MLP，
然后进行精准微调。

使用方法：
1. 先运行 create_actvs.py 生成因果图
2. 运行本脚本提取需要微调的头和MLP
3. 使用提取的配置进行精准微调

作者：基于 precise-sft 框架改编
"""

import os
import sys
import pickle
import argparse
import numpy as np
import torch
import logging
from typing import Dict, Set, List, Tuple
from dataclasses import dataclass, field

# 添加路径以导入 precise-sft 模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'precise-sft'))

from transformers import (
    HfArgumentParser,
    TrainingArguments,
    set_seed,
)

logger = logging.getLogger(__name__)


# ============================================================================
# 第一部分：从因果图提取需要微调的头和MLP
# ============================================================================

def load_causal_graph(graph_path: str, vars_path: str) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    加载因果图和变量信息

    Args:
        graph_path: 因果图邻接矩阵路径 (causal_graph_mistral_heads_mlp.npy)
        vars_path: 变量列表路径 (causal_variables_mistral_heads_mlp.txt)

    Returns:
        causal_graph: 邻接矩阵 [n_vars, n_vars]
        var_names: 变量名列表 ['L0_H0', 'L0_H1', ..., 'L0_MLP', ...]
        var_layers: 变量所在层列表
    """
    # 加载邻接矩阵
    causal_graph = np.load(graph_path)

    # 加载变量信息
    var_names = []
    var_layers = []
    with open(vars_path, 'r', encoding='utf8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) >= 3:
                idx = int(parts[0])
                name = parts[1]
                layer_str = parts[2]  # 'layer=20'
                layer = int(layer_str.split('=')[1])
                var_names.append(name)
                var_layers.append(layer)

    print(f"Loaded causal graph: {causal_graph.shape}")
    print(f"Number of variables: {len(var_names)}")
    print(f"Layers: {min(var_layers)} - {max(var_layers)}")

    return causal_graph, var_names, var_layers


def extract_heads_from_causal_graph(
    causal_graph: np.ndarray,
    var_names: List[str],
    var_layers: List[int],
    min_degree: int = 1
) -> Dict[int, Set]:
    """
    从因果图中提取有因果边的注意力头和MLP

    Args:
        causal_graph: 邻接矩阵 [n_vars, n_vars]
        var_names: 变量名列表
        var_layers: 变量所在层列表
        min_degree: 最小度数阈值，度数 >= min_degree 的变量才被选中

    Returns:
        all_heads: 字典 {layer_id: set(head_ids or None for MLP)}
                  例如 {20: {0, 1, 5, None}, 21: {2, 3}}
                  None 表示该层的MLP需要更新
    """
    n_vars = len(var_names)

    # 计算每个变量的度数（入度 + 出度）
    in_degree = causal_graph.sum(axis=0)  # 入度
    out_degree = causal_graph.sum(axis=1)  # 出度
    total_degree = in_degree + out_degree

    print("\n" + "="*80)
    print("Extracting heads and MLPs from causal graph")
    print("="*80)

    print(f"\nDegree statistics:")
    print(f"  Min degree: {total_degree.min()}")
    print(f"  Max degree: {total_degree.max()}")
    print(f"  Mean degree: {total_degree.mean():.2f}")
    print(f"  Median degree: {np.median(total_degree):.2f}")

    # 提取有因果边的变量
    all_heads = {}

    for idx, (name, layer, degree) in enumerate(zip(var_names, var_layers, total_degree)):
        if degree >= min_degree:
            if name.endswith('MLP'):
                # MLP用None表示
                cur_set = all_heads.get(layer, set())
                cur_set.add(None)
                all_heads[layer] = cur_set
            else:
                # 注意力头：从名字中提取head_id
                # 格式：L{layer}_H{head}
                try:
                    head_str = name.split('_H')[1]
                    head_id = int(head_str)
                    cur_set = all_heads.get(layer, set())
                    cur_set.add(head_id)
                    all_heads[layer] = cur_set
                except Exception as e:
                    print(f"Warning: Failed to parse head_id from {name}: {e}")
                    continue

    # 统计信息
    print(f"\nExtracted components (min_degree >= {min_degree}):")
    total_heads = 0
    total_mlps = 0

    for layer_id in sorted(all_heads.keys()):
        heads = all_heads[layer_id]
        has_mlp = None in heads
        num_heads = len(heads) - (1 if has_mlp else 0)

        total_heads += num_heads
        if has_mlp:
            total_mlps += 1

        mlp_str = " + MLP" if has_mlp else ""
        print(f"  Layer {layer_id}: {num_heads} heads{mlp_str}")

    print(f"\nTotal:")
    print(f"  Layers with updates: {len(all_heads)}")
    print(f"  Total attention heads: {total_heads}")
    print(f"  Total MLPs: {total_mlps}")
    print(f"  Total components: {total_heads + total_mlps}")

    return all_heads


def save_heads_for_precise_sft(all_heads: Dict[int, Set], save_path: str):
    """
    保存提取的头信息为pickle文件，供精准微调使用

    Args:
        all_heads: 字典 {layer_id: set(head_ids or None)}
        save_path: 保存路径
    """
    with open(save_path, 'wb') as f:
        pickle.dump(all_heads, f)

    print(f"\n✓ Saved heads configuration to: {save_path}")

    # 验证保存
    with open(save_path, 'rb') as f:
        loaded_heads = pickle.load(f)

    assert loaded_heads == all_heads, "Verification failed!"
    print("✓ Verification passed!")


# ============================================================================
# 第二部分：Mistral模型的精准微调Hook注册
# ============================================================================

def register_hooks_for_precise_sft_mistral(
    model,
    precise_level: int = 4,
    heads_update_path: str = None,
    rescale: bool = False
):
    """
    为Mistral模型注册精准微调的Hook

    Args:
        model: Mistral模型
        precise_level: 精准级别 (1-4)
            1: 只更新 embedding + lm_head
            2: 更新 embedding + lm_head + 选定的MLP
            3: 更新 embedding + lm_head + 选定的MLP + 选定头的o_proj
            4: 更新 embedding + lm_head + 选定的MLP + 选定头的q/k/v/o_proj
        heads_update_path: 头配置文件路径 (pickle)
        rescale: 是否重新缩放梯度
    """
    import copy
    from torch.distributed import get_rank

    def rank_0_print(text: str):
        try:
            if get_rank() == 0:
                print(text)
        except:
            print(text)

    # 加载需要更新的头配置
    with open(heads_update_path, 'rb') as f:
        all_heads = pickle.load(f)

    # 获取模型配置
    hidden_size = model.config.hidden_size
    num_attention_heads = model.config.num_attention_heads
    head_dimension = hidden_size // num_attention_heads

    # Mistral可能使用GQA (Grouped Query Attention)
    num_key_value_heads = getattr(model.config, 'num_key_value_heads', num_attention_heads)
    kv_head_dimension = hidden_size // num_key_value_heads

    print(f"\nModel configuration:")
    print(f"  hidden_size: {hidden_size}")
    print(f"  num_attention_heads: {num_attention_heads}")
    print(f"  head_dimension: {head_dimension}")
    print(f"  num_key_value_heads: {num_key_value_heads}")
    print(f"  kv_head_dimension: {kv_head_dimension}")

    # 定义Hook函数：Q/K/V投影
    def attention_qkv_hook(layer_module, heads_to_update, rescale=False):
        """为Q/K/V投影注册Hook"""
        def q_hook(grad):
            new_grad = torch.zeros_like(grad, device=grad.device)
            rescale_factor = num_attention_heads / len(heads_to_update) if rescale else 1.0
            for head in heads_to_update:
                start = head * head_dimension
                end = (head + 1) * head_dimension
                new_grad[start:end] = rescale_factor * grad[start:end]
            return new_grad

        def kv_hook(grad):
            # K/V可能使用GQA，头数可能不同
            new_grad = torch.zeros_like(grad, device=grad.device)
            rescale_factor = num_key_value_heads / len(heads_to_update) if rescale else 1.0
            for head in heads_to_update:
                # 对于GQA，需要映射到对应的KV头
                kv_head = head * num_key_value_heads // num_attention_heads
                start = kv_head * kv_head_dimension
                end = (kv_head + 1) * kv_head_dimension
                new_grad[start:end] = rescale_factor * grad[start:end]
            return new_grad

        layer_module.self_attn.q_proj.weight.register_hook(q_hook)
        layer_module.self_attn.k_proj.weight.register_hook(kv_hook)
        layer_module.self_attn.v_proj.weight.register_hook(kv_hook)

    # 定义Hook函数：O投影
    def attention_o_proj_hook(layer_module, heads_to_update, rescale=False):
        """为O投影注册Hook"""
        def hook(grad):
            new_grad = torch.zeros_like(grad, device=grad.device)
            rescale_factor = num_attention_heads / len(heads_to_update) if rescale else 1.0
            for head in heads_to_update:
                start = head * head_dimension
                end = (head + 1) * head_dimension
                # o_proj的权重形状是 [hidden_size, num_heads * head_dim]
                new_grad[:, start:end] = rescale_factor * grad[:, start:end]
            return new_grad

        layer_module.self_attn.o_proj.weight.register_hook(hook)

    rank_0_print("\n" + "="*80)
    rank_0_print("Registering hooks for Mistral precise fine-tuning")
    rank_0_print("="*80)

    def _unfreeze_named_submodule(layer_module, name_fragment: str):
        matched = False
        for name, param in layer_module.named_parameters():
            if name_fragment in name:
                param.requires_grad = True
                matched = True
        return matched

    # 首先冻结所有参数
    for param in model.parameters():
        param.requires_grad = False

    assert 1 <= precise_level <= 4, "Precision level should be in [1, 4]"

    # 对序列分类训练，词嵌入矩阵非常大，而且 optimizer state 会优先堆在输入设备上，
    # 在 24G/24G 双卡与 24G 单卡场景里都容易先把 GPU0 顶满。
    # 这里不再默认把 embed_tokens 设为可训练参数；因果图精调只更新
    # 选中的 attention/MLP 组件以及分类头。
    model.model.embed_tokens.weight.requires_grad = False

    if precise_level >= 1:
        # Level 1: 仅更新输出头（若存在 lm_head）
        rank_0_print("\n--- Level 1: Unfreezing output head only (embed_tokens stays frozen)...")
        if hasattr(model, "lm_head") and getattr(model.lm_head, "weight", None) is not None:
            model.lm_head.weight.requires_grad = True

    # 遍历所有层
    for i, layer in enumerate(model.model.layers):
        if i not in all_heads.keys():
            rank_0_print(f"\n>>> Layer {i}: Disabled (no causal edges)")
            continue

        # 检查是否需要更新MLP
        update_mlp = None in all_heads[i]
        heads_to_update = {head for head in all_heads[i] if head is not None}

        if len(heads_to_update) == 0 and not update_mlp:
            rank_0_print(f"\n>>> Layer {i}: Disabled (no components to update)")
            continue

        rank_0_print(f"\n>>> Layer {i}: Enabled")
        rank_0_print(f"    Heads to update: {sorted(heads_to_update)}")
        rank_0_print(f"    Update MLP: {update_mlp}")

        # Level 2+: 更新MLP
        if precise_level >= 2 and update_mlp:
            rank_0_print(f"    --- Unfreezing MLP...")
            if not _unfreeze_named_submodule(layer, "mlp"):
                rank_0_print("    --- Warning: no MLP parameters matched in this layer.")

        if len(heads_to_update) == 0:
            # 只更新MLP，不更新注意力头
            continue

        # Level 3+: 更新O投影
        if precise_level >= 3:
            rank_0_print(f"    --- Unfreezing self_attn.o_proj...")
            if not _unfreeze_named_submodule(layer, "self_attn.o_proj"):
                rank_0_print("    --- Warning: no self_attn.o_proj parameters matched in this layer.")

            # 注册O投影的Hook
            attention_o_proj_hook(layer, copy.deepcopy(heads_to_update), rescale)

        # Level 4: 更新Q/K/V投影
        if precise_level >= 4:
            rank_0_print(f"    --- Unfreezing self_attn.q/k/v_proj...")
            qkv_unfrozen = False
            for name, param in layer.named_parameters():
                if "self_attn" in name and any(x in name for x in ["q_proj", "k_proj", "v_proj"]):
                    param.requires_grad = True
                    qkv_unfrozen = True
            if not qkv_unfrozen:
                rank_0_print("    --- Warning: no self_attn.q/k/v_proj parameters matched in this layer.")

            # 注册Q/K/V投影的Hook
            attention_qkv_hook(layer, copy.deepcopy(heads_to_update), rescale)

    rank_0_print("\n" + "="*80)
    rank_0_print("Hook registration completed!")
    rank_0_print("="*80)


# ============================================================================
# 第三部分：主函数和命令行接口
# ============================================================================

def extract_heads_from_graph_main():
    """从因果图提取头配置的主函数"""
    parser = argparse.ArgumentParser(description="Extract heads from causal graph")
    parser.add_argument(
        '--graph_path',
        type=str,
        default='datasets/causal_graph_mistral_heads_mlp.npy',
        help='Path to causal graph adjacency matrix'
    )
    parser.add_argument(
        '--vars_path',
        type=str,
        default='datasets/causal_variables_mistral_heads_mlp.txt',
        help='Path to variable list file'
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default='datasets/causal_heads_for_sft.pkl',
        help='Path to save extracted heads configuration'
    )
    parser.add_argument(
        '--min_degree',
        type=int,
        default=1,
        help='Minimum degree threshold (variables with degree >= min_degree will be selected)'
    )

    args = parser.parse_args()

    print("\n" + "="*80)
    print("Extracting Heads from Causal Graph for Precise Fine-tuning")
    print("="*80)

    # 加载因果图
    causal_graph, var_names, var_layers = load_causal_graph(
        args.graph_path,
        args.vars_path
    )

    # 提取头配置
    all_heads = extract_heads_from_causal_graph(
        causal_graph,
        var_names,
        var_layers,
        min_degree=args.min_degree
    )

    # 保存配置
    save_heads_for_precise_sft(all_heads, args.save_path)

    print("\n" + "="*80)
    print("Extraction completed!")
    print("="*80)
    print(f"\nNext steps:")
    print(f"1. Use the saved configuration for fine-tuning:")
    print(f"   --heads_update_path {args.save_path}")
    print(f"2. Set precise_level (1-4) based on your needs")
    print(f"3. Run the fine-tuning script")


if __name__ == "__main__":
    extract_heads_from_graph_main()
