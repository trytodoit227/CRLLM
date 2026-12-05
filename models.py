import errno
import inspect
import pickle
import numpy as np
import pandas as pd
import shutil
import torch
import time
import unicodedata
from contextlib import contextmanager, nullcontext
from pathlib import Path
from utils import (
    RMSELoss,
    modify_dict_from_dataparallel,
    prepare_dataframe_columns,
    safe_read_csv,
)
from causal_graph_support import register_causal_graph_hooks_for_training

import logging
log = logging.getLogger('bert_tune')


def _summarize_parameter_statistics(model):
    total_params = int(sum(param.numel() for param in model.parameters()))
    requires_grad_params = int(sum(param.numel() for param in model.parameters() if param.requires_grad))
    frozen_params = int(total_params - requires_grad_params)
    requires_grad_ratio = float(requires_grad_params / total_params) if total_params > 0 else 0.0
    return {
        'total_params': total_params,
        'requires_grad_params': requires_grad_params,
        'frozen_params': frozen_params,
        'requires_grad_ratio': requires_grad_ratio,
    }


def _load_selected_precise_components(heads_save_path):
    if not heads_save_path:
        return {}
    heads_path = Path(heads_save_path)
    if not heads_path.exists():
        return {}
    with open(heads_path, 'rb') as f:
        loaded = pickle.load(f)
    return {
        int(layer_idx): set(layer_items)
        for layer_idx, layer_items in loaded.items()
    }


def _estimate_effective_trainable_parameter_statistics(model, args):
    model_to_inspect = _unwrap_parallel_model(model)
    selected_components = _load_selected_precise_components(getattr(args, 'heads_save_path', None))
    if not selected_components:
        return None

    config = getattr(model_to_inspect, 'config', None)
    if config is None or not hasattr(model_to_inspect, 'model') or not hasattr(model_to_inspect.model, 'layers'):
        return None

    hidden_size = int(getattr(config, 'hidden_size'))
    num_attention_heads = int(getattr(config, 'num_attention_heads'))
    head_dim = hidden_size // max(1, num_attention_heads)
    num_key_value_heads = int(getattr(config, 'num_key_value_heads', num_attention_heads))
    kv_head_dim = hidden_size // max(1, num_key_value_heads)
    precise_level = int(getattr(args, 'precise_level', 4))

    effective_counts = {
        'score': 0,
        'mlp': 0,
        'o_proj_weight': 0,
        'o_proj_bias': 0,
        'q_proj_weight': 0,
        'q_proj_bias': 0,
        'k_proj_weight': 0,
        'k_proj_bias': 0,
        'v_proj_weight': 0,
        'v_proj_bias': 0,
        'embed_tokens': 0,
        'lm_head_weight': 0,
        'lm_head_bias': 0,
    }

    classifier_attr_names = ('score', 'classifier', 'classification_head', 'l1')
    for attr_name in classifier_attr_names:
        module = getattr(model_to_inspect, attr_name, None)
        if module is None:
            continue
        effective_counts['score'] += int(
            sum(param.numel() for param in module.parameters() if getattr(param, 'requires_grad', False))
        )

    if precise_level == 1:
        lm_head = getattr(model_to_inspect, 'lm_head', None)
        if lm_head is not None:
            weight = getattr(lm_head, 'weight', None)
            bias = getattr(lm_head, 'bias', None)
            if weight is not None and getattr(weight, 'requires_grad', False):
                effective_counts['lm_head_weight'] += int(weight.numel())
            if bias is not None and getattr(bias, 'requires_grad', False):
                effective_counts['lm_head_bias'] += int(bias.numel())

    per_layer_records = []
    for layer_idx, layer_module in enumerate(model_to_inspect.model.layers):
        layer_items = selected_components.get(int(layer_idx))
        if not layer_items:
            continue

        selected_heads = sorted(int(head) for head in layer_items if head is not None)
        update_mlp = None in layer_items
        layer_effective = {
            'layer': int(layer_idx),
            'heads': selected_heads,
            'update_mlp': bool(update_mlp),
            'q_proj_weight': 0,
            'q_proj_bias': 0,
            'k_proj_weight': 0,
            'k_proj_bias': 0,
            'v_proj_weight': 0,
            'v_proj_bias': 0,
            'o_proj_weight': 0,
            'o_proj_bias': 0,
            'mlp': 0,
        }

        if precise_level >= 2 and update_mlp and hasattr(layer_module, 'mlp'):
            mlp_param_count = int(sum(param.numel() for param in layer_module.mlp.parameters()))
            effective_counts['mlp'] += mlp_param_count
            layer_effective['mlp'] = mlp_param_count

        if not selected_heads:
            per_layer_records.append(layer_effective)
            continue

        unique_kv_heads = sorted({
            int(head * num_key_value_heads // num_attention_heads)
            for head in selected_heads
        })

        self_attn = getattr(layer_module, 'self_attn', None)
        if self_attn is None:
            per_layer_records.append(layer_effective)
            continue

        if precise_level >= 3 and hasattr(self_attn, 'o_proj') and hasattr(self_attn.o_proj, 'weight'):
            out_features, in_features = self_attn.o_proj.weight.shape
            selected_cols = len(selected_heads) * head_dim
            weight_effective = int(out_features * selected_cols)
            if getattr(self_attn.o_proj.weight, 'requires_grad', False):
                effective_counts['o_proj_weight'] += weight_effective
                layer_effective['o_proj_weight'] = weight_effective
            bias = getattr(self_attn.o_proj, 'bias', None)
            if bias is not None and getattr(bias, 'requires_grad', False):
                bias_effective = int(bias.numel())
                effective_counts['o_proj_bias'] += bias_effective
                layer_effective['o_proj_bias'] = bias_effective

        if precise_level >= 4:
            for proj_name, weight_bucket, bias_bucket, selected_block_count, block_dim in [
                ('q_proj', 'q_proj_weight', 'q_proj_bias', len(selected_heads), head_dim),
                ('k_proj', 'k_proj_weight', 'k_proj_bias', len(unique_kv_heads), kv_head_dim),
                ('v_proj', 'v_proj_weight', 'v_proj_bias', len(unique_kv_heads), kv_head_dim),
            ]:
                proj_module = getattr(self_attn, proj_name, None)
                if proj_module is None or not hasattr(proj_module, 'weight'):
                    continue
                out_features, in_features = proj_module.weight.shape
                effective_rows = min(out_features, int(selected_block_count * block_dim))
                weight_effective = int(effective_rows * in_features)
                if getattr(proj_module.weight, 'requires_grad', False):
                    effective_counts[weight_bucket] += weight_effective
                    layer_effective[weight_bucket] = weight_effective
                bias = getattr(proj_module, 'bias', None)
                if bias is not None and getattr(bias, 'requires_grad', False):
                    # Bias gradients are not masked by the current hooks, so
                    # the full bias vector remains trainable once unfrozen.
                    bias_effective = int(bias.numel())
                    effective_counts[bias_bucket] += bias_effective
                    layer_effective[bias_bucket] = bias_effective

        per_layer_records.append(layer_effective)

    effective_trainable_params = int(sum(effective_counts.values()))
    total_params = int(sum(param.numel() for param in model_to_inspect.parameters()))
    return {
        'effective_trainable_params': effective_trainable_params,
        'effective_trainable_ratio': (
            float(effective_trainable_params / total_params) if total_params > 0 else 0.0
        ),
        'effective_breakdown': effective_counts,
        'per_layer_records': per_layer_records,
    }


def _should_trust_remote_code(pretrained_model, trust_remote_code=False):
    from utils import should_trust_remote_code
    return should_trust_remote_code(pretrained_model, trust_remote_code)


def _is_decoder_style_model(pretrained_model):
    model_name = str(pretrained_model).lower()
    decoder_markers = ('qwen', 'llama', 'mistral', 'glm', 'chatglm')
    return any(marker in model_name for marker in decoder_markers)


def _unwrap_parallel_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def _resolve_multi_gpu_device_ids(args):
    visible_cuda_count = torch.cuda.device_count()
    requested = getattr(args, 'multi_gpu_devices', None) or []
    device_ids = []
    for device_id in requested:
        device_id = int(device_id)
        if 0 <= device_id < visible_cuda_count and device_id not in device_ids:
            device_ids.append(device_id)
    if len(device_ids) >= 2:
        return device_ids[:2]
    return []


def _build_model_parallel_kwargs(args):
    if not getattr(args, 'model_parallel', False) or not torch.cuda.is_available():
        return {}

    device_ids = _resolve_multi_gpu_device_ids(args)
    if len(device_ids) < 2:
        return {}

    reserve_gib = max(1, int(getattr(args, 'model_parallel_reserve_gib', 4)))
    max_memory = {}
    for device_id in device_ids:
        total_gib = torch.cuda.get_device_properties(device_id).total_memory / (1024 ** 3)
        usable_gib = max(1, int(total_gib - reserve_gib))
        max_memory[device_id] = f'{usable_gib}GiB'
    if getattr(args, 'allow_cpu_offload', False):
        max_memory['cpu'] = '64GiB'

    model_name = str(getattr(args, 'pretrained_model', ''))
    trust_remote_code = _should_trust_remote_code(
        model_name,
        getattr(args, 'trust_remote_code', False),
    )
    explicit_device_map = None
    if _is_decoder_style_model(model_name):
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                model_name,
                trust_remote_code=trust_remote_code,
            )
            num_hidden_layers = getattr(config, 'num_hidden_layers', None)
            if num_hidden_layers is None:
                num_hidden_layers = getattr(config, 'num_layers', None)
            if num_hidden_layers is not None:
                num_hidden_layers = int(num_hidden_layers)
                split_idx = max(1, num_hidden_layers // 2)
                first_device = f'cuda:{device_ids[0]}'
                second_device = f'cuda:{device_ids[1]}'
                explicit_device_map = {
                    'model.embed_tokens': first_device,
                    'model.rotary_emb': first_device,
                    'model.norm': second_device,
                    'score': second_device,
                    'classifier': second_device,
                    'lm_head': second_device,
                }
                for layer_idx in range(num_hidden_layers):
                    explicit_device_map[f'model.layers.{layer_idx}'] = (
                        first_device if layer_idx < split_idx else second_device
                    )
        except Exception as exc:
            log.warning(
                'Falling back to balanced model parallel placement because explicit layer-wise '
                'device map construction failed for %s: %s',
                model_name,
                exc,
            )

    return {
        'device_map': explicit_device_map if explicit_device_map is not None else 'balanced',
        'max_memory': max_memory,
        'low_cpu_mem_usage': True,
    }


def _extract_hf_cuda_devices(model):
    model_to_inspect = _unwrap_parallel_model(model)
    device_map = getattr(model_to_inspect, 'hf_device_map', None)
    if not isinstance(device_map, dict):
        return []

    cuda_devices = []
    for mapped_device in device_map.values():
        if isinstance(mapped_device, torch.device):
            mapped_device = str(mapped_device)
        if isinstance(mapped_device, str) and mapped_device.startswith('cuda'):
            if mapped_device not in cuda_devices:
                cuda_devices.append(mapped_device)
    return cuda_devices


def _uses_hf_model_parallel(model):
    return len(_extract_hf_cuda_devices(model)) > 1


def _infer_model_input_device(model):
    model_to_inspect = _unwrap_parallel_model(model)
    input_embeddings = getattr(model_to_inspect, 'get_input_embeddings', lambda: None)()
    if input_embeddings is not None and hasattr(input_embeddings, 'weight'):
        return input_embeddings.weight.device

    cuda_devices = _extract_hf_cuda_devices(model_to_inspect)
    if cuda_devices:
        return torch.device(cuda_devices[0])

    first_param = next(model_to_inspect.parameters(), None)
    if first_param is not None:
        return first_param.device
    return torch.device('cpu')


def _infer_model_output_device(model):
    model_to_inspect = _unwrap_parallel_model(model)
    for attr_name in ('classifier', 'score', 'lm_head'):
        output_module = getattr(model_to_inspect, attr_name, None)
        if output_module is None:
            continue
        first_param = next(output_module.parameters(), None)
        if first_param is not None:
            return first_param.device

    params = list(model_to_inspect.parameters())
    if params:
        return params[-1].device
    return torch.device('cpu')


def _load_stable_decoder_tokenizer(pretrained_model, trust_remote_code=False):
    from transformers import AutoTokenizer

    last_error = None
    sentencepiece_missing = False

    # Try the explicit slow LLaMA tokenizer first.
    try:
        from transformers import LlamaTokenizer

        tokenizer = LlamaTokenizer.from_pretrained(
            pretrained_model,
            trust_remote_code=trust_remote_code,
            legacy=True,
        )
        tokenizer._decoder_backend_mode = 'llama_slow'
        return tokenizer
    except Exception as exc:
        last_error = exc
        error_text = str(exc).lower()
        sentencepiece_missing = (
            'sentencepiece' in error_text
            or 'sentence piece' in error_text
        )

    # If slow-tokenizer loading failed because SentencePiece is unavailable,
    # prefer the fast tokenizer backend when the checkpoint provides one.
    if sentencepiece_missing:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model,
                trust_remote_code=trust_remote_code,
                use_fast=True,
            )
            tokenizer._decoder_backend_mode = 'auto_fast_no_sentencepiece'
            log.warning(
                'SentencePiece is not available; falling back to fast tokenizer backend for %s. '
                'Original slow-tokenizer error: %s',
                pretrained_model,
                last_error,
            )
            return tokenizer
        except Exception as exc:
            last_error = exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model,
            trust_remote_code=trust_remote_code,
            use_fast=False,
        )
    except Exception as exc:
        if sentencepiece_missing:
            raise ImportError(
                'Failed to load decoder tokenizer. SentencePiece is not installed, '
                'and the checkpoint did not provide a usable fast tokenizer backend.'
            ) from exc
        raise
    tokenizer._decoder_backend_mode = 'auto_slow' if not getattr(tokenizer, 'is_fast', False) else 'auto_fast_fallback'
    if getattr(tokenizer, 'is_fast', False):
        log.warning(
            'Decoder tokenizer for %s still resolves to a fast backend (%s). '
            'Continuing with aggressive text sanitization and per-sample tokenization. '
            'The explicit slow tokenizer path failed with: %s',
            pretrained_model,
            tokenizer.__class__.__name__,
            last_error,
        )
    return tokenizer


def _split_premise_and_hypothesis(text):
    text = str(text)
    if "Hypothesis:" not in text:
        return text, None

    premise_part, hypothesis = text.split("Hypothesis:", 1)
    if "Premise:" in premise_part:
        premise = premise_part.split("Premise:", 1)[1].strip()
    else:
        premise = premise_part.strip()
    hypothesis = hypothesis.strip()

    if not premise or not hypothesis:
        return text, None
    return premise, hypothesis


def _sanitize_text_for_tokenization(text):
    if text is None:
        text = ''
    elif isinstance(text, str):
        pass
    elif isinstance(text, (bytes, bytearray)):
        text = text.decode('utf-8', errors='ignore')
    elif isinstance(text, dict):
        text = ' '.join(str(value) for value in text.values())
    else:
        # Some dataframe/object columns may contain iterator-like or nested
        # values instead of plain strings. Materialize them into a stable text
        # representation before character-wise sanitization.
        try:
            iterator = iter(text)
        except TypeError:
            text = str(text)
        else:
            text = ' '.join(str(item) for item in iterator)

    text = str(text)
    # Aggressively normalize text for tokenizer stability.
    text = text.replace('\x00', ' ')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = unicodedata.normalize('NFKC', text)
    cleaned_chars = []
    for ch in text:
        if not isinstance(ch, str):
            ch = str(ch)
        if len(ch) != 1:
            cleaned_chars.append(' ')
            continue
        code = ord(ch)
        if ch in ('\n', '\t'):
            cleaned_chars.append(ch)
            continue
        if 32 <= code <= 126:
            cleaned_chars.append(ch)
            continue
        # Drop all other control / non-ASCII chars for decoder-tokenizer stability.
        if unicodedata.category(ch).startswith('C'):
            cleaned_chars.append(' ')
            continue
        cleaned_chars.append(' ')
    text = ''.join(cleaned_chars)
    text = ' '.join(text.split())
    return text


def _pool_sequence_output(model_output):
    pooler_output = getattr(model_output, 'pooler_output', None)
    if pooler_output is not None:
        return pooler_output

    last_hidden_state = getattr(model_output, 'last_hidden_state', None)
    if last_hidden_state is not None:
        return last_hidden_state[:, 0]

    return model_output[0][:, 0]


def _get_label_dicts(label_names):
    if label_names is None:
        return None, None

    id2label = {idx: label for idx, label in enumerate(label_names)}
    label2id = {label: idx for idx, label in id2label.items()}
    return id2label, label2id


def _resolve_torch_dtype(torch_dtype_name):
    if torch_dtype_name in [None, 'auto']:
        return None

    alias_map = {
        'fp32': torch.float32,
        'float32': torch.float32,
        'fp16': torch.float16,
        'float16': torch.float16,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
    }
    if torch_dtype_name not in alias_map:
        raise ValueError(f'Unsupported torch_dtype: {torch_dtype_name}')
    return alias_map[torch_dtype_name]


def _resolve_amp_dtype(torch_dtype_name):
    resolved_dtype = _resolve_torch_dtype(torch_dtype_name)
    if resolved_dtype in [torch.float16, torch.bfloat16]:
        return resolved_dtype
    return None


def _tensor_stats(tensor):
    if tensor is None:
        return 'None'

    detached = tensor.detach().float()
    finite_mask = torch.isfinite(detached)
    if finite_mask.any():
        valid_values = detached[finite_mask]
        return (
            f'shape={tuple(detached.shape)}, '
            f'min={valid_values.min().item():.4e}, '
            f'max={valid_values.max().item():.4e}, '
            f'mean={valid_values.mean().item():.4e}'
        )
    return f'shape={tuple(detached.shape)}, all_non_finite=True'


def _trainable_named_parameters(model):
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]


def _estimate_parameter_snapshot_gib(named_parameters):
    total_bytes = 0
    for _, parameter in named_parameters:
        total_bytes += parameter.numel() * parameter.element_size()
    return total_bytes / (1024 ** 3)


def _snapshot_trainable_parameters(named_parameters):
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in named_parameters
    }


def _restore_trainable_parameters(named_parameters, snapshot):
    restored = 0
    with torch.no_grad():
        for name, parameter in named_parameters:
            saved = snapshot.get(name)
            if saved is None:
                continue
            parameter.copy_(saved.to(device=parameter.device, dtype=parameter.dtype))
            restored += 1
    return restored


def _find_nonfinite_named_tensors(named_parameters, *, check_grad=False, limit=8):
    bad_names = []
    for name, parameter in named_parameters:
        tensor = parameter.grad if check_grad else parameter
        if tensor is None:
            continue
        if not torch.isfinite(tensor.detach()).all():
            bad_names.append(name)
            if len(bad_names) >= limit:
                break
    return bad_names


def _scale_optimizer_learning_rates(optimizer, factor, scheduler=None):
    if optimizer is None or factor >= 1.0:
        return []
    new_lrs = []
    for group in optimizer.param_groups:
        group['lr'] = float(group.get('lr', 0.0)) * factor
        new_lrs.append(group['lr'])
    if scheduler is not None:
        if hasattr(scheduler, 'base_lrs'):
            scheduler.base_lrs = [float(lr) * factor for lr in scheduler.base_lrs]
        if hasattr(scheduler, '_last_lr'):
            scheduler._last_lr = list(new_lrs)
    return new_lrs


def _clear_optimizer_state(optimizer, named_parameters=None):
    if optimizer is None:
        return
    if named_parameters is None:
        optimizer.state.clear()
        return
    for _, parameter in named_parameters:
        optimizer.state.pop(parameter, None)


def _train_test_split_df(df, test_size, random_state=42):
    if isinstance(test_size, float):
        if not 0 < test_size < 1:
            raise ValueError(f'test_size as float must be in (0, 1), got {test_size}')
        num_test = max(1, int(round(len(df) * test_size)))
    else:
        num_test = int(test_size)

    if not 0 < num_test < len(df):
        raise ValueError(
            f'test_size must leave at least one sample in both splits, got test_size={test_size} for len(df)={len(df)}'
        )

    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(df))
    test_indices = indices[:num_test]
    train_indices = indices[num_test:]

    df_train = df.iloc[train_indices].reset_index(drop=True)
    df_test = df.iloc[test_indices].reset_index(drop=True)
    return df_train, df_test


def _classification_report(y_true, y_pred, digits=4):
    labels = sorted(set(y_true) | set(y_pred))
    total = len(y_true)
    support = {label: sum(1 for y in y_true if y == label) for label in labels}
    predicted = {label: sum(1 for y in y_pred if y == label) for label in labels}
    true_positive = {
        label: sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label)
        for label in labels
    }

    report = {}
    for label in labels:
        tp = true_positive[label]
        fp = predicted[label] - tp
        fn = support[label] - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[label] = {
            'precision': precision,
            'recall': recall,
            'f1-score': f1,
            'support': support[label],
        }

    accuracy = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / total if total else 0.0
    macro_avg = {
        'precision': sum(report[label]['precision'] for label in labels) / len(labels) if labels else 0.0,
        'recall': sum(report[label]['recall'] for label in labels) / len(labels) if labels else 0.0,
        'f1-score': sum(report[label]['f1-score'] for label in labels) / len(labels) if labels else 0.0,
        'support': total,
    }
    weighted_avg = {
        'precision': sum(report[label]['precision'] * support[label] for label in labels) / total if total else 0.0,
        'recall': sum(report[label]['recall'] * support[label] for label in labels) / total if total else 0.0,
        'f1-score': sum(report[label]['f1-score'] * support[label] for label in labels) / total if total else 0.0,
        'support': total,
    }

    lines = [f'{"":>14} {"precision":>9} {"recall":>9} {"f1-score":>9} {"support":>9}']
    for label in labels:
        lines.append(
            f'{str(label):>14} '
            f'{report[label]["precision"]:>9.{digits}f} '
            f'{report[label]["recall"]:>9.{digits}f} '
            f'{report[label]["f1-score"]:>9.{digits}f} '
            f'{report[label]["support"]:>9}'
        )
    lines.append('')
    lines.append(f'{"accuracy":>14} {"":>9} {"":>9} {accuracy:>9.{digits}f} {total:>9}')
    for key, stats in [('macro avg', macro_avg), ('weighted avg', weighted_avg)]:
        lines.append(
            f'{key:>14} '
            f'{stats["precision"]:>9.{digits}f} '
            f'{stats["recall"]:>9.{digits}f} '
            f'{stats["f1-score"]:>9.{digits}f} '
            f'{stats["support"]:>9}'
        )
    return '\n'.join(lines)


def _accuracy_score(y_true, y_pred):
    if len(y_true) == 0:
        return 0.0
    return sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)


def _r2_score(y_pred, y_true):
    y_pred_tensor = torch.as_tensor(y_pred, dtype=torch.float32)
    y_true_tensor = torch.as_tensor(y_true, dtype=torch.float32)

    if y_pred_tensor.numel() == 0 or y_true_tensor.numel() == 0:
        return 0.0

    y_pred_tensor = y_pred_tensor.reshape(-1)
    y_true_tensor = y_true_tensor.reshape(-1)

    ss_res = torch.sum((y_true_tensor - y_pred_tensor) ** 2)
    y_true_mean = torch.mean(y_true_tensor)
    ss_tot = torch.sum((y_true_tensor - y_true_mean) ** 2)
    if float(ss_tot.item()) == 0.0:
        return 0.0
    return float((1 - ss_res / ss_tot).item())


def _get_default_lora_target_modules(pretrained_model):
    model_name = str(pretrained_model).lower()
    if any(marker in model_name for marker in ['qwen', 'llama', 'mistral']):
        # Use the most conservative decoder LoRA default first.
        # This reduces adapter surface area and avoids touching MLP projections by default.
        return ['q_proj', 'v_proj']
    if 'chatglm' in model_name or 'glm' in model_name:
        return ['query_key_value']
    return ['query', 'key', 'value']


def _prepare_dataset_dataframe(df, args, source_path):
    numeric_columns = list(args.numeric_features_col or [])
    integer_columns = []
    if args.y_col is not None:
        if args.output_type in ['binary', 'categorical']:
            integer_columns.append(args.y_col)
        else:
            numeric_columns.append(args.y_col)

    return prepare_dataframe_columns(
        df,
        text_columns=[args.text_col],
        numeric_columns=numeric_columns,
        integer_columns=integer_columns,
        source_path=source_path,
    )


def _load_dataset_dataframe(csv_path, args):
    df = safe_read_csv(csv_path)
    return _prepare_dataset_dataframe(df, args, csv_path)


def _resolve_lora_target_modules(model, pretrained_model, target_modules=None):
    if target_modules is not None and len(target_modules) > 0:
        return target_modules

    available_leaf_names = {name.split('.')[-1] for name, _ in model.named_modules() if name}
    candidate_modules = _get_default_lora_target_modules(pretrained_model)
    resolved_modules = [name for name in candidate_modules if name in available_leaf_names]
    if resolved_modules:
        return resolved_modules

    fallback_candidates = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'query_key_value', 'W_pack']
    resolved_modules = [name for name in fallback_candidates if name in available_leaf_names]
    if resolved_modules:
        return resolved_modules

    raise ValueError(
        f'Unable to infer LoRA target modules for model {pretrained_model}. '
        f'Please provide --lora_target_modules explicitly.'
    )


def _resolve_modules_to_save(model):
    candidate_modules = ['score', 'classifier']
    module_names = {name for name, _ in model.named_modules() if name}
    modules_to_save = [
        name for name in candidate_modules
        if name in module_names or any(module_name.endswith(f'.{name}') for module_name in module_names)
    ]
    return modules_to_save or None


def _enable_gradient_checkpointing(model):
    if hasattr(model.config, 'use_cache'):
        model.config.use_cache = False

    if hasattr(model, 'gradient_checkpointing_enable'):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        except TypeError:
            model.gradient_checkpointing_enable()

    if hasattr(model, 'enable_input_require_grads'):
        model.enable_input_require_grads()


def _cast_trainable_parameters_to_fp32(model):
    converted_params = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()
            converted_params.append(name)
    if converted_params:
        log.info(
            f'Cast {len(converted_params)} trainable parameters to float32 for stable optimization.'
        )
    return model


def _has_non_fp32_trainable_parameters(model):
    return any(
        parameter.requires_grad and parameter.dtype != torch.float32
        for parameter in model.parameters()
    )


def _patch_trainable_linear_input_dtypes(model):
    patched_modules = []

    for module_name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if getattr(module, '_dtype_alignment_patched', False):
            continue
        if not any(parameter.requires_grad for parameter in module.parameters(recurse=False)):
            continue

        original_forward = module.forward

        def _forward_with_dtype_alignment(x, *args, _module=module, _orig=original_forward, **kwargs):
            if (
                torch.is_tensor(x)
                and x.is_floating_point()
                and getattr(_module, 'weight', None) is not None
                and x.dtype != _module.weight.dtype
            ):
                x = x.to(_module.weight.dtype)
            return _orig(x, *args, **kwargs)

        module.forward = _forward_with_dtype_alignment
        module._dtype_alignment_patched = True
        patched_modules.append(module_name)

    if patched_modules:
        log.info(
            f'Patched {len(patched_modules)} trainable linear modules for input dtype alignment.'
        )
    return model


def _wrap_model_with_lora(model, pretrained_model, clf, lora_r, lora_alpha, lora_dropout, lora_target_modules):
    if clf not in ['binary', 'categorical']:
        raise ValueError('LoRA is only supported for binary/categorical fine-tuning in code/finetune-llama.')

    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError('LoRA fine-tuning requires `peft`. Install it with `pip install peft`.') from exc

    resolved_target_modules = _resolve_lora_target_modules(
        model,
        pretrained_model,
        lora_target_modules
    )
    modules_to_save = _resolve_modules_to_save(model)
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias='none',
        target_modules=resolved_target_modules,
        modules_to_save=modules_to_save,
    )
    model = get_peft_model(model, peft_config)
    model = _cast_trainable_parameters_to_fp32(model)
    if hasattr(model, 'print_trainable_parameters'):
        model.print_trainable_parameters()
    return model


def _is_adapter_checkpoint(checkpoint_path):
    if checkpoint_path is None:
        return False

    checkpoint_path = Path(checkpoint_path)
    return checkpoint_path.is_dir() and (checkpoint_path / 'adapter_config.json').exists()


def _save_lora_checkpoint(model_to_save, checkpoint_path):
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    readme_path = checkpoint_path / 'README.md'
    if readme_path.exists():
        readme_path.unlink()

    original_model_card_hook = getattr(model_to_save, 'create_or_update_model_card', None)
    if callable(original_model_card_hook):
        model_to_save.create_or_update_model_card = lambda *args, **kwargs: None

    try:
        model_to_save.save_pretrained(str(checkpoint_path))
    finally:
        if callable(original_model_card_hook):
            model_to_save.create_or_update_model_card = original_model_card_hook


def _estimate_state_dict_size_bytes(state_dict):
    estimated_bytes = 0
    for value in state_dict.values():
        if torch.is_tensor(value):
            estimated_bytes += int(value.numel()) * int(value.element_size())
    return estimated_bytes


def _disk_free_bytes(path):
    try:
        return int(shutil.disk_usage(path).free)
    except OSError:
        return None


def _is_no_space_left_error(exc):
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return True
    return 'no space left on device' in str(exc).lower()


def save_model_checkpoint(model, checkpoint_path, args):
    model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
    checkpoint_path = Path(checkpoint_path)

    if getattr(args, 'use_lora', False):
        _save_lora_checkpoint(model_to_save, checkpoint_path)
        return

    checkpoint_file = checkpoint_path if checkpoint_path.suffix == '.pt' else checkpoint_path.with_suffix('.pt')
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    state_dict = modify_dict_from_dataparallel(model.state_dict(), args)
    tmp_checkpoint_file = checkpoint_file.with_suffix(checkpoint_file.suffix + '.tmp')
    if tmp_checkpoint_file.exists():
        tmp_checkpoint_file.unlink()

    estimated_checkpoint_bytes = _estimate_state_dict_size_bytes(state_dict)
    free_bytes = _disk_free_bytes(checkpoint_file.parent)
    required_free_bytes = estimated_checkpoint_bytes + (256 * 1024 * 1024)
    if free_bytes is not None and free_bytes < required_free_bytes:
        message = (
            f'Skipping checkpoint save at {checkpoint_file} because free disk space is too low: '
            f'free={free_bytes / (1024 ** 3):.2f} GiB, '
            f'estimated_needed={required_free_bytes / (1024 ** 3):.2f} GiB.'
        )
        if getattr(args, 'fail_on_checkpoint_error', False):
            raise RuntimeError(message)
        log.warning(message)
        return False

    try:
        # Large zip-style checkpoints can fail on some filesystems/mounts with
        # PytorchStreamWriter position errors. The legacy serializer is slower
        # but materially more robust for multi-GB training checkpoints.
        torch.save(
            state_dict,
            str(tmp_checkpoint_file),
            _use_new_zipfile_serialization=False,
        )
        tmp_checkpoint_file.replace(checkpoint_file)
        return True
    except (OSError, RuntimeError) as exc:
        if _is_no_space_left_error(exc) and not getattr(args, 'fail_on_checkpoint_error', False):
            log.warning(
                'Checkpoint save skipped because the target filesystem ran out of space: %s',
                checkpoint_file,
            )
            return False
        raise
    finally:
        if tmp_checkpoint_file.exists():
            tmp_checkpoint_file.unlink()


def _flatten_no_split_module_classes(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set, frozenset)):
        flattened = []
        for item in value:
            flattened.extend(_flatten_no_split_module_classes(item))
        return flattened
    return [str(value)]


def _dedupe_no_split_module_classes(value):
    normalized = []
    seen = set()
    for item in _flatten_no_split_module_classes(value):
        if item and item not in seen:
            normalized.append(item)
            seen.add(item)
    return normalized


def _normalize_model_no_split_modules(model):
    visited = set()
    for module in model.modules():
        module_id = id(module)
        if module_id in visited:
            continue
        visited.add(module_id)

        no_split_modules = getattr(module, '_no_split_modules', None)
        if no_split_modules is not None:
            setattr(
                module,
                '_no_split_modules',
                _dedupe_no_split_module_classes(no_split_modules),
            )

        class_no_split_modules = getattr(module.__class__, '_no_split_modules', None)
        if class_no_split_modules is not None:
            setattr(
                module.__class__,
                '_no_split_modules',
                _dedupe_no_split_module_classes(class_no_split_modules),
            )


@contextmanager
def _patched_balanced_memory_no_split_modules():
    try:
        import accelerate.utils.modeling as accelerate_modeling
    except ImportError:
        yield
        return

    original_accelerate = getattr(accelerate_modeling, 'get_balanced_memory', None)
    if original_accelerate is None:
        yield
        return

    def patched_get_balanced_memory(*args, **kwargs):
        try:
            signature = inspect.signature(original_accelerate)
            bound = signature.bind_partial(*args, **kwargs)
            if 'no_split_module_classes' in bound.arguments:
                bound.arguments['no_split_module_classes'] = _dedupe_no_split_module_classes(
                    bound.arguments['no_split_module_classes']
                )
                return original_accelerate(*bound.args, **bound.kwargs)
        except (TypeError, ValueError):
            pass
        if 'no_split_module_classes' in kwargs:
            kwargs['no_split_module_classes'] = _dedupe_no_split_module_classes(
                kwargs['no_split_module_classes']
            )
        return original_accelerate(*args, **kwargs)

    patched_targets = [(accelerate_modeling, original_accelerate)]
    accelerate_modeling.get_balanced_memory = patched_get_balanced_memory

    try:
        import peft.peft_model as peft_model

        original_peft = getattr(peft_model, 'get_balanced_memory', None)
        if original_peft is not None:
            peft_model.get_balanced_memory = patched_get_balanced_memory
            patched_targets.append((peft_model, original_peft))
    except ImportError:
        pass

    try:
        yield
    finally:
        for module, original in patched_targets:
            module.get_balanced_memory = original


def _load_peft_adapter_checkpoint(PeftModel, model, checkpoint_path, is_trainable):
    _normalize_model_no_split_modules(model)
    kwargs = {
        'is_trainable': is_trainable,
        'device_map': None,
        'max_memory': None,
    }
    try:
        with _patched_balanced_memory_no_split_modules():
            return PeftModel.from_pretrained(model, str(checkpoint_path), **kwargs)
    except TypeError as exc:
        if 'unexpected keyword argument' not in str(exc):
            raise
        kwargs.pop('max_memory', None)
        try:
            with _patched_balanced_memory_no_split_modules():
                return PeftModel.from_pretrained(model, str(checkpoint_path), **kwargs)
        except TypeError as inner_exc:
            if 'unexpected keyword argument' not in str(inner_exc):
                raise
            kwargs.pop('device_map', None)
            with _patched_balanced_memory_no_split_modules():
                return PeftModel.from_pretrained(model, str(checkpoint_path), **kwargs)


def load_model_checkpoint(model, checkpoint_path, args, device, is_trainable=False):
    if checkpoint_path is None:
        return model

    if _is_adapter_checkpoint(checkpoint_path):
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise ImportError('Loading a LoRA adapter requires `peft`. Install it with `pip install peft`.') from exc
        model = _load_peft_adapter_checkpoint(
            PeftModel,
            model,
            checkpoint_path,
            is_trainable,
        )
        if is_trainable:
            model = _cast_trainable_parameters_to_fp32(model)
        return model

    if getattr(args, 'use_lora', False):
        raise ValueError(
            f'Expected model_load_path to be a LoRA adapter directory, got: {checkpoint_path}. '
            'If you want to load a full .pt checkpoint, pass --no-use_lora.'
        )

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(modify_dict_from_dataparallel(state_dict, args))
    if is_trainable:
        model = _cast_trainable_parameters_to_fp32(model)
    return model


def get_tokenizer(pretrained_model, trust_remote_code=False, tokenizer_use_fast=True):
    trust_remote_code = _should_trust_remote_code(pretrained_model, trust_remote_code)
    model_name = str(pretrained_model).lower()
    if _is_decoder_style_model(pretrained_model):
        tokenizer = _load_stable_decoder_tokenizer(
            pretrained_model,
            trust_remote_code=trust_remote_code,
        )
        log.info(
            'Loaded decoder tokenizer: class=%s, is_fast=%s',
            tokenizer.__class__.__name__,
            getattr(tokenizer, 'is_fast', False),
        )
        if getattr(tokenizer, 'pad_token_id', None) is None:
            if getattr(tokenizer, 'eos_token_id', None) is not None:
                tokenizer.pad_token = tokenizer.eos_token
            elif getattr(tokenizer, 'unk_token_id', None) is not None:
                tokenizer.pad_token = tokenizer.unk_token
        return tokenizer
    if pretrained_model in ['bert-base-cased', 'bert-base-uncased', 'bert-large-cased', 'bert-large-uncased', 'allenai/scibert_scivocab_uncased']:
        from transformers import BertTokenizer
        tokenizer = BertTokenizer.from_pretrained(
            pretrained_model)
    elif pretrained_model in ['roberta-base', 'roberta-large']:
        from transformers import RobertaTokenizerFast
        tokenizer = RobertaTokenizerFast.from_pretrained(pretrained_model)
    elif pretrained_model == 'allenai/longformer-base-4096':
        from transformers import LongformerTokenizer
        tokenizer = LongformerTokenizer.from_pretrained(pretrained_model)
    elif pretrained_model in ['microsoft/deberta-v3-large', 'roberta-large-mnli', 'textattack/bert-base-uncased-MNLI', 'madlag/bert-large-uncased-mnli', 'sileod/roberta-base-mnli']:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model,
            trust_remote_code=trust_remote_code,
            use_fast=tokenizer_use_fast,
        )
    else:
        from transformers import AutoTokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model,
                trust_remote_code=trust_remote_code,
                use_fast=tokenizer_use_fast,
            )
        except Exception as exc:
            if tokenizer_use_fast:
                log.warning(
                    'Failed to load fast tokenizer for %s; falling back to slow tokenizer. error=%s',
                    pretrained_model,
                    exc,
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    pretrained_model,
                    trust_remote_code=trust_remote_code,
                    use_fast=False,
                )
            else:
                raise

    if getattr(tokenizer, 'pad_token_id', None) is None:
        if getattr(tokenizer, 'eos_token_id', None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif getattr(tokenizer, 'unk_token_id', None) is not None:
            tokenizer.pad_token = tokenizer.unk_token
    log.info(
        'Loaded tokenizer: class=%s, is_fast=%s',
        tokenizer.__class__.__name__,
        getattr(tokenizer, 'is_fast', False),
    )
    return tokenizer


def _pretokenize_texts(texts, tokenizer, pretrained_model, max_length, batch_size=256):
    encoded_samples = []
    decoder_style = _is_decoder_style_model(pretrained_model)

    for start_idx in range(0, len(texts), batch_size):
        batch_texts = [_sanitize_text_for_tokenization(text) for text in texts[start_idx:start_idx + batch_size]]
        parsed_pairs = [_split_premise_and_hypothesis(text) for text in batch_texts]
        use_pair_encoding = (
            all(hypothesis is not None for _, hypothesis in parsed_pairs)
            and not decoder_style
        )

        # Decoder-style tokenizers are the unstable path in the current environment.
        # Tokenize them one sample at a time to avoid native tokenizer aborts on batched encode.
        if decoder_style:
            for text in batch_texts:
                sample_encoding = tokenizer(
                    text,
                    padding=False,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                )
                sample_encoding = dict(sample_encoding)
                sample_encoding.pop('token_type_ids', None)
                sample = {}
                for key, value in sample_encoding.items():
                    if hasattr(value, 'tolist'):
                        value = value.tolist()
                    else:
                        value = list(value)
                    sample[key] = value
                encoded_samples.append(sample)
            continue

        if use_pair_encoding:
            premises = [premise for premise, _ in parsed_pairs]
            hypotheses = [hypothesis for _, hypothesis in parsed_pairs]
            batch_encoding = tokenizer(
                premises,
                hypotheses,
                padding=False,
                truncation='only_first',
                max_length=max_length,
                return_attention_mask=True,
            )
        else:
            batch_encoding = tokenizer(
                batch_texts,
                padding=False,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
            )

        batch_encoding = dict(batch_encoding)
        batch_encoding.pop('token_type_ids', None)

        batch_size_curr = len(batch_texts)
        for sample_idx in range(batch_size_curr):
            sample = {}
            for key, values in batch_encoding.items():
                value = values[sample_idx]
                if hasattr(value, 'tolist'):
                    value = value.tolist()
                else:
                    value = list(value)
                sample[key] = value
            encoded_samples.append(sample)

    return encoded_samples


def get_model(pretrained_model, clf, num_labels=None, dropout_rate=None, label_names=None,
              trust_remote_code=False, use_lora=False, lora_r=8, lora_alpha=16,
              lora_dropout=0.05, lora_target_modules=None, gradient_checkpointing=False,
              torch_dtype='auto', attn_implementation='auto',
              device_map=None, max_memory=None, low_cpu_mem_usage=None):
    trust_remote_code = _should_trust_remote_code(pretrained_model, trust_remote_code)
    model_dtype = _resolve_torch_dtype(torch_dtype)
    common_model_kwargs = {
        'trust_remote_code': trust_remote_code,
    }
    if model_dtype is not None:
        common_model_kwargs['torch_dtype'] = model_dtype
    if attn_implementation not in [None, 'auto']:
        common_model_kwargs['attn_implementation'] = attn_implementation
    if device_map is not None:
        common_model_kwargs['device_map'] = device_map
    if max_memory is not None:
        common_model_kwargs['max_memory'] = max_memory
    if low_cpu_mem_usage is not None:
        common_model_kwargs['low_cpu_mem_usage'] = low_cpu_mem_usage

    if clf in ['binary', 'categorical']:
        from transformers import AutoConfig
        from transformers import AutoModelForSequenceClassification
        config = AutoConfig.from_pretrained(
            pretrained_model,
            trust_remote_code=trust_remote_code
        )
        original_num_labels = getattr(config, 'num_labels', None)

        if num_labels is not None:
            config.num_labels = num_labels

        if dropout_rate is not None:
            for attr_name in ['classifier_dropout', 'hidden_dropout_prob', 'attention_probs_dropout_prob', 'hidden_dropout']:
                if hasattr(config, attr_name):
                    setattr(config, attr_name, dropout_rate)

        id2label, label2id = _get_label_dicts(label_names)
        if id2label is not None and label2id is not None:
            config.id2label = id2label
            config.label2id = label2id

        if attn_implementation not in [None, 'auto']:
            setattr(config, 'attn_implementation', attn_implementation)
            setattr(config, '_attn_implementation', attn_implementation)

        if gradient_checkpointing and hasattr(config, 'use_cache'):
            config.use_cache = False

        model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_model,
            config=config,
            **common_model_kwargs,
            ignore_mismatched_sizes=original_num_labels is not None and num_labels is not None and original_num_labels != num_labels)
    else:
        if pretrained_model in ['bert-base-cased', 'bert-base-uncased', 'bert-large-cased', 'bert-large-uncased', 'allenai/scibert_scivocab_uncased']:
            from transformers import BertModel
            model = BertModel.from_pretrained(
                pretrained_model)
        elif pretrained_model in ['roberta-base', 'roberta-large']:
            from transformers import RobertaModel
            model = RobertaModel.from_pretrained(pretrained_model)
        elif pretrained_model == 'allenai/longformer-base-4096':
            from transformers import LongformerModel
            model = LongformerModel.from_pretrained(pretrained_model)
        elif pretrained_model in ['microsoft/deberta-v3-large', 'roberta-large-mnli', 'textattack/bert-base-uncased-MNLI', 'madlag/bert-large-uncased-mnli', 'sileod/roberta-base-mnli']:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(pretrained_model,
                                              num_labels=num_labels,
                                              **common_model_kwargs,
                                              output_attentions=False,
                                              output_hidden_states=False,)
        else:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(pretrained_model,
                                              num_labels=num_labels,
                                              **common_model_kwargs,
                                              output_attentions=False,
                                              output_hidden_states=False,)

    if gradient_checkpointing:
        _enable_gradient_checkpointing(model)

    if use_lora:
        model = _wrap_model_with_lora(
            model,
            pretrained_model,
            clf,
            lora_r,
            lora_alpha,
            lora_dropout,
            lora_target_modules,
        )
    return model


def _get_module_list(args, output_dim=2):
    modules = []
    for idx, hidden_dim in enumerate(args.hidden_dim_curr):
        if idx == 0:
            # print(args.feature_size, type(args.feature_size))
            # print(args.num_numeric_features, type(args.num_numeric_features))
            # print(hidden_dim_curr)
            modules.append(torch.nn.Linear(args.feature_size +
                                           args.num_numeric_features, hidden_dim))
            # modules.append(torch.nn.ReLU())
        else:
            modules.append(torch.nn.Linear(
                args.hidden_dim_curr[idx-1], hidden_dim))
            # modules.append(torch.nn.ReLU())

    modules.append(torch.nn.Linear(args.hidden_dim_curr[-1], output_dim))
    return torch.nn.Sequential(*modules)


def read_optimizer(args, model, len_train_loader):
    args.optimizer_func, args.scheduler_func = None, None
    trainable_named_parameters = [
        (name, param) for name, param in model.named_parameters() if param.requires_grad
    ]
    if len(trainable_named_parameters) == 0:
        raise ValueError('No trainable parameters found. Check LoRA configuration or frozen parameters.')

    num_update_steps_per_epoch = max(
        1,
        (len_train_loader + getattr(args, 'gradient_accumulation_steps', 1) - 1) // getattr(args, 'gradient_accumulation_steps', 1)
    )
    optimizer_foreach = bool(getattr(args, 'optimizer_foreach', False))
    optimizer_fused = bool(getattr(args, 'optimizer_fused', False))
    if args.optimizer == 'adamw':
        from transformers import get_linear_schedule_with_warmup
        from torch.optim import AdamW
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [
                    p for n, p in trainable_named_parameters
                    if not any(nd in n for nd in no_decay)
                ],
                "weight_decay":
                args.weight_decay,
            },
            {
                "params": [
                    p for n, p in trainable_named_parameters
                    if any(nd in n for nd in no_decay)
                ],
                "weight_decay":
                0.0,
            },
        ]
        adamw_kwargs = {
            'lr': args.lr_curr,
            'eps': args.adamw_epsilon,
        }
        try:
            args.optimizer_func = AdamW(
                optimizer_grouped_parameters,
                foreach=optimizer_foreach,
                fused=optimizer_fused,
                **adamw_kwargs,
            )
        except TypeError:
            # Older torch builds may not support foreach/fused kwargs.
            args.optimizer_func = AdamW(
                optimizer_grouped_parameters,
                **adamw_kwargs,
            )
        args.scheduler_func = get_linear_schedule_with_warmup(
            args.optimizer_func,
            num_warmup_steps=args.adamw_warmup_steps,
            num_training_steps=num_update_steps_per_epoch * args.n_epochs
        )
    elif args.optimizer == 'adam':
        adam_kwargs = {
            'lr': args.lr_curr,
        }
        try:
            args.optimizer_func = torch.optim.Adam(
                [param for _, param in trainable_named_parameters],
                foreach=optimizer_foreach,
                fused=optimizer_fused,
                **adam_kwargs,
            )
        except TypeError:
            args.optimizer_func = torch.optim.Adam(
                [param for _, param in trainable_named_parameters],
                **adam_kwargs,
            )
    elif args.optimizer == 'rmsprop':
        args.optimizer_func = torch.optim.RMSprop(
            params=[param for _, param in trainable_named_parameters],
            lr=args.lr_curr
        )
    elif args.optimizer == 'sgd':
        args.optimizer_func = torch.optim.SGD(
            [param for _, param in trainable_named_parameters],
            lr=args.lr_curr,
            momentum=0.9,
            weight_decay=args.weight_decay,
            # weight_decay=0.2, #l2 regularization
        )
        args.scheduler_func = torch.optim.lr_scheduler.ReduceLROnPlateau(
            args.optimizer_func,
            "min",
            factor=0.1,
            patience=5,
            threshold=0.0001,
            min_lr=0,
            eps=1e-08,
        )
    else:
        raise NotImplementedError
    return args


def get_class_weight(weight_input, class_dict):
    if weight_input == 'automatic':
        weight = torch.tensor([1/item[1] for item in class_dict], dtype=torch.float)
    else:
        weight = torch.tensor([float(item)
                               for item in weight_input.split(',')], dtype=torch.float)
    log.info('Class weights:')
    log.info(weight)
    return weight


class Dataset(torch.utils.data.Dataset):
    def __init__(self, data, args, tokenizer=None):
        self.args = args
        self.texts = data[args.text_col].to_list()  # text
        if args.num_numeric_features > 0:
            for col in args.numeric_features_col:
                setattr(self, f'numeric_{col}', data[col].to_list())

        self.y = data[args.y_col].to_list()
        self.use_tokenized_cache = bool(tokenizer is not None and getattr(args, 'cache_tokenization', True))
        self.cached_tokenized_inputs = None
        if self.use_tokenized_cache:
            tokenization_start = time.perf_counter()
            self.cached_tokenized_inputs = _pretokenize_texts(
                self.texts,
                tokenizer,
                args.pretrained_model,
                args.max_length,
                batch_size=max(1, int(getattr(args, 'tokenization_batch_size', 256))),
            )
            log.info(
                'Pretokenized %s samples for `%s` in %.4fs.',
                len(self.texts),
                args.text_col,
                time.perf_counter() - tokenization_start,
            )

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = str(self.texts[index])

        y = self.y[index]

        if self.args.num_numeric_features > 0:
            num_features = []
            for col in self.args.numeric_features_col:
                attrib = getattr(self, f'numeric_{col}')
                num_features.append(attrib[index])
            if self.use_tokenized_cache:
                return {
                    'tokenized_inputs': self.cached_tokenized_inputs[index],
                    'label': y,
                    'index': index,
                    'numeric_features': num_features,
                    'text': text,
                }
            return text, y, index, num_features

        if self.use_tokenized_cache:
            return {
                'tokenized_inputs': self.cached_tokenized_inputs[index],
                'label': y,
                'index': index,
                'numeric_features': None,
                'text': text,
            }

        return text, y, index


class CachedTokenizedCollator:
    def __init__(self, tokenizer, args):
        self.tokenizer = tokenizer
        self.args = args

    def __call__(self, batch):
        # Avoid tokenizer.pad() in DataLoader workers; the native tokenizer backend
        # is the unstable part for decoder-style models in the current environment.
        tokenized_inputs = self._pad_tokenized_inputs(
            [item['tokenized_inputs'] for item in batch]
        )
        labels_dtype = torch.float32 if self.args.output_type == 'real' else torch.long
        labels = torch.tensor([item['label'] for item in batch], dtype=labels_dtype)
        indices = torch.tensor([item['index'] for item in batch], dtype=torch.long)
        texts = [item['text'] for item in batch]

        numeric_features = None
        if self.args.num_numeric_features > 0:
            numeric_features = torch.tensor(
                [item['numeric_features'] for item in batch],
                dtype=torch.float32,
            )

        return {
            'tokenized_inputs': tokenized_inputs,
            'labels': labels,
            'indices': indices,
            'numeric_features': numeric_features,
            'texts': texts,
        }

    def _pad_tokenized_inputs(self, encoded_samples):
        if len(encoded_samples) == 0:
            return {}

        pad_token_id = getattr(self.tokenizer, 'pad_token_id', 0)
        if pad_token_id is None:
            pad_token_id = 0

        padded = {}
        sample_keys = set()
        for sample in encoded_samples:
            sample_keys.update(sample.keys())

        for key in sorted(sample_keys):
            values = [sample.get(key, []) for sample in encoded_samples]
            normalized_values = []
            max_length = 0
            for value in values:
                if isinstance(value, torch.Tensor):
                    value = value.tolist()
                else:
                    value = list(value)
                normalized_values.append(value)
                if len(value) > max_length:
                    max_length = len(value)

            if key == 'input_ids':
                pad_value = pad_token_id
            elif key == 'attention_mask':
                pad_value = 0
            else:
                pad_value = 0

            padded[key] = torch.tensor(
                [
                    value + [pad_value] * (max_length - len(value))
                    for value in normalized_values
                ],
                dtype=torch.long,
            )

        return padded


class Model(torch.nn.Module):
    def __init__(self, args):
        super(Model, self).__init__()
        self.args = args
        self.bert_model = get_model(
            args.pretrained_model,
            args.output_type,
            args.num_classes,
            args.dropout_rate_curr,
            args.label_names,
            args.trust_remote_code,
            getattr(args, 'use_lora', False),
            getattr(args, 'lora_r', 8),
            getattr(args, 'lora_alpha', 16),
            getattr(args, 'lora_dropout', 0.05),
            getattr(args, 'lora_target_modules', None),
            getattr(args, 'gradient_checkpointing', False),
            getattr(args, 'torch_dtype', 'auto'),
            getattr(args, 'attn_implementation', 'auto'),
        )
        self.drop = torch.nn.Dropout(p=args.dropout_rate_curr)

        if args.pretrained_model == 'allenai/scibert_scivocab_uncased':
            for name, param in self.bert_model.named_parameters():
                # specify which layer to learn
                if not ('model.pooler' in name or 'encoder.layer.11' in name or 'encoder.layer.10' in name or 'encoder.layer.9' in name):
                    param.requires_grad = False

        if args.hidden_dim_curr is None:
            self.l1 = torch.nn.Linear(
                args.feature_size+args.num_numeric_features, 1)
            # args.feature_size+args.num_numeric_features, args.num_classes)
        else:
            self.l1 = _get_module_list(args, output_dim=1)
            # self.l1 = _get_module_list(args, output_dim=args.num_classes)

    def forward(self, tokenized_inputs, numeric_features=None):
        text_rep = self.drop(_pool_sequence_output(self.bert_model(**tokenized_inputs)))
        # log.info(text_rep.shape)
        if numeric_features is not None:
            text_rep = torch.cat((text_rep, numeric_features), dim=1)

        # out = F.relu(self.l1(text_rep))
        out = self.l1(text_rep)
        # log.info(out.shape)
        # out = self.l2(out)

        return out


class DfModel():
    def __init__(self, args, get_df=True):
        log.info('DfModel class initialization')
        log.info(locals())
        self.args = args
        self.set_seed(args.seed)
        if get_df:
            self.get_df(args.dataset_df_path)

    def set_seed(self, seed=42):
        log.info('DfModel set_seed..')
        self.seed = seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def get_df(self, path=None, path_train=None, path_val=None, path_test=None):
        log.info('DfModel get_df..')
        if path is not None:
            # load all data and then call get_df_split to obtain data splits
            self.df = _load_dataset_dataframe(path, self.args)
            # self.get_df_split()
        else:
            # load splited data
            self.df_train = _load_dataset_dataframe(path_train, self.args)
            self.df_val = _load_dataset_dataframe(path_val, self.args)
            self.df_test = _load_dataset_dataframe(path_test, self.args)

    def get_df_split(self, split_portion=[0.8, 0.1]):
        log.info('DfModel get_df_split..')
        assert sum(split_portion) <= 1
        self.df_train, self.df_test = _train_test_split_df(
            self.df, test_size=1-split_portion[0], random_state=self.seed)
        self.df_val, self.df_test = _train_test_split_df(
            self.df_test, test_size=(1-split_portion[1]-split_portion[0])/(1-split_portion[0]), random_state=self.seed)
        del self.df

    def set_device(self):
        log.info('DfModel set_device..')
        if self.args.device == 'flexible':
            # flexible choose
            use_cuda = torch.cuda.is_available()
            self.device = torch.device("cuda" if use_cuda else "cpu")
        elif self.args.device == 'cpu':
            # only cpu
            use_cuda = False
            self.device = torch.device('cpu')
        else:
            if 'cuda' in self.args.device and not torch.cuda.is_available():
                raise ValueError(f'CUDA device requested but CUDA is not available: {self.args.device}')
            self.device = torch.device(self.args.device)

    def _get_amp_context(self):
        use_amp = (
            self.device.type == 'cuda'
            and getattr(self.args, 'use_amp', False)
        )
        amp_dtype = _resolve_amp_dtype(getattr(self.args, 'torch_dtype', None))
        if not use_amp or amp_dtype is None:
            return False, None
        return True, amp_dtype

    def _refresh_model_device_info(self):
        self.model_parallel_active = _uses_hf_model_parallel(self.model)
        if self.model_parallel_active:
            self.model_input_device = _infer_model_input_device(self.model)
            self.model_output_device = _infer_model_output_device(self.model)
        else:
            self.model_input_device = self.device
            self.model_output_device = self.device
        log.info(
            'Model device placement: model_parallel_active=%s, input_device=%s, output_device=%s',
            self.model_parallel_active,
            self.model_input_device,
            self.model_output_device,
        )

    def _log_non_finite_batch(self, stage, iter_idx, loss, model_output, label):
        loss_value = loss.detach().float().item() if isinstance(loss, torch.Tensor) and loss.numel() == 1 else loss
        log.warning(
            f'Non-finite loss detected during {stage} at iteration {iter_idx}. '
            f'loss={loss_value}, logits={_tensor_stats(model_output)}, labels={_tensor_stats(label)}'
        )

    def _align_loss_to_output_device(self, model_output):
        if not isinstance(model_output, torch.Tensor):
            return
        loss_f = getattr(self, 'loss_f', None)
        if not isinstance(loss_f, torch.nn.Module):
            return

        target_device = model_output.device
        current_device = None
        for tensor in list(loss_f.parameters()) + list(loss_f.buffers()):
            current_device = tensor.device
            break
        if current_device is not None and current_device != target_device:
            self.loss_f = loss_f.to(target_device)
            self.model_output_device = target_device
            log.info(
                'Moved loss function from %s to %s to match current model logits.',
                current_device,
                target_device,
            )

    def _validate_class_labels(self):
        if self.args.output_type not in ['binary', 'categorical']:
            return

        expected_num_labels = 2 if self.args.output_type == 'binary' else self.args.num_classes
        observed_labels = sorted(pd.Series(self.df_train[self.args.y_col]).dropna().astype(int).unique().tolist())
        unexpected_labels = [
            label for label in observed_labels
            if label < 0 or label >= expected_num_labels
        ]
        if unexpected_labels:
            raise ValueError(
                f'Unexpected labels found in training data: {unexpected_labels}. '
                f'Expected labels to be in [0, {expected_num_labels - 1}].'
            )

    def get_dataloader(self):
        log.info('DfModel get_dataloader..')
        if self.args.dataset_class_dir is None:
            DatasetClass = Dataset
            dataset_kwargs = {'tokenizer': self.tokenizer}
        else:
            import importlib.util
            import sys
            spec = importlib.util.spec_from_file_location(
                "module.name", self.args.dataset_class_dir)
            module = importlib.util.module_from_spec(spec)
            sys.modules["module.name"] = module
            spec.loader.exec_module(module)
            DatasetClass = getattr(module, self.args.dataset_class_name)
            dataset_kwargs = {}

        self.train_data = DatasetClass(self.df_train, self.args, **dataset_kwargs)
        self.val_data = DatasetClass(self.df_val, self.args, **dataset_kwargs)
        self.test_data = DatasetClass(self.df_test, self.args, **dataset_kwargs)

        num_workers = max(0, int(getattr(self.args, 'dataloader_num_workers', 0)))
        pin_memory = bool(getattr(self.args, 'pin_memory', False) and self.device.type == 'cuda')
        persistent_workers = bool(
            getattr(self.args, 'persistent_workers', False) and num_workers > 0
        )
        causal_graph_active = bool(getattr(self.args, 'heads_save_path', None)) and not getattr(
            self.args, 'disable_causal_graph', False
        )
        if causal_graph_active:
            # Causal-graph precise fine-tuning uses custom gradient hooks and is
            # prone to native instability under aggressive DataLoader settings.
            # Keep host->device input staging conservative to avoid segfaults.
            if num_workers > 0:
                log.warning(
                    'Causal-graph mode: forcing DataLoader num_workers to 0 for stability.'
                )
            if pin_memory:
                log.warning(
                    'Causal-graph mode: disabling DataLoader pin_memory for stability.'
                )
            num_workers = 0
            pin_memory = False
            persistent_workers = False
        if _is_decoder_style_model(self.args.pretrained_model) and num_workers > 0:
            log.warning(
                'Decoder-style model detected; forcing DataLoader workers to 0 '
                'to avoid tokenizer/fork instability in worker processes.'
            )
            num_workers = 0
            persistent_workers = False

        train_dataloader_params = dict(self.dataloader_params)
        eval_dataloader_params = dict(self.dataloader_params)
        for dataloader_params in (train_dataloader_params, eval_dataloader_params):
            dataloader_params['num_workers'] = num_workers
            dataloader_params['pin_memory'] = pin_memory
            if num_workers > 0:
                dataloader_params['persistent_workers'] = persistent_workers
        eval_dataloader_params['shuffle'] = False
        if getattr(self.train_data, 'use_tokenized_cache', False):
            collator = CachedTokenizedCollator(self.tokenizer, self.args)
            train_dataloader_params['collate_fn'] = collator
            eval_dataloader_params['collate_fn'] = collator

        log.info(
            'DataLoader settings: num_workers=%s, pin_memory=%s, persistent_workers=%s',
            num_workers,
            pin_memory,
            persistent_workers,
        )

        self.train_loader = torch.utils.data.DataLoader(
            self.train_data, **train_dataloader_params)

        # help to store csv file in order
        self.val_loader = torch.utils.data.DataLoader(
            self.val_data, **eval_dataloader_params)
        self.test_loader = torch.utils.data.DataLoader(
            self.test_data, **eval_dataloader_params)

    def get_model(self):
        log.info('DfModel get_model..')
        model_parallel_kwargs = _build_model_parallel_kwargs(self.args)
        if model_parallel_kwargs:
            log.info(
                'Loading backbone with two-GPU model-parallel placement: strategy=%s, devices=%s, max_memory=%s',
                getattr(self.args, 'multi_gpu_strategy', 'none'),
                _resolve_multi_gpu_device_ids(self.args),
                model_parallel_kwargs.get('max_memory'),
            )
        if self.args.output_type in ['binary', 'categorical']:
            causal_graph_active = bool(getattr(self.args, 'heads_save_path', None)) and not getattr(
                self.args, 'disable_causal_graph', False
            )
            apply_lora = False
            if getattr(self.args, 'use_lora', False):
                log.info('our_method_mistral disables LoRA; loading a standard trainable backbone instead.')
            self.model = get_model(
                self.args.pretrained_model,
                self.args.output_type,
                self.args.num_classes,
                self.args.dropout_rate_curr,
                self.args.label_names,
                self.args.trust_remote_code,
                apply_lora,
                getattr(self.args, 'lora_r', 8),
                getattr(self.args, 'lora_alpha', 16),
                getattr(self.args, 'lora_dropout', 0.05),
                getattr(self.args, 'lora_target_modules', None),
                getattr(self.args, 'gradient_checkpointing', False),
                getattr(self.args, 'torch_dtype', 'auto'),
                getattr(self.args, 'attn_implementation', 'auto'),
                model_parallel_kwargs.get('device_map'),
                model_parallel_kwargs.get('max_memory'),
                model_parallel_kwargs.get('low_cpu_mem_usage'),
            )
            if causal_graph_active:
                self.model = register_causal_graph_hooks_for_training(self.model, self.args)
        else:
            self.model = Model(self.args)

        if hasattr(self, 'tokenizer') and getattr(self.tokenizer, 'pad_token_id', None) is not None:
            if getattr(self.model.config, 'pad_token_id', None) is None:
                self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self._refresh_model_device_info()

    def get_tokenizer(self):
        log.info('DfModel get_tokenizer..')
        self.tokenizer = get_tokenizer(
            self.args.pretrained_model,
            self.args.trust_remote_code,
            getattr(self.args, 'tokenizer_use_fast', True),
        )
        if _is_decoder_style_model(self.args.pretrained_model):
            log.info(
                'Decoder tokenizer initialized: class=%s, is_fast=%s, backend_mode=%s',
                self.tokenizer.__class__.__name__,
                getattr(self.tokenizer, 'is_fast', False),
                getattr(self.tokenizer, '_decoder_backend_mode', 'unknown'),
            )

    def tokenize_batch(self, texts):
        texts = [_sanitize_text_for_tokenization(text) for text in texts]
        decoder_style = _is_decoder_style_model(self.args.pretrained_model)
        if decoder_style:
            encoded_samples = []
            for text in texts:
                sample_encoding = self.tokenizer(
                    text,
                    padding=False,
                    truncation=True,
                    max_length=self.args.max_length,
                    return_attention_mask=True,
                )
                sample_encoding = dict(sample_encoding)
                sample_encoding.pop('token_type_ids', None)
                encoded_samples.append(sample_encoding)
            tokenized = self.tokenizer.pad(
                encoded_samples,
                padding=True,
                return_tensors='pt',
            )
        else:
            parsed_pairs = [_split_premise_and_hypothesis(text) for text in texts]
            use_pair_encoding = (
                all(hypothesis is not None for _, hypothesis in parsed_pairs)
                and not decoder_style
            )

            if use_pair_encoding:
                premises = [premise for premise, _ in parsed_pairs]
                hypotheses = [hypothesis for _, hypothesis in parsed_pairs]
                tokenized = self.tokenizer(
                    premises,
                    hypotheses,
                    padding=True,
                    return_tensors='pt',
                    truncation='only_first',
                    max_length=self.args.max_length
                )
            else:
                tokenized = self.tokenizer(
                    texts,
                    padding=True,
                    return_tensors='pt',
                    truncation=True,
                    max_length=self.args.max_length
                )

        if decoder_style and 'token_type_ids' in tokenized:
            tokenized.pop('token_type_ids')

        normalized = {}
        for key, value in tokenized.items():
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            normalized[key] = value.contiguous()
        return normalized

    def _move_tokenized_inputs_to_device(self, tokenized_inputs):
        target_device = getattr(self, 'model_input_device', self.device)
        moved = {}
        for key, value in tokenized_inputs.items():
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            if not value.is_contiguous():
                value = value.contiguous()
            non_blocking = bool(
                isinstance(target_device, torch.device)
                and target_device.type == 'cuda'
                and value.device.type == 'cpu'
                and value.is_pinned()
            )
            moved[key] = value.to(target_device, non_blocking=non_blocking)
        return moved

    def _unpack_batch(self, bundle):
        if isinstance(bundle, dict) and 'tokenized_inputs' in bundle:
            tokenized_inputs = self._move_tokenized_inputs_to_device(bundle['tokenized_inputs'])
            numeric = bundle.get('numeric_features')
            if numeric is not None:
                numeric = numeric.contiguous().to(getattr(self, 'model_input_device', self.device), non_blocking=False)
            return (
                list(bundle.get('texts', [])),
                bundle['labels'],
                bundle['indices'],
                numeric,
                tokenized_inputs,
            )

        texts = list(bundle[0])
        label = bundle[1]
        index = bundle[2]
        numeric = bundle[3] if self.args.num_numeric_features > 0 else None
        if not getattr(self, '_logged_live_tokenization_warning', False):
            log.warning(
                'Falling back to live tokenization inside the training loop. '
                'This is slower and less stable than the cached-tokenization path.'
            )
            self._logged_live_tokenization_warning = True
        if numeric is not None:
            numeric = torch.stack(numeric).permute(1, 0).float().contiguous().to(
                getattr(self, 'model_input_device', self.device),
                non_blocking=False
            )
        tokenized_inputs = self._move_tokenized_inputs_to_device(self.tokenize_batch(texts))
        return texts, label, index, numeric, tokenized_inputs

    def eval(self, split='val', store_csv=True, report_analysis=True):
        log.info('DfModel eval..')
        if split == 'train':
            dataloader = self.train_loader
        elif split == 'val':
            dataloader = self.val_loader
        elif split == 'test':
            dataloader = self.test_loader
        else:
            raise ValueError(f'Unsupported split: {split}')
        loss_list = []
        correct_predictions = 0
        predictions = []
        truth_labels = []
        amp_enabled, amp_dtype = self._get_amp_context()

        if not getattr(self, 'model_parallel_active', False):
            self.model.to(self.device)
        # inspect store_csv
        if store_csv:
            if self.args.numeric_features_col is None:
                output_columns = ['data_index', 'y_truth', 'y_pred', self.args.text_col]
            else:
                output_columns = ['data_index', 'y_truth', 'y_pred', self.args.text_col, *self.args.numeric_features_col]
            output_rows = []

        cnt_batch = 0
        with torch.set_grad_enabled(False):
            for bundle in dataloader:
                texts, label, index, numeric, tokenized_inputs = self._unpack_batch(bundle)

                amp_context = (
                    torch.autocast(device_type='cuda', dtype=amp_dtype)
                    if amp_enabled else nullcontext()
                )
                with amp_context:
                    if self.args.output_type in ['binary', 'categorical']:
                        model_output = self.model(**tokenized_inputs).logits
                    else:
                        model_output = self.model(tokenized_inputs, numeric)

                if self.args.output_type in ['binary', 'categorical']:
                    label = label.long().to(model_output.device)
                    self._align_loss_to_output_device(model_output)
                    loss = self.loss_f(model_output.float(), label)
                    if not torch.isfinite(loss):
                        self._log_non_finite_batch(f'eval/{split}', cnt_batch + 1, loss, model_output, label)
                        if not getattr(self.args, 'skip_nonfinite_batches', True):
                            raise FloatingPointError(f'Non-finite evaluation loss detected on split={split}.')
                        cnt_batch += 1
                        continue
                    loss_list.append(loss.item())
                    preds = torch.argmax(model_output.float(), dim=1)

                    preds_cpu = preds.detach().cpu()
                    label_cpu = label.detach().cpu()
                    correct_predictions += (preds_cpu == label_cpu).sum().item()
                    predictions.extend(preds_cpu.tolist())
                    truth_labels.extend(label_cpu.tolist())
                    preds = preds_cpu
                    label = label_cpu

                else:
                    label = label.float().reshape(-1, 1).to(model_output.device)
                    self._align_loss_to_output_device(model_output)
                    loss = self.loss_f(model_output.float(), label.float())
                    if not torch.isfinite(loss):
                        self._log_non_finite_batch(f'eval/{split}', cnt_batch + 1, loss, model_output, label)
                        if not getattr(self.args, 'skip_nonfinite_batches', True):
                            raise FloatingPointError(f'Non-finite evaluation loss detected on split={split}.')
                        cnt_batch += 1
                        continue
                    loss_list.append(loss.item())
                    preds = model_output.detach().float().cpu()
                    label_cpu = label.detach().cpu()
                    predictions.extend(preds.tolist())
                    truth_labels.extend(label_cpu.tolist())
                    label = label_cpu

                if store_csv:
                    # log.info(f'label shape {label.shape}, bundle shape {len(bundle)} {len(bundle[0])}, index shape {index.shape}, pred shape {preds.shape}')
                    for idx in range(len(index)):
                        output_dict = {}
                        output_dict['data_index'] = index[idx].item()
                        if self.args.output_type == 'binary' or self.args.output_type == 'categorical':
                            output_dict['y_truth'] = label[idx].item()
                            output_dict['y_pred'] = preds[idx].item()
                        else:
                            output_dict['y_truth'] = label[idx, 0].item()
                            output_dict['y_pred'] = preds[idx, 0].item()
                        output_dict[self.args.text_col] = texts[idx]
                        if self.args.numeric_features_col is not None:
                            for feature_idx, feature in enumerate(self.args.numeric_features_col):
                                output_dict[feature] = numeric[idx,
                                                               feature_idx].item()
                        output_rows.append(output_dict)

                    if cnt_batch % 1000 == 0:
                        pd.DataFrame(output_rows, columns=output_columns).to_csv(
                            f'{self.args.csv_output_path}'.replace('.csv', '_tmp.csv'), index=False)
                    # with open(f'{output_dir}eval_output.csv')

                cnt_batch += 1

        if store_csv:
            pd.DataFrame(output_rows, columns=output_columns).to_csv(
                f'{self.args.csv_output_path}', index=False)

        if report_analysis:
            if len(loss_list) == 0:
                raise FloatingPointError(f'All batches on split={split} produced non-finite loss.')
            if self.args.output_type == 'binary' or self.args.output_type == 'categorical':
                report = _classification_report(
                    truth_labels, predictions, digits=4)
                log.info(f'{split} classification report:')
                log.info(report)
            else:
                rmse_loss = RMSELoss(torch.tensor(predictions),
                                     torch.tensor(truth_labels))
                report = [
                    f'{split} RMSE loss: {rmse_loss}\nR2Score: {_r2_score(predictions, truth_labels)}']
                log.info(report)
            return report, loss_list, correct_predictions

    def train(self,
              epochs, params_str):
        log.info('DfModel train..')

        history = {'train_report': [], 'train_loss': [],
                   'val_report': [], 'val_loss': []}
        if self.args.output_type != 'real':
            best_acc = 0
        else:
            best_acc = 100
        best_history = history.copy()
        train_loss_all_list = []
        grad_accum_steps = max(1, getattr(self.args, 'gradient_accumulation_steps', 1))
        grad_clip_norm = float(getattr(self.args, 'grad_clip_norm', 0.0))
        causal_graph_active = bool(getattr(self.args, 'heads_save_path', None)) and not getattr(
            self.args, 'disable_causal_graph', False
        )
        if causal_graph_active:
            log.info(
                'Causal-graph precise fine-tuning is active; forcing the stable path: '
                'no DataParallel, gradient checkpointing disabled.'
            )
            self.args.dataparallel = False
            self.args.gradient_checkpointing = False
        amp_enabled, amp_dtype = self._get_amp_context()
        scaler_enabled = amp_enabled and amp_dtype == torch.float16
        if scaler_enabled and _has_non_fp32_trainable_parameters(self.model):
            log.warning(
                'Detected non-float32 trainable parameters; disabling GradScaler to avoid unscale FP16 gradients.'
            )
            scaler_enabled = False
        try:
            scaler = torch.amp.GradScaler('cuda', enabled=scaler_enabled)
        except (AttributeError, TypeError):
            scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)
        train_runtime_start = time.perf_counter()
        total_seen_samples = 0
        total_seen_tokens = 0
        optimizer_step_count = 0
        trainable_named_parameters = _trainable_named_parameters(self.model)
        rollback_nonfinite_updates = bool(getattr(self.args, 'rollback_nonfinite_updates', True))
        nonfinite_lr_decay = float(getattr(self.args, 'nonfinite_lr_decay', 0.5))
        max_snapshot_gib = float(getattr(self.args, 'max_trainable_snapshot_gib', 8.0))
        trainable_snapshot_gib = _estimate_parameter_snapshot_gib(trainable_named_parameters)
        last_good_trainable_state = None
        if rollback_nonfinite_updates:
            if trainable_snapshot_gib <= max_snapshot_gib:
                last_good_trainable_state = _snapshot_trainable_parameters(trainable_named_parameters)
                log.info(
                    'Enabled non-finite update rollback for %s trainable tensors (snapshot %.2f GiB).',
                    len(trainable_named_parameters),
                    trainable_snapshot_gib,
                )
            else:
                rollback_nonfinite_updates = False
                log.warning(
                    'Disabled non-finite update rollback because trainable snapshot would be %.2f GiB '
                    '(limit %.2f GiB).',
                    trainable_snapshot_gib,
                    max_snapshot_gib,
                )

        if self.args.dataparallel:
            log.info(f"Let's use {torch.cuda.device_count()} GPUs!")
            self.model = torch.nn.DataParallel(self.model)
            self.model.to(self.device)
            self._refresh_model_device_info()
        else:
            if getattr(self, 'model_parallel_active', False):
                log.info(
                    'Using HuggingFace model-parallel placement across GPUs: input_device=%s, output_device=%s',
                    self.model_input_device,
                    self.model_output_device,
                )
            elif causal_graph_active and torch.cuda.device_count() > 1:
                log.info(
                    'Multiple CUDA devices are visible, but causal-graph precise fine-tuning keeps DataParallel disabled '
                    'to avoid backward-time segfaults from custom gradient hooks; use model-parallel instead.'
                )
            log.info(f"Let's use {torch.cuda.device_count()} GPU..")
            if not getattr(self, 'model_parallel_active', False):
                self.model.to(self.device)

        for epoch in range(epochs):
            log.info(f'Epoch {epoch+1}/{epochs}')
            log.info('-' * 10)
            train_loss_list = []

            self.model.train()
            correct_predictions = 0
            predictions = []
            truth_labels = []
            iter = 0

            with torch.set_grad_enabled(True):
                self.optimizer.zero_grad(set_to_none=True)
                for bundle in self.train_loader:
                    texts, label, index, numeric, tokenized_inputs = self._unpack_batch(bundle)
                    iter += 1
                    total_seen_samples += int(len(texts))
                    attention_mask = tokenized_inputs.get('attention_mask')
                    if attention_mask is not None:
                        total_seen_tokens += int(attention_mask.sum().item())
                    else:
                        total_seen_tokens += int(tokenized_inputs['input_ids'].numel())

                    amp_context = (
                        torch.autocast(device_type='cuda', dtype=amp_dtype)
                        if amp_enabled else nullcontext()
                    )
                    with amp_context:
                        if self.args.output_type in ['binary', 'categorical']:
                            model_output = self.model(**tokenized_inputs).logits
                        else:
                            model_output = self.model(tokenized_inputs, numeric)

                    if self.args.output_type == 'binary' or self.args.output_type == 'categorical':
                        label = label.long().to(model_output.device)
                        self._align_loss_to_output_device(model_output)
                        loss = self.loss_f(model_output.float(), label)
                        if not torch.isfinite(loss):
                            self._log_non_finite_batch('train', iter, loss, model_output, label)
                            if last_good_trainable_state is not None:
                                restored = _restore_trainable_parameters(
                                    trainable_named_parameters,
                                    last_good_trainable_state,
                                )
                                _clear_optimizer_state(self.optimizer, trainable_named_parameters)
                                new_lrs = _scale_optimizer_learning_rates(
                                    self.optimizer,
                                    nonfinite_lr_decay,
                                    self.scheduler,
                                )
                                log.warning(
                                    'Restored %s trainable tensors from the last finite state after non-finite logits/loss; '
                                    'optimizer state cleared; new lr=%s.',
                                    restored,
                                    new_lrs,
                                )
                            self.optimizer.zero_grad(set_to_none=True)
                            if self.device.type == 'cuda':
                                torch.cuda.empty_cache()
                            if not getattr(self.args, 'skip_nonfinite_batches', True):
                                raise FloatingPointError('Non-finite training loss detected.')
                            continue
                        train_loss_list.append(loss.item())
                        preds = torch.argmax(model_output.float(), dim=1)
                        preds_cpu = preds.detach().cpu()
                        label_cpu = label.detach().cpu()
                        correct_predictions += (preds_cpu == label_cpu).sum().item()
                        predictions.extend(preds_cpu.tolist())
                        truth_labels.extend(label_cpu.tolist())

                    else:
                        label = label.float().reshape(-1, 1).to(model_output.device)
                        self._align_loss_to_output_device(model_output)
                        loss = self.loss_f(model_output.float(), label.float())
                        if not torch.isfinite(loss):
                            self._log_non_finite_batch('train', iter, loss, model_output, label)
                            if last_good_trainable_state is not None:
                                restored = _restore_trainable_parameters(
                                    trainable_named_parameters,
                                    last_good_trainable_state,
                                )
                                _clear_optimizer_state(self.optimizer, trainable_named_parameters)
                                new_lrs = _scale_optimizer_learning_rates(
                                    self.optimizer,
                                    nonfinite_lr_decay,
                                    self.scheduler,
                                )
                                log.warning(
                                    'Restored %s trainable tensors from the last finite state after non-finite logits/loss; '
                                    'optimizer state cleared; new lr=%s.',
                                    restored,
                                    new_lrs,
                                )
                            self.optimizer.zero_grad(set_to_none=True)
                            if self.device.type == 'cuda':
                                torch.cuda.empty_cache()
                            if not getattr(self.args, 'skip_nonfinite_batches', True):
                                raise FloatingPointError('Non-finite training loss detected.')
                            continue
                        train_loss_list.append(loss.item())
                        preds = model_output.detach().float().cpu()
                        label_cpu = label.detach().cpu()
                        predictions.extend(preds.tolist())
                        truth_labels.extend(label_cpu.tolist())
        #                 log.info(model_output, label)
                    self.tmp_label = truth_labels
                    self.tmp_pred = predictions
                    if iter % self.args.iter_time_span == 0:
                        sample_window = self.args.iter_time_span * self.args.batch_size_curr
                        loss_window = train_loss_list[-self.args.iter_time_span:]
                        if len(loss_window) == 0 or len(truth_labels) == 0:
                            log.warning(
                                f'Iteration {iter}: no finite batches accumulated in the current logging window yet.'
                            )
                            continue
                        if self.args.output_type == 'binary' or self.args.output_type == 'categorical':
                            log.info(
                                f'Iteration {iter}: Training accuracy {_accuracy_score(truth_labels[-sample_window:], predictions[-sample_window:])}, Training loss {np.mean(loss_window)}')
                        else:
                            # log.info(f'predictions: {preds}')
                            # log.info(f'labels: {label}')
                            log.info(
                                f'labels of a batch: {truth_labels[-self.args.batch_size_curr:]}')
                            log.info(
                                f'predictions of a batch: {predictions[-self.args.batch_size_curr:]}')
                            log.info(
                                f'Iteration {iter}: Training R2Score {_r2_score(predictions[-sample_window:], truth_labels[-sample_window:])}, RMSE {RMSELoss(torch.tensor(truth_labels[-sample_window:]), torch.tensor(predictions[-sample_window:]))}, Training loss {np.mean(loss_window)}')
                        if getattr(self.args, 'save_every_log_checkpoint', False):
                            save_model_checkpoint(self.model, params_str, self.args)
                    scaled_loss = loss / grad_accum_steps
                    if scaler.is_enabled():
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    if iter % grad_accum_steps == 0 or iter == len(self.train_loader):
                        if scaler.is_enabled():
                            scaler.unscale_(self.optimizer)
                        bad_grad_names = _find_nonfinite_named_tensors(
                            trainable_named_parameters,
                            check_grad=True,
                        )
                        if bad_grad_names:
                            new_lrs = _scale_optimizer_learning_rates(
                                self.optimizer,
                                nonfinite_lr_decay,
                                self.scheduler,
                            )
                            log.warning(
                                'Skipping optimizer step at iteration %s because non-finite gradients were found in %s; '
                                'new lr=%s.',
                                iter,
                                bad_grad_names,
                                new_lrs,
                            )
                            self.optimizer.zero_grad(set_to_none=True)
                            if self.device.type == 'cuda':
                                torch.cuda.empty_cache()
                            continue
                        if grad_clip_norm > 0:
                            grad_norm = torch.nn.utils.clip_grad_norm_(
                                [param for param in self.model.parameters() if param.requires_grad],
                                grad_clip_norm
                            )
                            if not torch.isfinite(grad_norm):
                                new_lrs = _scale_optimizer_learning_rates(
                                    self.optimizer,
                                    nonfinite_lr_decay,
                                    self.scheduler,
                                )
                                log.warning(
                                    'Skipping optimizer step at iteration %s because grad_norm is non-finite: %s; '
                                    'new lr=%s.',
                                    iter,
                                    grad_norm,
                                    new_lrs,
                                )
                                self.optimizer.zero_grad(set_to_none=True)
                                if self.device.type == 'cuda':
                                    torch.cuda.empty_cache()
                                continue
                        step_snapshot = None
                        if rollback_nonfinite_updates:
                            step_snapshot = _snapshot_trainable_parameters(trainable_named_parameters)
                        if scaler.is_enabled():
                            scaler.step(self.optimizer)
                            scaler.update()
                        else:
                            self.optimizer.step()
                        bad_param_names = _find_nonfinite_named_tensors(trainable_named_parameters)
                        if bad_param_names:
                            restore_source = step_snapshot or last_good_trainable_state
                            restored = 0
                            if restore_source is not None:
                                restored = _restore_trainable_parameters(
                                    trainable_named_parameters,
                                    restore_source,
                                )
                            _clear_optimizer_state(self.optimizer, trainable_named_parameters)
                            new_lrs = _scale_optimizer_learning_rates(
                                self.optimizer,
                                nonfinite_lr_decay,
                                self.scheduler,
                            )
                            log.warning(
                                'Rolled back optimizer step at iteration %s because trainable parameters became '
                                'non-finite in %s; restored=%s; optimizer state cleared; new lr=%s.',
                                iter,
                                bad_param_names,
                                restored,
                                new_lrs,
                            )
                            self.optimizer.zero_grad(set_to_none=True)
                            if self.device.type == 'cuda':
                                torch.cuda.empty_cache()
                            continue
                        if rollback_nonfinite_updates:
                            last_good_trainable_state = _snapshot_trainable_parameters(trainable_named_parameters)
                        optimizer_step_count += 1
                        if (
                            self.scheduler is not None
                            and not isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
                        ):
                            self.scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)

                if len(train_loss_list) == 0:
                    raise FloatingPointError('All training batches produced non-finite loss.')
                train_loss_all_list.extend(train_loss_list)
                if self.args.output_type == 'binary' or self.args.output_type == 'categorical':
                    train_report = _classification_report(
                        truth_labels, predictions, digits=4)
                    log.info('Classification report:')
                    log.info(train_report)
                else:
                    rmse_loss = RMSELoss(torch.tensor(predictions),
                                         torch.tensor(truth_labels))
                    train_report = [
                        f'Training RMSE loss: {rmse_loss}\nR2Score: {_r2_score(predictions, truth_labels)}']
                    log.info(train_report)

            self.model.eval()
            val_report, val_loss_list, correct_predictions = self.eval(
                split='val', store_csv=False)
            val_loss_mean = float(np.mean(val_loss_list)) if len(val_loss_list) > 0 else float('inf')
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss_mean)

            history['train_report'].append(train_report)
            history['train_loss'].append(np.mean(train_loss_list))
            history['val_report'].append(val_report)
            history['val_loss'].append(val_loss_mean)

            if self.args.output_type != 'real':
                cur_acc = correct_predictions/len(self.val_data)
                if cur_acc > best_acc:
                    best_history = history.copy()
                    best_acc = cur_acc
                    if getattr(self.args, 'save_best_checkpoint', True):
                        save_model_checkpoint(self.model, f'{params_str}_tmp', self.args)
            else:
                if rmse_loss < best_acc:
                    best_history = history.copy()
                    best_acc = rmse_loss
                    if getattr(self.args, 'save_best_checkpoint', True):
                        save_model_checkpoint(self.model, f'{params_str}_tmp', self.args)

            self.eval(split='test')

        train_runtime_seconds = float(time.perf_counter() - train_runtime_start)
        samples_per_second = (
            float(total_seen_samples) / train_runtime_seconds
            if train_runtime_seconds > 0.0 else 0.0
        )
        tokens_per_second = (
            float(total_seen_tokens) / train_runtime_seconds
            if train_runtime_seconds > 0.0 else 0.0
        )
        steps_per_second = (
            float(optimizer_step_count) / train_runtime_seconds
            if train_runtime_seconds > 0.0 else 0.0
        )
        speed_50sam_per_sec = samples_per_second / 50.0
        avg_tokens_per_sample = (
            float(total_seen_tokens) / float(total_seen_samples)
            if total_seen_samples > 0 else 0.0
        )
        log.info('Training throughput summary:')
        log.info(
            'runtime=%.4fs, samples/s=%.4f, steps/s=%.4f, avg_tokens/sample=%.2f, tokens/s=%.4f',
            train_runtime_seconds,
            samples_per_second,
            steps_per_second,
            avg_tokens_per_sample,
            tokens_per_second,
        )
        log.info('Train Speed: %.4f (sam./sec)', samples_per_second)
        log.info('Train Speed: %.4f (50sam./sec)', speed_50sam_per_sec)
        return best_acc, best_history

    def grid_search(self):
        log.info('DfModel grid_search..')
        param_dict = {
            'batch_size': [int(item) for item in self.args.batch_size],
            'lr': [float(item) for item in self.args.lr],
            'dropout_rate': [float(item) for item in self.args.dropout_rate]
        }

        record_list = []
        if self.args.output_type != 'real':
            best_acc = 0
        else:
            best_acc = 100

        if self.args.output_type in ['binary', 'categorical']:
            # pass
            self._validate_class_labels()
            class_count = self.df_train[self.args.y_col].value_counts(
            ).to_dict()
            class_dict = sorted(class_count.items(), key=lambda item: item[0])
            log.info('Class labels distribution:')
            log.info(class_dict)
            if self.args.class_weight is not None:
                class_weight = get_class_weight(
                    self.args.class_weight,
                    class_dict
                )
            else:
                class_weight = None
        elif self.args.output_type == 'real':
            class_weight = None

        for dr in param_dict['dropout_rate']:
            for bs in param_dict['batch_size']:
                for lr in param_dict['lr']:
                    log.info(
                        f'----------------------------{bs}----{lr}----{dr}-----------------------------')
                    # parameters set
                    self.dataloader_params = {
                        'batch_size': bs,
                        'shuffle': True
                    }
                    self.get_dataloader()
                    self.args.dropout_rate_curr = dr

                    self.args.lr_curr = lr
                    self.args.batch_size_curr = bs
                    self.get_model()
                    log.info(self.model)
                    param_stats = _summarize_parameter_statistics(self.model)
                    log.info('Parameter statistics:')
                    log.info(
                        'total=%s, requires_grad=%s, frozen=%s, requires_grad_ratio=%.4f%%',
                        f"{param_stats['total_params']:,}",
                        f"{param_stats['requires_grad_params']:,}",
                        f"{param_stats['frozen_params']:,}",
                        param_stats['requires_grad_ratio'] * 100.0,
                    )
                    log.info(
                        'Note: requires_grad counts whole unfrozen tensors. It is not the same as '
                        'the number of parameter elements that actually receive non-zero updates under head-wise gradient masking.'
                    )
                    embed_tokens = getattr(getattr(_unwrap_parallel_model(self.model), 'model', None), 'embed_tokens', None)
                    embed_trainable = bool(
                        embed_tokens is not None
                        and hasattr(embed_tokens, 'weight')
                        and bool(getattr(embed_tokens.weight, 'requires_grad', False))
                    )
                    log.info('Embedding trainable: %s', embed_trainable)
                    effective_param_stats = _estimate_effective_trainable_parameter_statistics(
                        self.model,
                        self.args,
                    )
                    if effective_param_stats is not None:
                        log.info('Estimated actually-updated parameter elements (after head/MLP selection and gradient masking):')
                        log.info(
                            'estimated_updated=%s, estimated_updated_ratio=%.4f%%',
                            f"{effective_param_stats['effective_trainable_params']:,}",
                            effective_param_stats['effective_trainable_ratio'] * 100.0,
                        )
                        breakdown = effective_param_stats['effective_breakdown']
                        log.info(
                            'effective breakdown: score=%s, mlp=%s, '
                            'o_proj_weight=%s, o_proj_bias=%s, '
                            'q_proj_weight=%s, q_proj_bias=%s, '
                            'k_proj_weight=%s, k_proj_bias=%s, '
                            'v_proj_weight=%s, v_proj_bias=%s, '
                            'embed_tokens=%s, lm_head_weight=%s, lm_head_bias=%s',
                            f"{breakdown['score']:,}",
                            f"{breakdown['mlp']:,}",
                            f"{breakdown['o_proj_weight']:,}",
                            f"{breakdown['o_proj_bias']:,}",
                            f"{breakdown['q_proj_weight']:,}",
                            f"{breakdown['q_proj_bias']:,}",
                            f"{breakdown['k_proj_weight']:,}",
                            f"{breakdown['k_proj_bias']:,}",
                            f"{breakdown['v_proj_weight']:,}",
                            f"{breakdown['v_proj_bias']:,}",
                            f"{breakdown['embed_tokens']:,}",
                            f"{breakdown['lm_head_weight']:,}",
                            f"{breakdown['lm_head_bias']:,}",
                        )
                        for layer_record in effective_param_stats['per_layer_records']:
                            o_proj_effective = int(layer_record.get('o_proj_weight', 0)) + int(
                                layer_record.get('o_proj_bias', 0)
                            )
                            q_proj_effective = int(layer_record.get('q_proj_weight', 0)) + int(
                                layer_record.get('q_proj_bias', 0)
                            )
                            k_proj_effective = int(layer_record.get('k_proj_weight', 0)) + int(
                                layer_record.get('k_proj_bias', 0)
                            )
                            v_proj_effective = int(layer_record.get('v_proj_weight', 0)) + int(
                                layer_record.get('v_proj_bias', 0)
                            )
                            log.info(
                                'layer=%s effective update blocks: heads=%s, update_mlp=%s, '
                                'mlp=%s, o_proj=%s, q_proj=%s, k_proj=%s, v_proj=%s',
                                layer_record.get('layer'),
                                layer_record.get('heads', []),
                                layer_record.get('update_mlp', False),
                                f"{int(layer_record.get('mlp', 0)):,}",
                                f"{o_proj_effective:,}",
                                f"{q_proj_effective:,}",
                                f"{k_proj_effective:,}",
                                f"{v_proj_effective:,}",
                            )

                    if self.args.output_type in ['binary', 'categorical']:
                        if class_weight is not None:
                            self.loss_f = torch.nn.CrossEntropyLoss(
                                weight=class_weight.to(self.model_output_device)
                            )
                        else:
                            self.loss_f = torch.nn.CrossEntropyLoss()
                    else:
                        self.loss_f = torch.nn.MSELoss()

                    # if requested to continue training from a checkpoint
                    if self.args.model_load_path is not None:
                        checkpoint_device = 'cpu' if getattr(self, 'model_parallel_active', False) else self.device
                        self.model = load_model_checkpoint(
                            self.model,
                            self.args.model_load_path,
                            self.args,
                            checkpoint_device,
                            is_trainable=False
                        )
                        self._refresh_model_device_info()

                    self.args = read_optimizer(
                        self.args, self.model, len(self.train_loader))
                    self.optimizer = self.args.optimizer_func
                    self.scheduler = self.args.scheduler_func

                    checkpoint_prefix = Path(self.args.model_save_dir) / f'{self.args.now}_{self.args.output_type}_{dr}_{bs}_{lr}_{self.args.optimizer}'
                    acc, report = self.train(
                        self.args.n_epochs, str(checkpoint_prefix))
                    record_list.append({'acc': acc, 'report': report})
                    if self.args.output_type in ['binary', 'categorical']:
                        if acc > best_acc:
                            best_acc = acc
                            log.info(f'{bs}, {lr}, {dr}')
                    else:
                        if acc < best_acc:
                            best_acc = acc
                            log.info(f'{bs}, {lr}, {dr}')
        log.info('Tuning summary:')
        log.info(record_list)
