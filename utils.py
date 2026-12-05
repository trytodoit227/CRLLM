import csv
import json
import os
import sys
from pathlib import Path
import logging
import threading
import faulthandler
import numpy as np
import pandas as pd
import traceback


def plot_heatmap(df, vmin=None, vmax=None, filepath='../heatmap.pdf'):
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(df, annot=True, vmin=vmin, vmax=vmax, linewidths=0.5, ax=ax)
    plt.savefig(filepath, dpi=600)


def RMSELoss(yhat, y):
    import torch
    return torch.sqrt(torch.mean((yhat-y)**2))

# logger funcs


def log_args(args, log):
    for argname, argval in vars(args).items():
        log.info(f'{argname.replace("_"," ").capitalize()}: {argval}')

_LOG_STREAM_HANDLES = []

_REMOTE_CODE_REQUIRED_MODEL_MARKERS = ('qwen', 'glm', 'chatglm')
_DEFAULT_MISTRAL_MODEL_PATH = '/home/huaming/CRLLM/Mistral'
_DEFAULT_MISTRAL_MODEL_ENV_VARS = (
    'FINETUNE_MISTRAL_MODEL_PATH',
    'MISTRAL_MODEL_PATH',
    'FINETUNE_LLAMA_MODEL_PATH',
    'LLAMA_MODEL_PATH',
)


def resolve_default_mistral_model_path():
    for env_name in _DEFAULT_MISTRAL_MODEL_ENV_VARS:
        env_value = os.environ.get(env_name)
        if env_value:
            return env_value
    return _DEFAULT_MISTRAL_MODEL_PATH


resolve_default_qwen_model_path = resolve_default_mistral_model_path

class LoggerWritter:
    def __init__(self, level, fallback_stream=None, stream=None):
        self.level = level
        if fallback_stream is None and stream is not None:
            fallback_stream = stream
        self.fallback_stream = fallback_stream
        self.encoding = getattr(fallback_stream, 'encoding', 'utf-8')
        self._buffer = ''
        self._is_writing = False

    def write(self, message):
        if not message:
            return 0

        if self.fallback_stream is not None and hasattr(self.fallback_stream, 'write'):
            self.fallback_stream.write(message)
            if hasattr(self.fallback_stream, 'flush'):
                self.fallback_stream.flush()

        if self._is_writing:
            return len(message)
        if '--- Logging error ---' in message:
            return len(message)

        self._buffer += message
        self._is_writing = True
        try:
            while '\n' in self._buffer:
                line, self._buffer = self._buffer.split('\n', 1)
                line = line.strip()
                if line:
                    self.level(line)
        finally:
            self._is_writing = False
        return len(message)

    def flush(self):
        if self._is_writing:
            return None
        if self.fallback_stream is not None and hasattr(self.fallback_stream, 'flush'):
            self.fallback_stream.flush()
        if self._buffer:
            self._is_writing = True
            try:
                line = self._buffer.strip()
                if line and '--- Logging error ---' not in line:
                    self.level(line)
                self._buffer = ''
            finally:
                self._is_writing = False
        return None

    def isatty(self):
        if self.fallback_stream is not None and hasattr(self.fallback_stream, 'isatty'):
            return self.fallback_stream.isatty()
        return False

    def fileno(self):
        if self.fallback_stream is not None and hasattr(self.fallback_stream, 'fileno'):
            return self.fallback_stream.fileno()
        raise OSError('LoggerWritter does not expose a file descriptor.')

    def writable(self):
        return True

    def __getattr__(self, name):
        if self.fallback_stream is not None:
            return getattr(self.fallback_stream, name)
        raise AttributeError(name)

def _install_exception_logging(log):
    previous_excepthook = sys.excepthook

    def _log_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            previous_excepthook(exc_type, exc_value, exc_traceback)
            return

        log.error(
            'Unhandled exception',
            exc_info=(exc_type, exc_value, exc_traceback),
        )
        traceback.print_exception(exc_type, exc_value, exc_traceback, file=sys.__stderr__)

    sys.excepthook = _log_exception

    if hasattr(threading, 'excepthook'):
        def _threading_excepthook(args):
            if issubclass(args.exc_type, KeyboardInterrupt):
                return

            thread_name = args.thread.name if args.thread is not None else '<unknown>'
            log.error(
                f'Unhandled exception in thread {thread_name}',
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
            traceback.print_exception(
                args.exc_type,
                args.exc_value,
                args.exc_traceback,
                file=sys.__stderr__,
            )

        threading.excepthook = _threading_excepthook

def setup_runtime_logging(log_dir, run_name, now, logger_name='bert_tune'):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    output_log_path = log_dir / f'{run_name}-{now}.log'

    log = logging.getLogger(logger_name)
    for handler in list(log.handlers):
        handler.close()
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False

    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')

    output_handler = logging.FileHandler(output_log_path, encoding='utf-8')
    output_handler.setLevel(logging.INFO)
    output_handler.setFormatter(formatter)

    log.addHandler(output_handler)
    logging.raiseExceptions = False

    sys.stdout = LoggerWritter(log.info, stream=sys.__stdout__)
    sys.stderr = LoggerWritter(log.error, stream=sys.__stderr__)
    logging.captureWarnings(True)
    warnings_log = logging.getLogger('py.warnings')
    warnings_log.handlers.clear()
    warnings_log.setLevel(logging.WARNING)
    warnings_log.propagate = True
    _install_exception_logging(log)

    log_file_stream = output_log_path.open('a', encoding='utf-8')
    _LOG_STREAM_HANDLES.append(log_file_stream)
    faulthandler.enable(file=log_file_stream, all_threads=True)

    return log, {
        'output_log_path': str(output_log_path),
    }

def _read_csv_with_dict_reader(csv_path, original_error=None):
    log = logging.getLogger('bert_tune')
    rows = []
    malformed_rows = 0

    with csv_path.open('r', encoding='utf-8-sig', errors='replace', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f'CSV file is missing a header row: {csv_path}') from original_error

        fieldnames = list(reader.fieldnames)
        for row_number, row in enumerate(reader, start=2):
            if None in row:
                malformed_rows += 1
                continue
            rows.append({field: row.get(field, '') for field in fieldnames})

    if malformed_rows:
        log.warning(
            'Skipped %s malformed row(s) while recovering CSV file %s.',
            malformed_rows,
            csv_path,
        )
    if not rows:
        raise ValueError(
            f'CSV file could not be recovered or contains no data rows: {csv_path}'
        ) from original_error

    return pd.DataFrame(rows, columns=fieldnames)


def safe_read_csv(csv_path):
    csv_path = Path(csv_path).expanduser()
    try:
        return pd.read_csv(csv_path, engine='python')
    except TypeError as exc:
        if '_NoValueType' not in str(exc):
            raise

        return _read_csv_with_dict_reader(csv_path, original_error=exc)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        log = logging.getLogger('bert_tune')
        log.warning(
            'pandas failed to read CSV file %s with %s: %s. '
            'Retrying with bad-line skipping.',
            csv_path,
            type(exc).__name__,
            exc,
        )
        try:
            return pd.read_csv(csv_path, engine='python', on_bad_lines='skip')
        except Exception as retry_exc:
            log.warning(
                'pandas bad-line skipping also failed for CSV file %s with %s: %s. '
                'Falling back to csv.DictReader recovery.',
                csv_path,
                type(retry_exc).__name__,
                retry_exc,
            )
            return _read_csv_with_dict_reader(csv_path, original_error=retry_exc)


def prepare_dataframe_columns(df, text_columns=None, numeric_columns=None, integer_columns=None, source_path=None):
    df = df.copy()
    source_desc = str(source_path) if source_path is not None else 'input dataframe'
    text_columns = list(text_columns or [])
    numeric_columns = list(numeric_columns or [])
    integer_columns = list(integer_columns or [])

    for col in text_columns:
        if col not in df.columns:
            raise KeyError(f'Missing required text column `{col}` in {source_desc}. Available columns: {list(df.columns)}')
        df[col] = df[col].fillna('').astype(str)

    for col in list(dict.fromkeys(numeric_columns + integer_columns)):
        if col not in df.columns:
            raise KeyError(f'Missing required numeric column `{col}` in {source_desc}. Available columns: {list(df.columns)}')

        normalized = df[col].astype('string').str.strip()
        normalized = normalized.replace({
            '': pd.NA,
            'nan': pd.NA,
            'NaN': pd.NA,
            'none': pd.NA,
            'None': pd.NA,
            'null': pd.NA,
            'NULL': pd.NA,
        })
        converted = pd.to_numeric(normalized, errors='coerce')

        invalid_mask = normalized.notna() & converted.isna()
        if invalid_mask.any():
            invalid_values = normalized[invalid_mask].drop_duplicates().tolist()[:5]
            raise ValueError(
                f'Column `{col}` in {source_desc} contains non-numeric values that cannot be parsed: {invalid_values}'
            )

        if converted.isna().any():
            raise ValueError(f'Column `{col}` in {source_desc} contains missing values after parsing.')

        if col in integer_columns:
            fractional_mask = converted.ne(np.floor(converted))
            if fractional_mask.any():
                invalid_values = converted[fractional_mask].drop_duplicates().tolist()[:5]
                raise ValueError(
                    f'Column `{col}` in {source_desc} must contain integer values, got: {invalid_values}'
                )
            df[col] = converted.astype(int)
        else:
            df[col] = converted.astype(float)

    return df


def _model_name_requires_remote_code(model_name):
    return any(marker in model_name for marker in _REMOTE_CODE_REQUIRED_MODEL_MARKERS)


def _read_local_model_type(model_path):
    config_path = Path(model_path).expanduser() / 'config.json'
    if not config_path.exists():
        return None

    try:
        with config_path.open('r', encoding='utf-8') as f:
            config = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    model_type = config.get('model_type')
    if isinstance(model_type, str):
        return model_type.lower()

    architectures = config.get('architectures')
    if isinstance(architectures, list):
        for architecture in architectures:
            if isinstance(architecture, str) and architecture:
                return architecture.lower()
    return None


def should_trust_remote_code(pretrained_model, explicit_trust_remote_code=False):
    if explicit_trust_remote_code:
        return True

    pretrained_model = str(pretrained_model)
    pretrained_model_name = pretrained_model.lower()
    if _model_name_requires_remote_code(pretrained_model_name):
        return True

    model_path = Path(pretrained_model).expanduser()
    if not model_path.exists():
        return False

    model_type = _read_local_model_type(model_path)
    if model_type is None:
        return False
    return _model_name_requires_remote_code(model_type)


def _infer_feature_size(args):
    static_feature_sizes = {
        'bert-base-cased': 768,
        'bert-base-uncased': 768,
        'roberta-base': 768,
        'textattack/bert-base-uncased-MNLI': 768,
        'textattack/roberta-base-MNLI': 768,
        'sileod/roberta-base-mnli': 768,
        'allenai/scibert_scivocab_uncased': 768,
        'allenai/longformer-base-4096': 768,
        'bert-large-cased': 1024,
        'bert-large-uncased': 1024,
        'madlag/bert-large-uncased-mnli': 1024,
        'roberta-large': 1024,
        'roberta-large-mnli': 1024,
        'microsoft/deberta-v3-large': 1024,
    }
    if args.pretrained_model in static_feature_sizes:
        return static_feature_sizes[args.pretrained_model]

    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(
        args.pretrained_model,
        trust_remote_code=should_trust_remote_code(
            args.pretrained_model,
            getattr(args, 'trust_remote_code', False)
        )
    )
    hidden_size = getattr(config, 'hidden_size', None)
    if hidden_size is None:
        hidden_size = getattr(config, 'd_model', None)
    if hidden_size is None:
        hidden_size = getattr(config, 'n_embd', None)
    if hidden_size is None:
        hidden_size = getattr(config, 'dim', None)
    if hidden_size is None:
        raise ValueError(
            f'Unable to infer feature_size from pretrained model config: {args.pretrained_model}'
        )
    return int(hidden_size)


def add_args(args):
    import torch
    args.trust_remote_code = should_trust_remote_code(
        args.pretrained_model,
        getattr(args, 'trust_remote_code', False)
    )
    pretrained_model_name = str(args.pretrained_model).lower()
    running_under_debugger = sys.gettrace() is not None

    if hasattr(args, 'use_lora') and args.use_lora and getattr(args, 'output_type', None) not in ['binary', 'categorical']:
        raise ValueError('LoRA is only supported for binary/categorical fine-tuning in code/finetune-llama.')

    if hasattr(args, 'gradient_accumulation_steps') and args.gradient_accumulation_steps < 1:
        raise ValueError('gradient_accumulation_steps must be >= 1')

    if (
        getattr(args, 'use_lora', False)
        and any(marker in pretrained_model_name for marker in ['qwen', 'llama', 'mistral', 'glm'])
        and hasattr(args, 'use_amp')
    ):
        # Decoder-style LoRA fine-tuning is more stable here without an extra autocast layer.
        args.use_amp = False

    if hasattr(args, 'torch_dtype') and 'mistral' in pretrained_model_name and args.torch_dtype in ['auto', 'bfloat16']:
        if args.torch_dtype == 'bfloat16':
            print(
                'Mistral fine-tuning: overriding torch_dtype from bfloat16 to float16 '
                'because BF16 cublasGemmEx is failing in this CUDA environment.'
            )
        args.torch_dtype = 'float16'

    if hasattr(args, 'torch_dtype') and args.torch_dtype == 'auto' and any(
        marker in pretrained_model_name for marker in ['qwen', 'llama', 'glm']
    ):
        bf16_supported = (
            torch.cuda.is_available()
            and hasattr(torch.cuda, 'is_bf16_supported')
            and torch.cuda.is_bf16_supported()
        )
        args.torch_dtype = 'bfloat16' if bf16_supported else 'float16'

    if (
        hasattr(args, 'torch_dtype')
        and args.torch_dtype == 'bfloat16'
        and torch.cuda.is_available()
        and hasattr(torch.cuda, 'is_bf16_supported')
        and not torch.cuda.is_bf16_supported()
    ):
        args.torch_dtype = 'float16'

    if (
        hasattr(args, 'attn_implementation')
        and args.attn_implementation in ['auto', 'flash_attention_2', 'sdpa']
        and any(marker in pretrained_model_name for marker in ['qwen', 'llama', 'mistral', 'glm'])
    ):
        args.attn_implementation = 'eager'

    if running_under_debugger and hasattr(args, 'use_amp'):
        args.use_amp = False

    # 因果图 precise fine-tuning 依赖参数级 gradient hook。
    # 这条路径下 DataParallel 与 hook 组合容易在 backward 阶段触发原生 autograd 崩溃，
    # 因此优先改用两卡 model-parallel，而不是 DataParallel。
    # gradient checkpointing 仍默认关闭以保持 hook 路径稳定。
    # AMP 在当前环境里通常能显著降低显存占用，因此不再在这里强制关闭。
    causal_graph_active = not getattr(args, 'disable_causal_graph', False)
    args.causal_graph_safe_mode = causal_graph_active
    if causal_graph_active:
        if 'mistral' in pretrained_model_name and getattr(args, 'use_amp', False):
            args.use_amp = False
            print(
                'Mistral causal-graph fine-tuning: disabling AMP to avoid early non-finite logits/loss.'
            )
        if 'mistral' in pretrained_model_name and hasattr(args, 'optimizer'):
            original_optimizer = str(getattr(args, 'optimizer', 'sgd')).lower()
            if original_optimizer in {'adam', 'adamw'}:
                args.optimizer = 'sgd'
                print(
                    'Mistral causal-graph fine-tuning: '
                    f'switching optimizer from {original_optimizer} to sgd for numerical stability.'
                )
        if hasattr(args, 'gradient_checkpointing') and args.gradient_checkpointing:
            args.gradient_checkpointing = False
        if getattr(args, 'device', 'cpu') != 'cpu' and getattr(args, 'torch_dtype', 'auto') == 'auto':
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                args.torch_dtype = 'bfloat16'
            else:
                args.torch_dtype = 'float16'
            print(
                'Causal-graph safe mode: '
                f'overriding torch_dtype from auto to {args.torch_dtype} '
                'to reduce model and activation memory.'
            )
    # check model type and add feature_size
    args.feature_size = _infer_feature_size(args)

    visible_cuda_count = torch.cuda.device_count()
    single_gpu_low_vram = False
    single_gpu_total_gib = None
    if (
        getattr(args, 'device', 'cpu') != 'cpu'
        and visible_cuda_count == 1
        and torch.cuda.is_available()
    ):
        try:
            single_gpu_total_gib = (
                torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            )
            single_gpu_low_vram = single_gpu_total_gib <= 34.0
        except Exception:
            single_gpu_total_gib = None
            single_gpu_low_vram = False

    if causal_graph_active and single_gpu_low_vram:
        if getattr(args, 'update_causal_graph_mlp', False):
            args.update_causal_graph_mlp = False
            print(
                'Causal-graph safe mode: '
                'disabling MLP updates for single-GPU low-VRAM training.'
            )
        if hasattr(args, 'optimizer'):
            original_optimizer = str(getattr(args, 'optimizer', 'adamw')).lower()
            if original_optimizer in {'adam', 'adamw'}:
                args.optimizer = 'sgd'
                print(
                    'Causal-graph safe mode: '
                    f'switching optimizer from {original_optimizer} to sgd '
                    'to avoid Adam state-memory spikes on single-GPU low-VRAM training.'
                )

    requested_multi_gpu_devices = getattr(args, 'multi_gpu_devices', None)
    if requested_multi_gpu_devices:
        requested_multi_gpu_devices = [
            int(device_id) for device_id in requested_multi_gpu_devices
            if 0 <= int(device_id) < visible_cuda_count
        ]
    elif visible_cuda_count >= 2:
        requested_multi_gpu_devices = list(range(min(2, visible_cuda_count)))
    else:
        requested_multi_gpu_devices = []
    args.multi_gpu_devices = requested_multi_gpu_devices

    requested_strategy = getattr(args, 'multi_gpu_strategy', 'auto')
    if (
        causal_graph_active
        and 'mistral' in pretrained_model_name
        and requested_strategy == 'model_parallel'
        and not getattr(args, 'allow_mistral_model_parallel', False)
    ):
        requested_strategy = 'none'
        print(
            'Mistral causal-graph fine-tuning: disabling HuggingFace device_map model-parallel '
            'because accelerate forward hooks can segfault with precise-SFT. '
            'Pass --allow_mistral_model_parallel to opt in explicitly.'
        )
    requested_two_gpu = (
        getattr(args, 'device', 'cpu') != 'cpu'
        and visible_cuda_count >= 2
        and len(requested_multi_gpu_devices) >= 2
    )

    if requested_strategy == 'auto':
        if requested_two_gpu and causal_graph_active and any(
            marker in pretrained_model_name for marker in ['qwen', 'llama', 'mistral', 'glm']
        ):
            resolved_strategy = 'model_parallel'
        elif requested_two_gpu and not getattr(args, 'use_lora', False):
            resolved_strategy = 'data_parallel'
        else:
            resolved_strategy = 'none'
    else:
        resolved_strategy = requested_strategy
        if resolved_strategy in ['data_parallel', 'model_parallel'] and not requested_two_gpu:
            resolved_strategy = 'none'

    if requested_strategy == 'model_parallel':
        if visible_cuda_count < 2:
            print(
                'Requested two-GPU model-parallel training, but fewer than 2 CUDA devices are visible. '
                f'visible_cuda_count={visible_cuda_count}. Falling back to single-GPU execution.'
            )
        elif len(requested_multi_gpu_devices) < 2:
            print(
                'Requested two-GPU model-parallel training, but fewer than 2 valid multi_gpu_devices were resolved. '
                f'resolved_devices={requested_multi_gpu_devices}. Falling back to single-GPU execution.'
            )

    args.multi_gpu_strategy = resolved_strategy
    args.model_parallel = resolved_strategy == 'model_parallel'

    if causal_graph_active and hasattr(args, 'precise_level'):
        original_precise_level = int(getattr(args, 'precise_level', 4))
        if original_precise_level != 4:
            args.precise_level = 4
            print(
                'Causal-graph precise fine-tuning: '
                f'forcing precise_level from {original_precise_level} to 4 '
                'and disabling all runtime precise-level downgrades.'
            )
        else:
            args.precise_level = 4

    effective_single_gpu_causal = (
        causal_graph_active
        and getattr(args, 'device', 'cpu') != 'cpu'
        and not args.model_parallel
    )
    if effective_single_gpu_causal:
        if getattr(args, 'update_causal_graph_mlp', False):
            args.update_causal_graph_mlp = False
            print(
                'Causal-graph safe mode: '
                'disabling MLP updates because training is not using two-GPU model-parallel.'
            )
        if hasattr(args, 'optimizer'):
            original_optimizer = str(getattr(args, 'optimizer', 'adamw')).lower()
            if original_optimizer in {'adam', 'adamw'}:
                args.optimizer = 'sgd'
                print(
                    'Causal-graph safe mode: '
                    f'switching optimizer from {original_optimizer} to sgd '
                    'because training is falling back to a non-model-parallel CUDA configuration.'
                )

    # dataparallel
    args.dataparallel = False
    if (
        resolved_strategy == 'data_parallel'
        and visible_cuda_count > 1
        and not getattr(args, 'use_lora', False)
    ):
        args.dataparallel = True

    if hasattr(args, 'label_names'):
        if (
            args.label_names is None
            and getattr(args, 'output_type', None) == 'categorical'
            and getattr(args, 'num_classes', None) == 3
            and ('mnli' in pretrained_model_name or 'qwen' in pretrained_model_name)
        ):
            args.label_names = ['contradiction', 'neutral', 'entailment']

        if args.label_names is not None:
            expected_num_labels = 2 if getattr(args, 'output_type', None) == 'binary' else getattr(args, 'num_classes', len(args.label_names))
            if len(args.label_names) != expected_num_labels:
                raise ValueError(
                    f'label_names expects {expected_num_labels} entries, got {len(args.label_names)}: {args.label_names}'
                )
    return args


# modify state dict from data parallel


def modify_dict_from_dataparallel(state_dict, args):
    if getattr(args, 'dataparallel', False) and any(k.startswith('module.') for k in state_dict.keys()):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
        # if roberta-large-mnli
        # if k == "classifier.dense.weight":
        #     new_state_dict['bert_model.pooler.dense.weight'] = v
        # elif k == "classifier.dense.bias":
        #     new_state_dict['bert_model.pooler.dense.bias'] = v
        # elif k == "classifier.out_proj.weight":
        #     new_state_dict['l1.weight'] = v
        # elif k == "classifier.out_proj.bias":
        #     new_state_dict['l1.bias'] = v
        # else:
        #     name = 'bert_model' + k[7:]  # remove `module.`
        #     new_state_dict[name] = v

        # if bert-base-mnli
        # if k == 'classifier.weight':
        #     new_state_dict['l1.weight'] = v
        # elif k == 'classifier.bias':
        #     new_state_dict['l1.bias'] = v
        # else:
        #     name = 'bert_model' + k[4:]  # remove `module.`
        #     new_state_dict[name] = v

        # if longformer and others
        # new_state_dict = state_dict
        # break

        # if bert-base
            name = k[7:]  # remove `module.`
            new_state_dict[name] = v
        return new_state_dict
    else:
        return state_dict
