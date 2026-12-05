import faulthandler
import os
import argparse
import logging
import signal
import sys
import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from bootstrap_runtime import bootstrap_local_imports

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('PYTHONFAULTHANDLER', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TORCH_USE_CUDA_DSA', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')

faulthandler.enable(all_threads=True)
PROJECT_ROOT = Path(__file__).resolve().parent
DEBUGGER_BYPASS_ENV = 'FINETUNE_MISTRAL_BYPASS_DEBUGGER'
LOCAL_IMPORT_MODULES = ('utils', 'models', 'causal_graph_support')
PROMPT_TMPL_FINETUNE_CLS2 = (
    'Question: {premise}\n'
    'Can we deduce the following: {hypothesis}? Just answer "Yes" or '
    '"No."\n\n'
    'Answer:'
)
DEFAULT_IB_PROMPT_TEXT = PROMPT_TMPL_FINETUNE_CLS2
FINETUNE_PROMPT_COL = '_finetune_prompt'
FINETUNE_COMPLETION_COL = '_finetune_completion'
FINETUNE_COMPLETION_BY_LABEL = {
    1: ' Yes',
    0: ' No',
}


def _configure_runtime_tmpdir():
    candidates = []
    for env_name in ('TMPDIR', 'TMP', 'TEMP'):
        env_value = os.environ.get(env_name)
        if env_value:
            candidates.append(Path(env_value).expanduser())
    candidates.extend([
        Path('/tmp/our_method_mistral_tmp'),
        PROJECT_ROOT / '.tmp_runtime',
    ])

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            os.environ['TMPDIR'] = str(candidate)
            os.environ['TMP'] = str(candidate)
            os.environ['TEMP'] = str(candidate)
            return candidate
        except OSError:
            continue
    return None


RUNTIME_TMP_DIR = _configure_runtime_tmpdir()


def _get_signal_name(signal_number):
    try:
        return signal.Signals(signal_number).name
    except ValueError:
        return f'SIG{signal_number}'


def _build_clean_child_env():
    env = os.environ.copy()
    env[DEBUGGER_BYPASS_ENV] = '1'
    env['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    env['TQDM_DISABLE'] = '1'

    for env_name in list(env.keys()):
        if (
            env_name.startswith(('PYCHARM', 'PYDEV', 'PYDEVD', 'JETBRAINS'))
            or env_name in {'IDE_PROJECT_ROOTS', 'LIBRARY_ROOTS'}
        ):
            env.pop(env_name, None)

    pythonpath = env.get('PYTHONPATH')
    if pythonpath:
        cleaned_entries = [
            entry for entry in pythonpath.split(os.pathsep)
            if entry and 'pycharm' not in entry.lower() and 'pydev' not in entry.lower()
        ]
        if cleaned_entries:
            env['PYTHONPATH'] = os.pathsep.join(cleaned_entries)
        else:
            env.pop('PYTHONPATH', None)
    return env


def _detach_debugger_state():
    try:
        import pydevd  # type: ignore
    except Exception:
        pydevd = None

    if pydevd is not None:
        try:
            pydevd.stoptrace()
        except Exception:
            pass

    try:
        sys.settrace(None)
    except Exception:
        pass

    try:
        threading.settrace(None)
    except Exception:
        pass


def _reexec_outside_debugger(process_name):
    cmd = [sys.executable, *sys.argv]
    env = _build_clean_child_env()
    print(
        f'{process_name} is being restarted in a plain child process without the IDE debugger attached.',
        file=sys.stderr,
        flush=True,
    )
    try:
        child_pid = os.fork()
    except OSError as exc:
        raise RuntimeError(
            f'Failed to restart {process_name.lower()} outside the debugger: {exc}'
        ) from exc

    if child_pid == 0:
        try:
            os.setsid()
        except OSError:
            pass
        _detach_debugger_state()
        try:
            os.execvpe(sys.executable, cmd, env)
        except OSError as exc:
            print(
                f'Failed to exec {process_name.lower()} child process outside the debugger: {exc}',
                file=sys.stderr,
                flush=True,
            )
        os._exit(127)

    print(
        f'{process_name} continues in child pid={child_pid} without the IDE debugger. '
        'This session will stay attached and wait for the child process to finish.',
        file=sys.stderr,
        flush=True,
    )

    def _forward_signal(signal_number, _frame):
        try:
            os.killpg(child_pid, signal_number)
        except ProcessLookupError:
            return

    previous_handlers = {}
    for signal_number in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signal_number] = signal.getsignal(signal_number)
        signal.signal(signal_number, _forward_signal)

    try:
        while True:
            try:
                _, wait_status = os.waitpid(child_pid, 0)
                break
            except KeyboardInterrupt:
                _forward_signal(signal.SIGINT, None)
            except InterruptedError:
                continue
    finally:
        for signal_number, previous_handler in previous_handlers.items():
            signal.signal(signal_number, previous_handler)

    if os.WIFSIGNALED(wait_status):
        raise SystemExit(128 + os.WTERMSIG(wait_status))
    raise SystemExit(os.WEXITSTATUS(wait_status))


def _running_under_debugger():
    return (
        sys.gettrace() is not None
        or os.environ.get('PYCHARM_HOSTED') == '1'
        or any(module_name.startswith(('pydevd', '_pydev')) for module_name in sys.modules)
    )


def _cli_allows_debugger():
    return '--allow_debugger' in sys.argv


def _cli_requests_cuda(default_device='flexible'):
    if '--device' not in sys.argv:
        requested_device = default_device
    else:
        device_index = sys.argv.index('--device') + 1
        requested_device = sys.argv[device_index] if device_index < len(sys.argv) else default_device

    requested_device = str(requested_device).lower()
    return requested_device == 'flexible' or 'cuda' in requested_device


def _early_bypass_debugger():
    if os.environ.get(DEBUGGER_BYPASS_ENV) == '1':
        return
    if not _running_under_debugger():
        return
    if _cli_allows_debugger():
        return
    if not _cli_requests_cuda(default_device='flexible'):
        return

    print(
        'PyCharm debugger detected before module import. Restarting evaluation in a plain child process without the IDE debugger to avoid debugger-related crashes.',
        file=sys.stderr,
        flush=True,
    )
    _reexec_outside_debugger('Evaluation')


_early_bypass_debugger()
bootstrap_local_imports(PROJECT_ROOT, LOCAL_IMPORT_MODULES)

import torch
import pandas as pd

from models import DfModel as DM, load_model_checkpoint
from utils import log_args, add_args, LoggerWritter, resolve_default_mistral_model_path
import lenth as lenth_filter


def _configure_torch_runtime():
    if torch.cuda.is_available():
        if hasattr(torch.backends.cuda, 'enable_flash_sdp'):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, 'enable_mem_efficient_sdp'):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, 'enable_math_sdp'):
            torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cudnn.benchmark = False


def _should_bypass_debugger(args):
    if os.environ.get(DEBUGGER_BYPASS_ENV) == '1':
        return False
    if not _running_under_debugger():
        return False
    if getattr(args, 'allow_debugger', False):
        return False

    requested_device = str(getattr(args, 'device', 'cpu')).lower()
    return requested_device == 'flexible' or 'cuda' in requested_device


def _maybe_relaunch_outside_debugger(args):
    if not _should_bypass_debugger(args):
        return

    print(
        'PyCharm debugger detected with CUDA evaluation. Restarting this script in a plain child process without the IDE debugger to avoid native crashes.',
        file=sys.stderr,
        flush=True,
    )
    _reexec_outside_debugger('Evaluation')


def _validate_local_inputs(args):
    if args.dataset_df_dir is not None and not Path(args.dataset_df_dir).expanduser().exists():
        raise FileNotFoundError(f'dataset_df_dir does not exist: {args.dataset_df_dir}')

    pretrained_model = str(args.pretrained_model)
    model_path = Path(pretrained_model).expanduser()
    if pretrained_model.startswith(('/', '.', '~')) and not model_path.exists():
        raise FileNotFoundError(
            f'Local pretrained_model path does not exist: {args.pretrained_model}'
        )

    model_load_path = str(args.model_load_path)
    load_path = Path(model_load_path).expanduser()
    if model_load_path.startswith(('/', '.', '~')) and not load_path.exists():
        raise FileNotFoundError(f'model_load_path does not exist: {args.model_load_path}')


def _resolve_model_load_path(model_load_path):
    """
    Resolve --model_load_path to a concrete checkpoint target.

    Supports:
      1) direct .pt/.bin/.safetensors file path
      2) LoRA adapter directory (contains adapter_config.json)
      3) checkpoint directory containing one or more .pt files
         (choose the most recently modified .pt file)
    """
    path = Path(str(model_load_path)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f'model_load_path does not exist: {model_load_path}')

    if path.is_file():
        return str(path), 'file'

    # LoRA adapter directory
    if (path / 'adapter_config.json').exists():
        return str(path), 'adapter_dir'

    # Standard checkpoint directory: pick the latest .pt
    pt_files = sorted(path.glob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True)
    if pt_files:
        return str(pt_files[0]), 'pt_file_in_dir'

    raise FileNotFoundError(
        f'No loadable checkpoint found in directory: {path}. '
        'Expected either adapter_config.json (LoRA) or at least one *.pt file.'
    )


def _unwrap_checkpoint_state_dict(checkpoint):
    if not isinstance(checkpoint, dict):
        return checkpoint
    for key in ('state_dict', 'model_state_dict', 'model'):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            return nested
    return checkpoint


def _strip_state_dict_prefix(key):
    for prefix in ('module.', 'base_model.model.'):
        if key.startswith(prefix):
            key = key[len(prefix):]
    return key


def _infer_causal_lm_completion_loss_from_checkpoint(checkpoint_path, checkpoint_kind):
    if checkpoint_kind not in ['file', 'pt_file_in_dir']:
        return None

    suffix = Path(checkpoint_path).suffix.lower()
    if suffix not in ['.pt', '.pth', '.bin']:
        return None

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    except Exception as exc:
        log.warning(
            'Could not inspect checkpoint keys for model-head inference: %s. '
            'Falling back to the configured --causal_lm_completion_loss value.',
            exc,
        )
        return None

    state_dict = _unwrap_checkpoint_state_dict(checkpoint)
    if not isinstance(state_dict, dict):
        return None

    normalized_keys = {_strip_state_dict_prefix(str(key)) for key in state_dict.keys()}
    has_lm_head = any(key.startswith('lm_head.') or '.lm_head.' in key for key in normalized_keys)
    has_sequence_head = (
        any(key.startswith('score.') or '.score.' in key for key in normalized_keys)
        or any(key.startswith('classifier.') or '.classifier.' in key for key in normalized_keys)
    )

    if has_lm_head and not has_sequence_head:
        return True
    if has_sequence_head and not has_lm_head:
        return False
    return None


def _infer_sequence_classification_num_labels_from_checkpoint(checkpoint_path, checkpoint_kind):
    if checkpoint_kind not in ['file', 'pt_file_in_dir']:
        return None

    suffix = Path(checkpoint_path).suffix.lower()
    if suffix not in ['.pt', '.pth', '.bin']:
        return None

    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    except Exception as exc:
        log.warning(
            'Could not inspect checkpoint classifier head shape: %s. '
            'Falling back to the configured --num_classes value.',
            exc,
        )
        return None

    state_dict = _unwrap_checkpoint_state_dict(checkpoint)
    if not isinstance(state_dict, dict):
        return None

    classifier_weight_names = (
        'score.weight',
        'classifier.weight',
        'classification_head.out_proj.weight',
    )
    for raw_key, value in state_dict.items():
        key = _strip_state_dict_prefix(str(raw_key))
        if not any(key == name or key.endswith(f'.{name}') for name in classifier_weight_names):
            continue
        if not torch.is_tensor(value) or value.ndim < 2:
            continue
        return int(value.shape[0])
    return None


def _configure_sequence_classification_num_labels(args, checkpoint_path, checkpoint_kind):
    if getattr(args, 'output_type', None) not in ['binary', 'categorical']:
        return

    if getattr(args, 'causal_lm_completion_loss', False):
        return

    checkpoint_num_labels = _infer_sequence_classification_num_labels_from_checkpoint(
        checkpoint_path,
        checkpoint_kind,
    )
    if checkpoint_num_labels is None:
        return

    configured_num_classes = getattr(args, 'num_classes', None)
    if configured_num_classes != checkpoint_num_labels:
        log.warning(
            'Configured num_classes=%s does not match checkpoint classifier head '
            'num_labels=%s. Using checkpoint num_labels for evaluation.',
            configured_num_classes,
            checkpoint_num_labels,
        )
        args.num_classes = checkpoint_num_labels

    label_names = getattr(args, 'label_names', None)
    if label_names is not None and len(label_names) != checkpoint_num_labels:
        log.warning(
            'Configured label_names has %s entries but checkpoint classifier head has '
            '%s labels. Ignoring label_names for evaluation.',
            len(label_names),
            checkpoint_num_labels,
        )
        args.label_names = None


def _normalise_eval_num_classes(args, checkpoint_path, checkpoint_kind):
    if getattr(args, 'output_type', None) == 'binary':
        if getattr(args, 'num_classes', None) != 2:
            log.warning(
                'Binary evaluation requires a 2-way classification head, but '
                'num_classes=%s. Using num_classes=2.',
                getattr(args, 'num_classes', None),
            )
            args.num_classes = 2

    _configure_sequence_classification_num_labels(args, checkpoint_path, checkpoint_kind)


def _configure_eval_checkpoint_mode(args):
    checkpoint_path, checkpoint_kind = _resolve_model_load_path(args.model_load_path)
    args.model_load_path = checkpoint_path

    if checkpoint_kind in ['file', 'pt_file_in_dir'] and getattr(args, 'use_lora', False):
        log.warning(
            'Resolved checkpoint is a full-weight file (%s), but --use_lora=True. '
            'Switching to --use_lora=False for compatible .pt loading.',
            checkpoint_path,
        )
        args.use_lora = False
    elif checkpoint_kind == 'adapter_dir' and not getattr(args, 'use_lora', False):
        log.warning(
            'Resolved checkpoint is a LoRA adapter directory (%s), but --use_lora=False. '
            'Switching to --use_lora=True.',
            checkpoint_path,
        )
        args.use_lora = True

    inferred_completion_loss = _infer_causal_lm_completion_loss_from_checkpoint(
        checkpoint_path,
        checkpoint_kind,
    )
    configured_completion_loss = getattr(args, 'causal_lm_completion_loss', None)
    if configured_completion_loss is None:
        args.causal_lm_completion_loss = bool(inferred_completion_loss)
        if inferred_completion_loss is not None:
            log.info(
                'Inferred causal_lm_completion_loss=%s from checkpoint head keys.',
                args.causal_lm_completion_loss,
            )
    elif (
        inferred_completion_loss is not None
        and bool(configured_completion_loss) != bool(inferred_completion_loss)
    ):
        log.warning(
            'Configured causal_lm_completion_loss=%s conflicts with checkpoint head keys '
            '(inferred %s). Using the explicit CLI value.',
            configured_completion_loss,
            inferred_completion_loss,
        )

    _normalise_eval_num_classes(args, checkpoint_path, checkpoint_kind)

    return checkpoint_kind


def _join_split_path(dataset_df_dir, filename):
    return str(Path(dataset_df_dir) / filename)


def _normalise_lenth_filter_splits(raw_splits):
    split_aliases = {
        'train': 'df_train',
        'training': 'df_train',
        'val': 'df_val',
        'valid': 'df_val',
        'validation': 'df_val',
        'dev': 'df_val',
        'test': 'df_test',
        'testing': 'df_test',
    }
    split_order = []
    for split_name in raw_splits or []:
        split_key = str(split_name).strip().lower()
        if split_key not in split_aliases:
            raise ValueError(
                f'Unsupported --lenth_filter_splits value `{split_name}`. '
                f'Expected one of {sorted(split_aliases)}.'
            )
        split_attr = split_aliases[split_key]
        if split_attr not in split_order:
            split_order.append(split_attr)
    return split_order


def _apply_lenth_filter_to_splits(dm, args, tokenizer):
    if not getattr(args, 'use_lenth_filter', True):
        log.info('Skipped lenth.py token-length filtering because --no-use_lenth_filter is set.')
        return

    split_attrs = _normalise_lenth_filter_splits(getattr(args, 'lenth_filter_splits', None))
    if not split_attrs:
        log.info('Skipped lenth.py token-length filtering because no splits were selected.')
        return

    length_args = SimpleNamespace(
        text_col=args.text_col,
        y_col=args.y_col,
        use_finetune_format=getattr(args, 'lenth_filter_use_finetune_format', False),
    )
    length_col = getattr(args, 'lenth_filter_length_col', 'token_length')
    max_tokens = int(getattr(args, 'lenth_filter_max_tokens', 300))
    batch_size = max(1, int(getattr(args, 'lenth_filter_batch_size', 512)))

    for split_attr in split_attrs:
        if not hasattr(dm, split_attr):
            continue
        df = getattr(dm, split_attr)
        if df is None:
            continue

        before_count = len(df)
        filtered = df.copy()
        texts = lenth_filter._texts_for_length(filtered, length_args)
        filtered.loc[:, length_col] = lenth_filter._token_lengths(
            texts,
            tokenizer,
            batch_size,
        )
        filtered = filtered[filtered[length_col] < max_tokens].reset_index(drop=True)
        after_count = len(filtered)

        if after_count == 0 and not getattr(args, 'allow_empty_lenth_filter_split', False):
            raise ValueError(
                f'lenth.py token-length filtering removed every sample from {split_attr}. '
                f'before={before_count}, max_tokens={max_tokens}, length_col={length_col}. '
                'Raise --lenth_filter_max_tokens or pass --allow_empty_lenth_filter_split.'
            )

        setattr(dm, split_attr, filtered)
        log.info(
            'Applied lenth.py token-length filtering to %s: kept %s/%s samples '
            'with %s < %s. use_finetune_format=%s.',
            split_attr,
            after_count,
            before_count,
            length_col,
            max_tokens,
            length_args.use_finetune_format,
        )


def _format_sample_value(value, max_chars=1000):
    text = str(value)
    if len(text) <= max_chars:
        return text
    return f'{text[:max_chars]}... <truncated, total_chars={len(text)}>'


def _split_premise_and_hypothesis(text):
    text = str(text)
    if 'Hypothesis:' not in text:
        return text.strip(), ''

    premise_part, hypothesis = text.split('Hypothesis:', 1)
    if 'Premise:' in premise_part:
        premise = premise_part.split('Premise:', 1)[1].strip()
    else:
        premise = premise_part.strip()
    return premise.strip(), hypothesis.strip()


def _extract_premise_hypothesis(row, args):
    raw_text = row.get(args.text_col, '')
    premise = row.get('premise', None)
    hypothesis = row.get('hypothesis', None)
    if premise is None or hypothesis is None:
        parsed_premise, parsed_hypothesis = _split_premise_and_hypothesis(raw_text)
        if premise is None:
            premise = parsed_premise
        if hypothesis is None:
            hypothesis = parsed_hypothesis
    return str(premise).strip(), str(hypothesis).strip()


def _build_ib_prompt(row, args):
    premise, hypothesis = _extract_premise_hypothesis(row, args)
    prompt_template = str(getattr(args, 'ib_prompt_text', DEFAULT_IB_PROMPT_TEXT))
    return prompt_template.format(premise=premise, hypothesis=hypothesis)


def _apply_unified_ib_prompt(dm, args):
    if getattr(args, 'causal_lm_completion_loss', False):
        return
    if not getattr(args, 'use_unified_ib_prompt', True):
        return

    applied_splits = []
    for split_name in ('df_train', 'df_val', 'df_test'):
        if not hasattr(dm, split_name):
            continue
        df = getattr(dm, split_name)
        if args.text_col not in df.columns:
            raise KeyError(
                f'text_col `{args.text_col}` does not exist in {split_name}; '
                f'available columns: {list(df.columns)}'
            )
        df.loc[:, args.text_col] = [
            _build_ib_prompt(row, args)
            for _, row in df.iterrows()
        ]
        applied_splits.append(split_name)

    log.info(
        'Applied IB Yes/No prompt template to `%s` for evaluation splits: %s. '
        'Prompt template: %s',
        args.text_col,
        ', '.join(applied_splits),
        str(getattr(args, 'ib_prompt_text', DEFAULT_IB_PROMPT_TEXT)),
    )


def _build_finetune_prompt_completion(row, args):
    prompt = _build_ib_prompt(row, args)

    label = int(row[args.y_col])
    if label not in FINETUNE_COMPLETION_BY_LABEL:
        raise ValueError(
            f'Unsupported finetune label `{label}`. '
            f'Expected one of {sorted(FINETUNE_COMPLETION_BY_LABEL)}.'
        )
    return prompt, FINETUNE_COMPLETION_BY_LABEL[label]


def _apply_completion_only_eval_format(dm, args):
    if not getattr(args, 'causal_lm_completion_loss', False):
        return

    args.finetune_prompt_col = FINETUNE_PROMPT_COL
    args.finetune_completion_col = FINETUNE_COMPLETION_COL

    applied_splits = []
    for split_name in ('df_train', 'df_val', 'df_test'):
        if not hasattr(dm, split_name):
            continue
        df = getattr(dm, split_name)
        if args.text_col not in df.columns:
            raise KeyError(
                f'text_col `{args.text_col}` does not exist in {split_name}; '
                f'available columns: {list(df.columns)}'
            )
        if args.y_col not in df.columns:
            raise KeyError(
                f'y_col `{args.y_col}` does not exist in {split_name}; '
                f'available columns: {list(df.columns)}'
            )

        prompts = []
        completions = []
        for _, row in df.iterrows():
            prompt, completion = _build_finetune_prompt_completion(row, args)
            prompts.append(prompt)
            completions.append(completion)

        df.loc[:, FINETUNE_PROMPT_COL] = prompts
        df.loc[:, FINETUNE_COMPLETION_COL] = completions
        df.loc[:, args.text_col] = prompts
        applied_splits.append(split_name)

    log.info(
        'Applied completion-only causal-LM evaluation format to splits: %s. '
        'Evaluation text contains prompts only; gold completion tokens are kept in `%s` '
        'for loss calculation and are not appended to `%s`. '
        'Prompt template: %s; completion labels: %s',
        ', '.join(applied_splits),
        FINETUNE_COMPLETION_COL,
        args.text_col,
        str(getattr(args, 'ib_prompt_text', DEFAULT_IB_PROMPT_TEXT)),
        FINETUNE_COMPLETION_BY_LABEL,
    )


def _is_sane_tokenizer_model_max_length(value):
    try:
        value = int(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return 0 < value < 1_000_000


def _completion_only_required_lengths(dm, args, tokenizer):
    prompt_col = getattr(args, 'finetune_prompt_col', FINETUNE_PROMPT_COL)
    completion_col = getattr(args, 'finetune_completion_col', FINETUNE_COMPLETION_COL)
    stats = {
        'max_prompt_len': 0,
        'max_full_len': 0,
        'max_completion_len': 0,
        'sample': None,
    }

    for split_name in ('df_train', 'df_val', 'df_test'):
        if not hasattr(dm, split_name):
            continue
        df = getattr(dm, split_name)
        if prompt_col not in df.columns or completion_col not in df.columns:
            continue
        for row_index, row in df.iterrows():
            prompt = str(row[prompt_col])
            prompt_ids = tokenizer(
                prompt,
                padding=False,
                truncation=False,
                return_attention_mask=False,
            ).get('input_ids', [])
            candidate_completions = list(dict.fromkeys(
                [str(row[completion_col]), *FINETUNE_COMPLETION_BY_LABEL.values()]
            ))
            for completion in candidate_completions:
                full_ids = tokenizer(
                    prompt + completion,
                    padding=False,
                    truncation=False,
                    return_attention_mask=False,
                ).get('input_ids', [])
                completion_len = max(0, len(full_ids) - len(prompt_ids))
                if len(full_ids) > stats['max_full_len']:
                    stats.update({
                        'max_prompt_len': len(prompt_ids),
                        'max_full_len': len(full_ids),
                        'max_completion_len': completion_len,
                        'sample': {
                            'split': split_name,
                            'row_index': row_index,
                            'prompt_preview': _format_sample_value(prompt, max_chars=300),
                            'completion': completion,
                        },
                    })

    return stats


def _ensure_completion_only_max_length(dm, args, tokenizer):
    if not getattr(args, 'causal_lm_completion_loss', False):
        return

    stats = _completion_only_required_lengths(dm, args, tokenizer)
    if stats['sample'] is None:
        return

    required_max_length = int(stats['max_full_len'])
    current_max_length = int(getattr(args, 'max_length', 0))
    if required_max_length <= current_max_length:
        return

    tokenizer_model_max_length = getattr(tokenizer, 'model_max_length', None)
    if _is_sane_tokenizer_model_max_length(tokenizer_model_max_length):
        tokenizer_model_max_length = int(tokenizer_model_max_length)
        if required_max_length > tokenizer_model_max_length:
            sample = stats['sample']
            raise ValueError(
                'Completion-only prompt/completion tokens exceed tokenizer.model_max_length. '
                f'required_max_length={required_max_length}, '
                f'tokenizer.model_max_length={tokenizer_model_max_length}, '
                f'split={sample["split"]}, row_index={sample["row_index"]}. '
                'Shorten the prompt/sample text or use a checkpoint with a longer context window.'
            )

    if not getattr(args, 'auto_expand_completion_max_length', True):
        sample = stats['sample']
        raise ValueError(
            'Completion-only labels would be empty for at least one sample with the current '
            f'--max_length={current_max_length}. '
            f'Required --max_length is at least {required_max_length}; '
            f'split={sample["split"]}, row_index={sample["row_index"]}. '
            'Increase --max_length or enable --auto_expand_completion_max_length.'
        )

    args.max_length = required_max_length
    sample = stats['sample']
    log.warning(
        'Auto-expanded --max_length from %s to %s so completion-only labels are not truncated. '
        'Longest sample: split=%s, row_index=%s, prompt_tokens=%s, completion_tokens=%s, '
        'completion=%r, prompt_preview=%s',
        current_max_length,
        args.max_length,
        sample['split'],
        sample['row_index'],
        stats['max_prompt_len'],
        stats['max_completion_len'],
        sample['completion'],
        sample['prompt_preview'],
    )


def eval_preparation(args):
    if args.model_load_path is None:
        raise ValueError('--model_load_path is required for evaluation.')

    checkpoint_kind = _configure_eval_checkpoint_mode(args)

    log.info('Initialize DfModel class and get dataset:')
    if args.dataset_df_path is None:
        dm = DM(args, get_df=False)
        log.info(
            f'Training set path: {Path(args.dataset_df_dir) / args.splits_filename[0]}')
        dm.get_df(
            path_train=_join_split_path(args.dataset_df_dir, args.splits_filename[0]),
            path_val=_join_split_path(args.dataset_df_dir, args.splits_filename[1]),
            path_test=_join_split_path(args.dataset_df_dir, args.splits_filename[2])
        )
    elif args.dataset_df_dir is None:
        dm = DM(args)
        dm.get_df_split(split_portion=args.dataset_split)

    log.info('Get dataloader and tokenizer:')
    dm.set_device()
    dm.get_tokenizer()
    _apply_lenth_filter_to_splits(dm, args, dm.tokenizer)
    _apply_completion_only_eval_format(dm, args)
    _apply_unified_ib_prompt(dm, args)
    _ensure_completion_only_max_length(dm, args, dm.tokenizer)

    dm.dataloader_params = {
        'batch_size': args.batch_size,
        'shuffle': False
    }
    dm.get_dataloader()
    dm.args.dropout_rate_curr = args.dropout_rate
    if dm.args.output_type in ['binary', 'categorical']:
        dm.loss_f = torch.nn.CrossEntropyLoss()
    elif dm.args.output_type == 'real':
        dm.loss_f = torch.nn.MSELoss()

    log.info('Get model..')
    dm.get_model()

    log.info('Get model checkpoint..')
    checkpoint_device = 'cpu' if getattr(dm, 'model_parallel_active', False) else dm.device
    log.info(
        'Loading checkpoint from: %s (kind=%s, map_location=%s)',
        args.model_load_path,
        checkpoint_kind,
        checkpoint_device,
    )
    dm.model = load_model_checkpoint(
        dm.model,
        args.model_load_path,
        args,
        checkpoint_device,
        is_trainable=False
    )
    dm.model.eval()

    return dm

    # log.info('Begin error analysis:')
    # als = ALS(args)
    # als.get_classification_report()
    # als.get_classification_heatmap()


def _eval_split_size(dm, split):
    if split == 'train':
        return len(dm.train_data)
    if split == 'val':
        return len(dm.val_data)
    if split == 'test':
        return len(dm.test_data)
    raise ValueError(f'Unsupported split: {split}')


def _tmp_prediction_csv_path(csv_output_path):
    csv_output_path = str(csv_output_path)
    if csv_output_path.endswith('.csv'):
        return csv_output_path[:-4] + '_tmp.csv'
    return f'{csv_output_path}_tmp.csv'


def _verify_prediction_csv_row_count(args, expected_rows):
    for csv_path in (_tmp_prediction_csv_path(args.csv_output_path), args.csv_output_path):
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f'Evaluation prediction CSV was not written: {path}')
        actual_rows = len(pd.read_csv(path))
        if actual_rows != expected_rows:
            raise RuntimeError(
                f'Evaluation prediction CSV row count mismatch for {path}: '
                f'expected {expected_rows} rows from the token-length-filtered '
                f'{args.eval_on_data} split, got {actual_rows}.'
            )


def eval(dm, args):
    log.info('Begin evaluation:')
    expected_rows = _eval_split_size(dm, args.eval_on_data)
    log.info(
        'Evaluating %s token-length-filtered %s samples.',
        expected_rows,
        args.eval_on_data,
    )
    dm.eval(split=args.eval_on_data, store_csv=True, report_analysis=True)
    _verify_prediction_csv_row_count(args, expected_rows)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # evaluation
    # dataset related
    parser.add_argument('--dataset_df_path', type=str,
                        default=None, help='dataset dataframe input path')
    parser.add_argument('--dataset_split', nargs='*', type=float, default=[
                        0.8, 0.1], help='define dataset training and validation splits proportions')
    # (2):
    parser.add_argument('--dataset_df_dir', type=str,
                        default='/home/huaming/CRLLM/Our_mistral_transformer/data_refactor', help='dataset dataframe splits input dir')
    parser.add_argument('--splits_filename', nargs='*',
                        type=str, default=['train.csv', 'dev.csv', 'test.csv'])

    parser.add_argument('--text_col', type=str, default='input')
    parser.add_argument('--use_unified_ib_prompt', action=argparse.BooleanOptionalAction, default=True,
                        help='replace evaluation text_col values with --ib_prompt_text for non-causal-LM checkpoints')
    parser.add_argument('--causal_lm_completion_loss', action=argparse.BooleanOptionalAction, default=None,
                        help='evaluate decoder checkpoints as causal LMs on prompt/completion labels; '
                             'when omitted, infer from checkpoint head keys')
    parser.add_argument('--auto_expand_completion_max_length', action=argparse.BooleanOptionalAction, default=True,
                        help='when completion-only causal LM evaluation would truncate all completion labels, raise max_length before building datasets')
    parser.add_argument('--ib_prompt_text', type=str, default=DEFAULT_IB_PROMPT_TEXT,
                        help='prompt template used for completion-only causal LM evaluation samples')
    parser.add_argument('--finetune_prompt_col', type=str, default=FINETUNE_PROMPT_COL)
    parser.add_argument('--finetune_completion_col', type=str, default=FINETUNE_COMPLETION_COL)
    parser.add_argument('--y_col', type=str, default='label')
    parser.add_argument('--label_names', nargs='*', type=str, default=None,
                        help='ordered label names matching the integer ids in the dataset; for MNLI checkpoints the default is contradiction neutral entailment')
    parser.add_argument('--num_numeric_features', type=int, default=0)
    parser.add_argument('--numeric_features_col',
                        nargs='*', type=str, default=None)
    parser.add_argument('--eval_on_data', type=str, default='test',
                        choices=['train', 'val', 'test'])

    # macro settings
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='flexible')
    parser.add_argument('--allow_debugger', action=argparse.BooleanOptionalAction, default=False,
                        help='run under the IDE debugger without auto-relaunching in a plain subprocess')
    parser.add_argument('--model_load_path', type=str, default='/home/huaming/CRLLM/Our_mistral_transformer/mine_fintune/model_save',#/home/swufe/DHM/Our_method_llm/code/our_method_mistral/model_save
                        help='checkpoint file (.pt/.bin/.safetensors), LoRA adapter dir, or a directory containing .pt files')
    parser.add_argument('--log_dir', type=str, default=str(PROJECT_ROOT / 'log'))
    parser.add_argument('--csv_output_path', type=str, default=str(PROJECT_ROOT / 'log' / 'eval_predictions.csv'))  # .csv
    parser.add_argument('--eval_tmp_flush_batches', type=int, default=1,
                        help='flush eval_predictions_tmp.csv every N evaluated batches; the tmp file is initialized with all filtered samples')
    parser.add_argument('--dataparallel', type=bool, default=True)

    # training task related
    parser.add_argument('--output_type', type=str, default='binary',
                        choices=['binary', 'categorical', 'real'])
    # if output_type is categorical
    parser.add_argument('--num_classes', type=int, default=2)

    # pretrained model related
    parser.add_argument('--max_length', type=int, default=512,
                        help='the input length for bert')
    parser.add_argument('--cache_tokenization', action=argparse.BooleanOptionalAction, default=True,
                        help='pre-tokenize train/val/test once and cache input_ids/attention_mask in the dataset')
    parser.add_argument('--tokenization_batch_size', type=int, default=512,
                        help='batch size used when pre-tokenizing and caching the dataset')
    parser.add_argument('--tokenizer_use_fast', action=argparse.BooleanOptionalAction, default=True,
                        help='prefer the fast tokenizer implementation when the checkpoint provides one')
    parser.add_argument('--use_lenth_filter', action=argparse.BooleanOptionalAction, default=True,
                        help='filter selected dataframe splits with the token-length logic from lenth.py before building datasets')
    parser.add_argument('--lenth_filter_splits', nargs='*', type=str,
                        default=['val', 'test'],
                        help='dataset splits filtered by lenth.py; supports train, val/dev, and test')
    parser.add_argument('--lenth_filter_max_tokens', type=int, default=400,
                        help='keep samples whose lenth.py token count is strictly smaller than this value')
    parser.add_argument('--lenth_filter_length_col', type=str, default='token_length',
                        help='column used to store token lengths computed by lenth.py')
    parser.add_argument('--lenth_filter_batch_size', type=int, default=512,
                        help='batch size used by lenth.py token-length counting')
    parser.add_argument('--lenth_filter_use_finetune_format', action=argparse.BooleanOptionalAction, default=False,
                        help='count lenth.py token lengths after converting premise/hypothesis/label to lenth.py fine-tune text')
    parser.add_argument('--allow_empty_lenth_filter_split', action=argparse.BooleanOptionalAction, default=False,
                        help='allow lenth.py filtering to leave a selected split empty')
    parser.add_argument('--pretrained_model', type=str,
                        default=resolve_default_mistral_model_path(),
                        help='huggingface model name or local checkpoint path')
    parser.add_argument('--trust_remote_code', action='store_true',
                        help='allow loading custom modeling/tokenizer code from the checkpoint')
    parser.add_argument('--use_lora', action=argparse.BooleanOptionalAction, default=True,
                        help='load a LoRA adapter directory when model_load_path points to one')
    parser.add_argument('--torch_dtype', type=str, default='auto',
                        choices=['auto', 'float32', 'float16', 'bfloat16'])
    parser.add_argument('--attn_implementation', type=str, default='eager',
                        choices=['auto', 'eager', 'sdpa', 'flash_attention_2'])
    parser.add_argument('--use_amp', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--skip_nonfinite_batches', action=argparse.BooleanOptionalAction, default=True)

    # hyperparams below will have accompanying current value as attributes in args.
    # For example, <batch_size> will have accompanying value <batch_size_curr> in the actual training.
    # list for searching hyperms
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    # list for searching hyperms, a list of list
    parser.add_argument('--hidden_dim_curr', nargs='*', type=int, default=None)

    # error analysis
    parser.add_argument('--img_output_dir', type=str, default=None)
    # regression
    # parser.add_argument('--')

    args = parser.parse_args()
    _maybe_relaunch_outside_debugger(args)
    _configure_torch_runtime()
    args.dataset_class_dir = None

    # logging
    now = datetime.now()
    now = now.strftime("%Y%m%d-%H:%M:%S")
    args.now = now
    args.log_dir = str(Path(args.log_dir))
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(filename=str(Path(args.log_dir) / f'eval-{now}.log'))
    log = logging.getLogger('bert_tune')
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    logging.raiseExceptions = False
    sys.stderr = LoggerWritter(log.warning)

    args = add_args(args)
    _validate_local_inputs(args)
    log_args(args, log)
    args.csv_output_path = str(Path(args.csv_output_path))
    Path(args.csv_output_path).parent.mkdir(parents=True, exist_ok=True)
    dm = eval_preparation(args)
    eval(dm, args)
