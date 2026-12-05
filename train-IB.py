import faulthandler
import os
import argparse
import logging
import signal
import faulthandler
import sys
from bootstrap_runtime import bootstrap_local_imports

# 1. 启用 faulthandler
faulthandler.enable()

# 2. (可选) 将崩溃日志同时记录到文件，防止屏幕滚动太快看不清
f = open('crash_log.txt', 'w')
faulthandler.enable(file=f)
import sys
import threading
from datetime import datetime
from pathlib import Path

import torch
print("Torch:", torch.__version__)
print("CUDA:", torch.version.cuda)
print("BF16 supported:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")


os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('PYTHONFAULTHANDLER', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('TORCH_USE_CUDA_DSA', '1')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')

faulthandler.enable(all_threads=True)
PROJECT_ROOT = Path(__file__).resolve().parent
DEBUGGER_BYPASS_ENV = 'FINETUNE_MISTRAL_BYPASS_DEBUGGER'
DEFAULT_DATASET_DF_DIR = '/home/huaming/CRLLM/Our_mistral_transformer/mine_fintune/data'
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
DEFAULT_MINE_IB_GRAPH_PATH = str(PROJECT_ROOT / 'datasets' / 'batch_Node_raw_lambda.npy')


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


def _cli_requests_cuda(default_device='cuda:0'):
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
    if not _cli_requests_cuda(default_device='cuda:0'):
        return

    print(
        'PyCharm debugger detected before module import. Restarting training in a plain child process without the IDE debugger to avoid debugger-related crashes.',
        file=sys.stderr,
        flush=True,
    )
    _reexec_outside_debugger('Training')


_early_bypass_debugger()
bootstrap_local_imports(PROJECT_ROOT, LOCAL_IMPORT_MODULES)

import torch

from models import DfModel as DM
from utils import log_args, add_args, LoggerWritter, resolve_default_mistral_model_path
from causal_graph_support import prepare_causal_graph_assets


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
        'PyCharm debugger detected with CUDA training. Restarting this script in a plain child process without the IDE debugger to avoid native crashes.',
        file=sys.stderr,
        flush=True,
    )
    _reexec_outside_debugger('Training')


def _validate_local_inputs(args):
    if args.dataset_df_dir is not None and not Path(args.dataset_df_dir).expanduser().exists():
        raise FileNotFoundError(f'dataset_df_dir does not exist: {args.dataset_df_dir}')

    pretrained_model = str(args.pretrained_model)
    model_path = Path(pretrained_model).expanduser()
    if pretrained_model.startswith(('/', '.', '~')) and not model_path.exists():
        raise FileNotFoundError(
            f'Local pretrained_model path does not exist: {args.pretrained_model}'
        )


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


def _texts_for_length_filter(df, args, use_finetune_format=False):
    if use_finetune_format:
        if args.y_col not in df.columns:
            raise KeyError(
                f'y_col `{args.y_col}` does not exist; available columns: {list(df.columns)}'
            )
        return [
            ''.join(_build_finetune_prompt_completion(row, args))
            for _, row in df.iterrows()
        ]

    if args.text_col not in df.columns:
        raise KeyError(
            f'text_col `{args.text_col}` does not exist; available columns: {list(df.columns)}'
        )
    return df[args.text_col].fillna('').astype(str).tolist()


def _token_lengths(texts, tokenizer, batch_size):
    lengths = []
    text_list = list(texts)
    for start in range(0, len(text_list), batch_size):
        batch = [str(text) for text in text_list[start:start + batch_size]]
        if not batch:
            continue
        encoded = tokenizer(
            batch,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        lengths.extend(len(input_ids) for input_ids in encoded['input_ids'])
    return lengths


def _apply_lenth_filter_to_splits(dm, args, tokenizer):
    if not getattr(args, 'use_lenth_filter', True):
        log.info('Skipped token-length filtering because --no-use_lenth_filter is set.')
        return

    split_attrs = _normalise_lenth_filter_splits(getattr(args, 'lenth_filter_splits', None))
    if not split_attrs:
        log.info('Skipped token-length filtering because no splits were selected.')
        return

    length_col = getattr(args, 'lenth_filter_length_col', 'token_length')
    max_tokens = int(getattr(args, 'lenth_filter_max_tokens', 400))
    batch_size = max(1, int(getattr(args, 'lenth_filter_batch_size', 512)))
    use_finetune_format = bool(getattr(args, 'lenth_filter_use_finetune_format', False))

    for split_attr in split_attrs:
        if not hasattr(dm, split_attr):
            continue
        df = getattr(dm, split_attr)
        if df is None:
            continue

        before_count = len(df)
        filtered = df.copy()
        texts = _texts_for_length_filter(
            filtered,
            args,
            use_finetune_format=use_finetune_format,
        )
        filtered.loc[:, length_col] = _token_lengths(
            texts,
            tokenizer,
            batch_size,
        )
        filtered = filtered[filtered[length_col] < max_tokens].reset_index(drop=True)
        after_count = len(filtered)

        if after_count == 0 and not getattr(args, 'allow_empty_lenth_filter_split', False):
            raise ValueError(
                f'token-length filtering removed every sample from {split_attr}. '
                f'before={before_count}, max_tokens={max_tokens}, length_col={length_col}. '
                'Raise --lenth_filter_max_tokens or pass --allow_empty_lenth_filter_split.'
            )

        setattr(dm, split_attr, filtered)
        log.info(
            'Applied token-length filtering to %s: kept %s/%s samples '
            'with %s < %s. use_finetune_format=%s.',
            split_attr,
            after_count,
            before_count,
            length_col,
            max_tokens,
            use_finetune_format,
        )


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

    split_names = ('df_train', 'df_val', 'df_test')
    applied_splits = []
    for split_name in split_names:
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
        'Applied IB Yes/No prompt template to text column `%s` for splits: %s. '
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


def _apply_completion_only_finetune_format(dm, args):
    if not getattr(args, 'causal_lm_completion_loss', False):
        return

    args.finetune_prompt_col = FINETUNE_PROMPT_COL
    args.finetune_completion_col = FINETUNE_COMPLETION_COL

    split_names = ('df_train', 'df_val', 'df_test')
    applied_splits = []
    for split_name in split_names:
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
        full_texts = []
        for _, row in df.iterrows():
            prompt, completion = _build_finetune_prompt_completion(row, args)
            prompts.append(prompt)
            completions.append(completion)
            full_texts.append(prompt + completion)

        df.loc[:, FINETUNE_PROMPT_COL] = prompts
        df.loc[:, FINETUNE_COMPLETION_COL] = completions
        df.loc[:, args.text_col] = full_texts
        applied_splits.append(split_name)

    log.info(
        'Applied completion-only causal-LM fine-tuning format to splits: %s. '
        'Prompt template: %s; completion labels: %s',
        ', '.join(applied_splits),
        PROMPT_TMPL_FINETUNE_CLS2,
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


def _format_sample_value(value, max_chars=1000):
    text = str(value)
    if len(text) <= max_chars:
        return text
    return f'{text[:max_chars]}... <truncated, total_chars={len(text)}>'


def _print_pre_finetune_sample(dm, args):
    if not hasattr(dm, 'df_train') or dm.df_train is None or len(dm.df_train) == 0:
        log.warning('No training sample is available to print before fine-tuning.')
        return

    sample = dm.df_train.iloc[0].to_dict()
    text_col = getattr(args, 'text_col', None)
    y_col = getattr(args, 'y_col', None)
    lines = [
        '===== Pre-finetuning training sample example =====',
        f'sample_index: 0',
    ]
    if text_col in sample:
        lines.append(f'{text_col}: {_format_sample_value(sample[text_col])}')
    if y_col in sample:
        lines.append(f'{y_col}: {_format_sample_value(sample[y_col])}')

    extra_columns = [
        column for column in sample.keys()
        if column not in {text_col, y_col}
    ]
    if extra_columns:
        lines.append('extra_columns:')
        for column in extra_columns:
            lines.append(f'  {column}: {_format_sample_value(sample[column])}')
    lines.append('===== End pre-finetuning sample example =====')

    message = '\n'.join(lines)
    print(message, flush=True)
    log.info(message)


def train(args):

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

    log.info('Get tokenizer for filtering and dataset preparation:')
    dm.set_device()
    dm.get_tokenizer()
    _apply_lenth_filter_to_splits(dm, args, dm.tokenizer)

    _apply_completion_only_finetune_format(dm, args)
    _apply_unified_ib_prompt(dm, args)
    _print_pre_finetune_sample(dm, args)

    _ensure_completion_only_max_length(dm, args, dm.tokenizer)

    log.info('Begin grid search:')
    dm.grid_search()


def _normalize_class_weight_arg(args):
    class_weight = getattr(args, 'class_weight', None)
    if class_weight is None or isinstance(class_weight, str):
        return
    if isinstance(class_weight, (list, tuple)):
        args.class_weight = ','.join(str(item) for item in class_weight)
        return
    args.class_weight = str(class_weight)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # dataset related
    # chooce one of the two options below:
    # (1):
    parser.add_argument('--dataset_df_path', type=str,
                        default=None, help='dataset dataframe input path')
    parser.add_argument('--dataset_split', nargs='*', type=float, default=[
                        0.8, 0.1], help='define dataset training and validation splits proportions')
    # (2):
    parser.add_argument('--dataset_df_dir', type=str,
                        default=DEFAULT_DATASET_DF_DIR, help='dataset dataframe splits input dir')
    parser.add_argument('--splits_filename', nargs='*',
                        type=str, default=['train.csv', 'dev.csv', 'test.csv'])
    # dataset customization
    parser.add_argument('--dataset_class_dir', type=str, default=None,
                        help='a path to the dataset class that wants to use')
    parser.add_argument('--dataset_class_name', type=str, default='Dataset')

    parser.add_argument('--text_col', type=str, default='input')
    parser.add_argument('--y_col', type=str, default='label')
    parser.add_argument('--label_names', nargs='*', type=str, default=None,
                        help='ordered label names matching the integer ids in the dataset; for MNLI checkpoints the default is contradiction neutral entailment')
    parser.add_argument('--num_numeric_features', type=int, default=0)
    parser.add_argument('--numeric_features_col',
                        nargs='*', type=str, default=None)
    parser.add_argument('--class_weight', type=str, default=None,
                        help='"automatic" or written as the strong format of a list, e.g., "1,10"')

    # macro settings
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--allow_debugger', action=argparse.BooleanOptionalAction, default=False,
                        help='run under the IDE debugger without auto-restarting outside the debugger')
    parser.add_argument('--model_save_dir', type=str, default='/home/huaming/CRLLM/Our_mistral_transformer/mine_fintune/model_save')
    parser.add_argument('--log_dir', type=str, default='/home/huaming/CRLLM/Our_mistral_transformer/mine_fintune/log')
    parser.add_argument('--csv_output_path', type=str, default='/home/huaming/CRLLM/Our_mistral_transformer/mine_fintune/log/eval_predictions.csv')  # .csv

    # load checkpoint
    parser.add_argument('--model_load_path', type=str, default=None)
    parser.add_argument('--save_every_log_checkpoint', action=argparse.BooleanOptionalAction, default=False,
                        help='save a full checkpoint each time training metrics are logged; disabled by default to avoid filling the disk during grid search')
    parser.add_argument('--save_best_checkpoint', action=argparse.BooleanOptionalAction, default=True,
                        help='save the current best validation checkpoint')
    parser.add_argument('--fail_on_checkpoint_error', action=argparse.BooleanOptionalAction, default=False,
                        help='treat checkpoint save failures as fatal instead of warning and continuing')

    # training task related
    parser.add_argument('--output_type', type=str, default='binary',
                        choices=['binary', 'categorical', 'real'])
    # if output_type is categorical
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--iter_time_span', type=int, default=1000)
    parser.add_argument('--optimizer', type=str, default='sgd',
                        choices=['adamw', 'adam', 'rmsprop', 'sgd'])
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument('--optimizer_foreach', action=argparse.BooleanOptionalAction, default=False,
                        help='use foreach optimizer kernels for Adam/AdamW; disabling this reduces peak optimizer-step memory')
    parser.add_argument('--optimizer_fused', action=argparse.BooleanOptionalAction, default=False,
                        help='use fused Adam/AdamW kernels when supported by the current torch build')
    # if optimizer == adamw:
    parser.add_argument('--adamw_epsilon', type=float, default=1e-8)
    parser.add_argument('--adamw_warmup_steps', type=int, default=0)

    # pretrained model related
    parser.add_argument('--use_lenth_filter', action=argparse.BooleanOptionalAction, default=True,
                        help='filter selected dataframe splits with the token-length logic from lenth.py before building datasets')
    parser.add_argument('--lenth_filter_splits', nargs='*', type=str,
                        default=['train', 'val', 'test'],
                        help='dataset splits filtered by lenth.py; supports train, val/dev, and test')
    parser.add_argument('--lenth_filter_max_tokens', type=int, default=400,
                        help='keep samples whose lenth.py token count is strictly smaller than this value')
    parser.add_argument('--max_length', type=int, default=512,
                        help='the input length for bert')
    parser.add_argument('--cache_tokenization', action=argparse.BooleanOptionalAction, default=True,
                        help='pre-tokenize train/val/test once and cache input_ids/attention_mask in the dataset')
    parser.add_argument('--tokenization_batch_size', type=int, default=512,
                        help='batch size used when pre-tokenizing and caching the dataset')
    parser.add_argument('--tokenizer_use_fast', action=argparse.BooleanOptionalAction, default=True,
                        help='prefer the fast tokenizer implementation when the checkpoint provides one')
    parser.add_argument('--dataloader_num_workers', type=int, default=0,
                        help='number of worker processes used by each DataLoader')
    parser.add_argument('--pin_memory', action=argparse.BooleanOptionalAction, default=True,
                        help='pin host memory in the DataLoader for faster host-to-device transfer')
    parser.add_argument('--persistent_workers', action=argparse.BooleanOptionalAction, default=True,
                        help='keep DataLoader workers alive across epochs when num_workers > 0')
    parser.add_argument('--pretrained_model', type=str,
                        default=resolve_default_mistral_model_path(),
                        help='huggingface model name or local checkpoint path')
    parser.add_argument('--trust_remote_code', action='store_true',
                        help='allow loading custom modeling/tokenizer code from the checkpoint')
    parser.add_argument('--use_lora', action=argparse.BooleanOptionalAction, default=False,
                        help='disabled in our_method_mistral; this training path does not use LoRA adapters')
    parser.add_argument('--lora_r', type=int, default=12)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.05)
    parser.add_argument('--lora_target_modules', nargs='*', type=str, default=None)
    parser.add_argument('--gradient_checkpointing', action=argparse.BooleanOptionalAction, default=False,
                        help='enable gradient checkpointing to reduce activation memory')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8)
    parser.add_argument('--torch_dtype', type=str, default='auto',
                        choices=['auto', 'float32', 'float16', 'bfloat16'],
                        help='dtype used when loading the pretrained backbone')
    parser.add_argument('--attn_implementation', type=str, default='eager',
                        choices=['auto', 'eager', 'sdpa', 'flash_attention_2'],
                        help='attention backend used by decoder models; eager is slower but the most stable')
    parser.add_argument('--use_amp', action=argparse.BooleanOptionalAction, default=False,
                        help='use CUDA autocast during forward passes when running float16/bfloat16')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0,
                        help='clip gradient norm to avoid exploding updates; <=0 disables clipping')
    parser.add_argument('--skip_nonfinite_batches', action=argparse.BooleanOptionalAction, default=True,
                        help='skip batches whose loss becomes NaN/Inf instead of crashing immediately')
    parser.add_argument('--rollback_nonfinite_updates', action=argparse.BooleanOptionalAction, default=True,
                        help='restore the last finite trainable parameters when logits/loss/grad/params become NaN/Inf')
    parser.add_argument('--nonfinite_lr_decay', type=float, default=0.5,
                        help='multiply optimizer lr by this factor after a non-finite batch or update')
    parser.add_argument('--max_trainable_snapshot_gib', type=float, default=8.0,
                        help='maximum host RAM used for trainable-parameter rollback snapshots')
    parser.add_argument('--multi_gpu_strategy', type=str, default='model_parallel',
                        choices=['auto', 'none', 'data_parallel', 'model_parallel'],
                        help='multi-GPU strategy; Mistral causal-graph training defaults to two-GPU model-parallel to avoid OOM')
    parser.add_argument('--multi_gpu_devices', nargs='*', type=int, default=[0, 1],
                        help='CUDA device ids used for multi-GPU training; defaults to GPUs 0 and 1')
    parser.add_argument('--allow_mistral_model_parallel', action=argparse.BooleanOptionalAction, default=True,
                        help='allow HuggingFace device_map model-parallel for Mistral; enabled because single-GPU training can OOM')
    parser.add_argument('--allow_cpu_offload', action=argparse.BooleanOptionalAction, default=False,
                        help='allow device_map loading to offload modules to CPU; disabled by default for speed and stability')
    parser.add_argument('--disable_causal_graph', action=argparse.BooleanOptionalAction, default=False,
                        help='disable causal-graph-guided precise fine-tuning and use the original LLaMA fine-tuning flow')
    parser.add_argument('--graph_model_name_or_path', type=str,
                        default=resolve_default_mistral_model_path())
    parser.add_argument('--graph_layer_start', type=int, default=0)
    parser.add_argument('--graph_layer_end', type=int, default=31)
    parser.add_argument('--graph_device', type=str, default='cuda')
    parser.add_argument(
        '--graph_path',
        type=str,
        default='/home/huaming/CRLLM/Our_mistral_transformer/datasets/mine_ib_scores/dynamic_router_l0_31_beta_1.npy',
        help='MINE/causal graph matrix; entries greater than --mine_graph_threshold select the corresponding heads',
    )
    parser.add_argument(
        '--vars_path',
        type=str,
        default='/home/huaming/CRLLM/Our_mistral_transformer/datasets/mine_ib_scores/dynamic_router_variables_l0_31_train_beta_1.txt',
        help='Variable-name txt file matching --graph_path, e.g. idx<TAB>L20_H0<TAB>layer=20',
    )
    parser.add_argument('--heads_save_path', type=str, default=None)
    parser.add_argument('--precise_level', type=int, default=4)
    parser.add_argument('--rescale', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--update_causal_graph_mlp', action=argparse.BooleanOptionalAction, default=False,
                        help='when causal-graph precise fine-tuning is enabled, also update the MLP in each selected causal layer')
    parser.add_argument('--mine_graph_positive_edges', action=argparse.BooleanOptionalAction, default=True,
                        help='select heads directly from graph entries greater than --mine_graph_threshold')
    parser.add_argument('--mine_graph_threshold', type=float, default=0.25,
                        help='heads incident to graph entries greater than this value are updated')
    parser.add_argument('--mine_ib_select_top_k', action=argparse.BooleanOptionalAction, default=64,
                        help='when graph_path points to MINE-IB scores, select the highest-scoring top-k attention heads directly; disabled by default for Router probability threshold selection')
    parser.add_argument('--mine_ib_top_k_heads', type=int, default=64,
                        help='number of highest-scoring attention heads selected from MINE-IB scores')
    parser.add_argument('--causal_graph_max_length_cap', type=int, default=0,
                        help='deprecated compatibility option; max_length is no longer capped automatically in causal-graph precise fine-tuning')
    parser.add_argument('--model_parallel_reserve_gib', type=int, default=4,
                        help='reserve this many GiB per CUDA device when building the two-GPU model-parallel max_memory map')

    # training hyperparameters related
    parser.add_argument('--n_epochs', type=int, default=3)
    # hyperparams below will have accompanying current value as attributes in args.
    # For example, <batch_size> will have accompanying value <batch_size_curr> in the actual training.
    parser.add_argument('--batch_size', nargs='*', type=int,
                        default=[1])  # list for searching hyperms
    parser.add_argument('--dropout_rate', nargs='*', type=float,
                        default=[0.1])  # list for searching hyperms
    parser.add_argument('--lr', nargs='*', type=float,
                        default=[20e-4])  # list for searching hyperms
    # list for searching hyperms, a list of list
    parser.add_argument('--hidden_dim_curr', nargs='*', type=int, default=None)

    args = parser.parse_args()
    _maybe_relaunch_outside_debugger(args)
    _configure_torch_runtime()

    # logging
    now = datetime.now()
    now = now.strftime("%Y%m%d-%H:%M:%S")
    args.now = now
    args.log_dir = str(Path(args.log_dir))
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(filename=str(Path(args.log_dir) / f'train-{now}.log'))
    handler.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    log = logging.getLogger('bert_tune')
    log.handlers.clear()
    log.propagate = False
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    logging.raiseExceptions = False
    sys.stdout = LoggerWritter(log.info, fallback_stream=sys.__stdout__)
    sys.stderr = LoggerWritter(log.warning, fallback_stream=sys.__stderr__)

    try:
        log.info('Initializing MINE-IB graph-guided Mistral fine-tuning run for our_method_mistral.')
        args = add_args(args)
        visible_cuda_devices = torch.cuda.device_count() if torch.cuda.is_available() else 0
        log.info(
            'Resolved runtime config: visible_cuda_devices=%s, device=%s, multi_gpu_strategy=%s, '
            'multi_gpu_devices=%s, model_parallel=%s, dataparallel=%s, causal_graph_safe_mode=%s',
            visible_cuda_devices,
            getattr(args, 'device', 'cpu'),
            getattr(args, 'multi_gpu_strategy', 'none'),
            getattr(args, 'multi_gpu_devices', None),
            getattr(args, 'model_parallel', False),
            getattr(args, 'dataparallel', False),
            getattr(args, 'causal_graph_safe_mode', False),
        )
        log.info(
            'Resolved memory-sensitive args: pretrained_model=%s, torch_dtype=%s, use_amp=%s, '
            'attn_implementation=%s, max_length=%s, causal_graph_max_length_cap=%s, '
            'precise_level=%s, update_causal_graph_mlp=%s, optimizer=%s, gradient_checkpointing=%s',
            getattr(args, 'pretrained_model', None),
            getattr(args, 'torch_dtype', None),
            getattr(args, 'use_amp', None),
            getattr(args, 'attn_implementation', None),
            getattr(args, 'max_length', None),
            getattr(args, 'causal_graph_max_length_cap', None),
            getattr(args, 'precise_level', None),
            getattr(args, 'update_causal_graph_mlp', None),
            getattr(args, 'optimizer', None),
            getattr(args, 'gradient_checkpointing', None),
        )
        log.info(
            'Resolved causal-graph assets: graph_path=%s, vars_path=%s, graph_layers=[%s, %s], '
            'mine_graph_positive_edges=%s, mine_graph_threshold=%s, mine_ib_select_top_k=%s, '
            'mine_ib_top_k_heads=%s',
            getattr(args, 'graph_path', None),
            getattr(args, 'vars_path', None),
            getattr(args, 'graph_layer_start', None),
            getattr(args, 'graph_layer_end', None),
            getattr(args, 'mine_graph_positive_edges', None),
            getattr(args, 'mine_graph_threshold', None),
            getattr(args, 'mine_ib_select_top_k', None),
            getattr(args, 'mine_ib_top_k_heads', None),
        )
        if getattr(args, 'use_lora', False):
            log.warning('our_method_mistral does not use LoRA fine-tuning. Forcing --use_lora=False.')
            args.use_lora = False
        _validate_local_inputs(args)
        log_args(args, log)
        if args.model_save_dir is None:
            raise ValueError('--model_save_dir is required for training.')

        args.heads_save_path = prepare_causal_graph_assets(args)
        log.info(f'heads_save_path resolved to: {args.heads_save_path}')

        args.model_save_dir = str(Path(args.model_save_dir))
        Path(args.model_save_dir).mkdir(parents=True, exist_ok=True)

        args.csv_output_path = str(Path(args.csv_output_path))
        Path(args.csv_output_path).parent.mkdir(parents=True, exist_ok=True)
        train(args)
        log.info('Training run finished successfully.')
    except SystemExit as exc:
        log.info(f'Training exited via SystemExit with code: {exc.code}')
        raise
    except Exception:
        log.exception('Training run failed with an unhandled exception.')
        raise
    print('ok')
