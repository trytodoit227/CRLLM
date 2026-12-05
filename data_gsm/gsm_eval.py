import argparse
import faulthandler
import os
import re
import sys
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch
from tqdm import tqdm

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('PYTHONFAULTHANDLER', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
os.environ.setdefault('TQDM_DISABLE', '1')
faulthandler.enable(all_threads=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from bootstrap_runtime import bootstrap_local_imports  # noqa: E402

bootstrap_local_imports(PROJECT_ROOT, ('utils', 'models'))


def _configure_runtime_tmpdir():
    candidates = []
    for env_name in ('TMPDIR', 'TMP', 'TEMP'):
        env_value = os.environ.get(env_name)
        if env_value:
            candidates.append(Path(env_value).expanduser())
    candidates.extend([
        Path('/tmp/our_method_llama_tmp'),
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

from models import load_model_checkpoint  # noqa: E402
import utils as finetune_utils  # noqa: E402

log_args = finetune_utils.log_args
setup_runtime_logging = finetune_utils.setup_runtime_logging
resolve_default_llama_model_path = finetune_utils.resolve_default_qwen_model_path


def _safe_import_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            'gsm_eval.py requires pandas + parquet engine (e.g. pyarrow). '
            'Please install: pip install pandas pyarrow'
        ) from exc
    return pd


def _to_text(value):
    if value is None:
        return ''
    if isinstance(value, float) and str(value) == 'nan':
        return ''
    return str(value)


def _find_column(columns, candidates):
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _resolve_device(device_arg):
    if device_arg == 'flexible':
        if torch.cuda.is_available():
            return 'cuda:0'
        raise RuntimeError(
            'CUDA is not available, but gsm_eval.py is configured to avoid CPU inference. '
            'Run on a CUDA machine or pass --allow_cpu --device cpu for a slow debug run.'
        )
    if device_arg == 'cpu':
        return 'cpu'
    if 'cuda' in str(device_arg).lower() and not torch.cuda.is_available():
        raise RuntimeError(f'CUDA device requested but CUDA is not available: {device_arg}')
    return device_arg


def _uses_hf_device_map(model) -> bool:
    device_map = getattr(model, 'hf_device_map', None)
    return isinstance(device_map, dict) and len(device_map) > 0


def _device_map_uses_cpu_or_disk(model) -> bool:
    device_map = getattr(model, 'hf_device_map', None)
    if not isinstance(device_map, dict):
        return False
    for mapped_device in device_map.values():
        mapped_device = str(mapped_device).lower()
        if mapped_device == 'cpu' or mapped_device == 'disk':
            return True
    return False


def _resolve_model_input_device(model, fallback_device):
    input_embeddings = getattr(model, 'get_input_embeddings', lambda: None)()
    if input_embeddings is not None and hasattr(input_embeddings, 'weight'):
        return input_embeddings.weight.device

    first_param = next(model.parameters(), None)
    if first_param is not None:
        return first_param.device

    return torch.device(fallback_device)


def _resolve_model_load_path(model_load_path):
    """
    Resolve model_load_path to a concrete checkpoint target.

    Supports:
      1) direct file path (.pt/.bin/.safetensors)
      2) LoRA adapter directory (contains adapter_config.json)
      3) directory containing one or more .pt files (pick latest mtime)
    """
    path = Path(str(model_load_path)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f'model_load_path does not exist: {model_load_path}')

    if path.is_file():
        return str(path), 'file'

    if (path / 'adapter_config.json').exists():
        return str(path), 'adapter_dir'

    pt_files = sorted(path.glob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True)
    if pt_files:
        return str(pt_files[0]), 'pt_file_in_dir'

    raise FileNotFoundError(
        f'No loadable checkpoint found in directory: {path}. '
        'Expected adapter_config.json or at least one *.pt file.'
    )


def _load_checkpoint_for_generation(model, args, device):
    """
    Load checkpoint for CausalLM generation.

    Fallback behavior:
      If a sequence-classification checkpoint (contains score.* head) is loaded
      into CausalLM (expects lm_head.*), keep shared backbone weights and ignore
      incompatible head keys.
    """
    try:
        return load_model_checkpoint(
            model,
            args.model_load_path,
            args=args,
            # Keep checkpoint loading on CPU first, then move model to target device.
            # This mirrors eval.py's robust map_location handling and is safer on low VRAM.
            device='cpu',
            is_trainable=False,
        )
    except RuntimeError as exc:
        error_text = str(exc)
        head_mismatch = (
            'Missing key(s) in state_dict' in error_text
            and 'lm_head.weight' in error_text
            and 'Unexpected key(s) in state_dict' in error_text
            and ('score.' in error_text or 'classifier.' in error_text)
        )
        if not head_mismatch:
            raise

        state_dict = torch.load(args.model_load_path, map_location='cpu')
        state_dict = finetune_utils.modify_dict_from_dataparallel(state_dict, args)
        # Drop classifier-only head params and load common backbone params.
        filtered_state = {
            key: value for key, value in state_dict.items()
            if not (key.startswith('score.') or key.startswith('classifier.'))
        }
        incompatible = model.load_state_dict(filtered_state, strict=False)
        print(
            'Checkpoint head mismatch detected (SeqCls -> CausalLM). '
            f'Loaded shared backbone weights with strict=False. '
            f'missing={list(incompatible.missing_keys)}, '
            f'unexpected={list(incompatible.unexpected_keys)}'
        )
        return model


def _build_prompt(question):
    return (
        'Solve the math word problem.\n'
        'You may reason briefly, but your final line must be exactly:\n'
        '#### <number>\n\n'
        f'Question: {question}\n'
        'Answer:'
    )


def _to_decimal_str(text):
    cleaned = _to_text(text).strip()
    if not cleaned:
        return None

    cleaned = cleaned.replace(',', '')
    cleaned = cleaned.replace('$', '')
    cleaned = cleaned.replace('¥', '')
    cleaned = cleaned.strip()
    if cleaned.endswith('.'):
        cleaned = cleaned[:-1]

    if cleaned.endswith('%'):
        cleaned = cleaned[:-1].strip()

    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None

    normalized = format(number.normalize(), 'f')
    if '.' in normalized:
        normalized = normalized.rstrip('0').rstrip('.')
    if normalized == '-0':
        normalized = '0'
    return normalized


def _extract_last_number(text):
    src = _to_text(text)
    marker_match = re.search(r'####\s*([\-+]?\$?\d[\d,]*(?:\.\d+)?)', src)
    if marker_match:
        return _to_decimal_str(marker_match.group(1))

    candidates = re.findall(r'[\-+]?\$?\d[\d,]*(?:\.\d+)?%?', src)
    if not candidates:
        return None
    return _to_decimal_str(candidates[-1])


def _read_dataset(args):
    pd = _safe_import_pandas()
    df = pd.read_parquet(args.dataset_path)

    question_col = args.question_col or _find_column(
        df.columns,
        ['question', 'input', 'prompt', 'instruction']
    )
    answer_col = args.answer_col or _find_column(
        df.columns,
        ['answer', 'label', 'target', 'output', 'solution']
    )
    if question_col is None or answer_col is None:
        raise ValueError(
            'Failed to infer required columns from parquet. '
            f'Available columns: {list(df.columns)}. '
            'Please pass --question_col and --answer_col explicitly.'
        )
    return df, question_col, answer_col


def _load_model_and_tokenizer(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(args.pretrained_model),
        trust_remote_code=args.trust_remote_code,
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = 'left'

    resolved_device = _resolve_device(args.device)
    if resolved_device == 'cpu' and not getattr(args, 'allow_cpu', False):
        raise RuntimeError(
            'Refusing to run GSM generation on CPU. '
            'Use a CUDA device, or pass --allow_cpu --device cpu only for slow debugging.'
        )

    effective_torch_dtype = args.torch_dtype
    if effective_torch_dtype == 'auto' and resolved_device != 'cpu':
        # GSM generation is much faster when the full 7B model fits on GPU.
        # Loading auto dtype without a device_map can otherwise keep weights in fp32.
        effective_torch_dtype = 'float16'

    dtype = None
    if effective_torch_dtype == 'float16':
        dtype = torch.float16
    elif effective_torch_dtype == 'bfloat16':
        dtype = torch.bfloat16
    elif effective_torch_dtype == 'float32':
        dtype = torch.float32

    model_kwargs = {'trust_remote_code': args.trust_remote_code}
    if dtype is not None:
        model_kwargs['torch_dtype'] = dtype
    if args.attn_implementation != 'auto':
        model_kwargs['attn_implementation'] = args.attn_implementation

    use_auto_device_map = (
        resolved_device != 'cpu'
        and getattr(args, 'model_device_map', 'none') == 'auto'
    )
    if use_auto_device_map:
        model_kwargs['device_map'] = 'auto'
        model_kwargs['low_cpu_mem_usage'] = True
    elif resolved_device != 'cpu':
        model_kwargs['low_cpu_mem_usage'] = True

    try:
        model = AutoModelForCausalLM.from_pretrained(str(args.pretrained_model), **model_kwargs)
    except torch.cuda.OutOfMemoryError:
        if resolved_device == 'cpu' or not getattr(args, 'fallback_to_auto_device_map', True):
            raise
        torch.cuda.empty_cache()
        fallback_kwargs = dict(model_kwargs)
        fallback_kwargs['device_map'] = 'auto'
        fallback_kwargs['low_cpu_mem_usage'] = True
        print(
            'GPU OOM while loading the full model. Falling back to device_map=auto; '
            'this may offload layers to CPU and run much slower.'
        )
        model = AutoModelForCausalLM.from_pretrained(str(args.pretrained_model), **fallback_kwargs)
    except RuntimeError as exc:
        error_text = str(exc).lower()
        if (
            resolved_device == 'cpu'
            or not getattr(args, 'fallback_to_auto_device_map', True)
            or 'out of memory' not in error_text
        ):
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        fallback_kwargs = dict(model_kwargs)
        fallback_kwargs['device_map'] = 'auto'
        fallback_kwargs['low_cpu_mem_usage'] = True
        print(
            'GPU OOM while loading the full model. Falling back to device_map=auto; '
            'this may offload layers to CPU and run much slower.'
        )
        model = AutoModelForCausalLM.from_pretrained(str(args.pretrained_model), **fallback_kwargs)

    if _device_map_uses_cpu_or_disk(model) and not getattr(args, 'allow_cpu_offload', False):
        raise RuntimeError(
            'HuggingFace device_map placed part of the model on CPU/disk, which makes GSM eval very slow. '
            'Free GPU memory, reduce model size, or explicitly pass --allow_cpu_offload if you accept slow offload.'
        )

    if args.model_load_path:
        resolved_path, checkpoint_kind = _resolve_model_load_path(args.model_load_path)
        args.model_load_path = resolved_path
        if checkpoint_kind in ['file', 'pt_file_in_dir'] and getattr(args, 'use_lora', False):
            # Full-weight checkpoints should be loaded with use_lora=False.
            args.use_lora = False
        elif checkpoint_kind == 'adapter_dir' and not getattr(args, 'use_lora', False):
            args.use_lora = True
        model = _load_checkpoint_for_generation(model, args, resolved_device)
    model.eval()
    if not _uses_hf_device_map(model):
        device = torch.device(resolved_device)
        model.to(device)
    else:
        device = _resolve_model_input_device(model, resolved_device)
        print(
            'Model is using HuggingFace device_map placement. If you see CPU/meta offload, '
            'evaluation will be slow; use --model_device_map none when the model fits in GPU memory.'
        )
    return model, tokenizer, device


def _iter_eval_examples(df, question_col, answer_col):
    for row in df.itertuples(index=False):
        row_dict = row._asdict()
        question = _to_text(row_dict.get(question_col)).strip()
        gold_text = _to_text(row_dict.get(answer_col)).strip()
        if not question or not gold_text:
            continue

        gold = _extract_last_number(gold_text)
        if gold is None:
            continue

        yield {
            'question': question,
            'gold_answer_text': gold_text,
            'gold': gold,
            'prompt': _build_prompt(question),
        }


def _chunks(items, chunk_size):
    for start in range(0, len(items), chunk_size):
        yield items[start:start + chunk_size]


def evaluate(args):
    df, question_col, answer_col = _read_dataset(args)
    model, tokenizer, device = _load_model_and_tokenizer(args)

    total = 0
    correct = 0
    records = []
    examples = list(_iter_eval_examples(df, question_col, answer_col))

    iterator = tqdm(
        _chunks(examples, max(1, int(args.batch_size))),
        total=(len(examples) + max(1, int(args.batch_size)) - 1) // max(1, int(args.batch_size)),
        disable=not args.show_progress,
    )
    for batch in iterator:
        inputs = tokenizer(
            [example['prompt'] for example in batch],
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=int(args.max_input_length),
        )
        inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}

        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        prompt_width = inputs['input_ids'].shape[1]
        decoded_batch = tokenizer.batch_decode(
            generated[:, prompt_width:],
            skip_special_tokens=True,
        )
        for example, pred_text in zip(batch, decoded_batch):
            pred_text = pred_text.strip()
            pred = _extract_last_number(pred_text)
            if pred is None:
                pred = 'UNK'

            is_correct = int(pred == example['gold'])
            total += 1
            correct += is_correct
            records.append({
                'question': example['question'],
                'gold_answer_text': example['gold_answer_text'],
                'gold': example['gold'],
                'pred': pred,
                'correct': is_correct,
                'raw_generation': pred_text,
            })

    accuracy = (correct / total) if total else 0.0
    return accuracy, total, correct, records


def _save_results(records, args):
    pd = _safe_import_pandas()
    output_path = Path(args.csv_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_path, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset_path',
        type=str,
        default=str(PROJECT_ROOT / 'data_gsm' / 'test-00000-of-00001.parquet'),
    )
    parser.add_argument('--question_col', type=str, default=None)
    parser.add_argument('--answer_col', type=str, default=None)

    parser.add_argument('--device', type=str, default='flexible')
    parser.add_argument(
        '--allow_cpu',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='allow intentionally slow CPU-only GSM generation for debugging',
    )
    parser.add_argument(
        '--pretrained_model',
        type=str,
        default=resolve_default_llama_model_path(),
        help='huggingface model name or local checkpoint path',
    )
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--use_lora', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        '--dataparallel',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='compatibility flag for checkpoint loading; keep disabled for gsm_eval',
    )
    parser.add_argument(
        '--model_load_path',
        type=str,
        default='/home/swufe/DHM/Our_method_llm/code/our_qwen/mine_fintune/model_save',#'/home/swufe/DHM/Our_method_llm/code/our_method_llama/model_save',
        help='checkpoint file, LoRA adapter dir, or a directory containing *.pt checkpoints',
    )
    parser.add_argument(
        '--torch_dtype',
        type=str,
        default='auto',
        choices=['auto', 'float32', 'float16', 'bfloat16'],
    )
    parser.add_argument(
        '--model_device_map',
        type=str,
        default='none',
        choices=['none', 'auto'],
        help='none loads the full model onto the target device for speed; auto may offload to CPU and is slower',
    )
    parser.add_argument(
        '--fallback_to_auto_device_map',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='if full-GPU loading OOMs, retry with device_map=auto; CPU/disk offload is still refused unless --allow_cpu_offload is set',
    )
    parser.add_argument(
        '--allow_cpu_offload',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='allow device_map=auto to offload model weights to CPU/disk; this is much slower',
    )
    parser.add_argument(
        '--attn_implementation',
        type=str,
        default='eager',
        choices=['auto', 'eager', 'sdpa', 'flash_attention_2'],
    )
    parser.add_argument('--max_input_length', type=int, default=1024)
    parser.add_argument('--max_new_tokens', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--show_progress', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--log_dir', type=str, default=str(PROJECT_ROOT / 'log'))
    parser.add_argument(
        '--csv_output_path',
        type=str,
        default=str(PROJECT_ROOT / 'log' / 'gsm_eval_predictions.csv'),
    )

    args = parser.parse_args()
    now = datetime.now().strftime('%Y%m%d-%H:%M:%S')
    log, log_paths = setup_runtime_logging(args.log_dir, 'gsm_eval', now)
    log.info(f'Output log path: {log_paths["output_log_path"]}')
    log_args(args, log)

    accuracy, total, correct, records = evaluate(args)
    _save_results(records, args)

    log.info(f'GSM accuracy: {accuracy:.6f} ({correct}/{total})')
    print(f'GSM accuracy: {accuracy:.6f} ({correct}/{total})')
