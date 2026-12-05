import argparse
import ast
import faulthandler
import json
import os
import re
import sys
import logging
import numbers
from collections.abc import Sequence
from datetime import datetime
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

from models import load_model_checkpoint  # noqa: E402
import utils as finetune_utils  # noqa: E402

log_args = finetune_utils.log_args
setup_runtime_logging = finetune_utils.setup_runtime_logging
resolve_default_llama_model_path = finetune_utils.resolve_default_qwen_model_path

ANSWER_LETTERS = ['A', 'B', 'C', 'D']
log = logging.getLogger('bert_tune')


def _safe_import_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            'mmlu_eval.py requires pandas + parquet engine (e.g. pyarrow). '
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


def _coerce_sequence_like(value):
    if value is None:
        return None
    if isinstance(value, (str, bytes, dict)):
        return None
    if isinstance(value, Sequence):
        return list(value)
    tolist = getattr(value, 'tolist', None)
    if callable(tolist):
        try:
            converted = tolist()
        except Exception:
            converted = None
        if isinstance(converted, (list, tuple)):
            return list(converted)
    return None


def _parse_choices(value):
    if isinstance(value, dict):
        if 'choices' in value:
            return _parse_choices(value.get('choices'))

        text_candidates = None
        for key in ['text', 'texts', 'options', 'choices', 'candidates', 'value', 'values']:
            if key in value:
                text_candidates = value.get(key)
                break

        text_candidates = _coerce_sequence_like(text_candidates)
        if text_candidates is not None:
            labels = value.get('label') or value.get('labels')
            labels = _coerce_sequence_like(labels)
            texts = [_to_text(item).strip() for item in text_candidates]
            if labels is not None and len(labels) == len(texts):
                label_to_text = {}
                for label, text in zip(labels, texts):
                    normalized_label = _to_text(label).strip().upper()
                    if normalized_label in ANSWER_LETTERS:
                        label_to_text[normalized_label] = text
                if len(label_to_text) >= 4:
                    return [label_to_text[letter] for letter in ANSWER_LETTERS]
            return [text for text in texts if text]

        if all(str(key).strip().upper() in ANSWER_LETTERS for key in value.keys()):
            normalized_map = {
                str(key).strip().upper(): _to_text(item).strip()
                for key, item in value.items()
            }
            return [normalized_map[letter] for letter in ANSWER_LETTERS if normalized_map.get(letter)]

    sequence_value = _coerce_sequence_like(value)
    if sequence_value is not None:
        if sequence_value and all(isinstance(item, dict) for item in sequence_value):
            parsed_items = []
            for item in sequence_value:
                for key in ['text', 'option', 'choice', 'content', 'value']:
                    if key in item and _to_text(item.get(key)).strip():
                        parsed_items.append(_to_text(item.get(key)).strip())
                        break
            if parsed_items:
                return parsed_items
        return [_to_text(item).strip() for item in sequence_value]

    text = _to_text(value).strip()
    if not text:
        return []

    for parser in [json.loads, ast.literal_eval]:
        try:
            parsed = parser(text)
            if isinstance(parsed, (list, tuple)):
                return [_to_text(item).strip() for item in parsed]
            if isinstance(parsed, dict):
                return _parse_choices(parsed)
        except Exception:
            continue

    lines = [line.strip() for line in re.split(r'[\n\r;]+', text) if line.strip()]
    if len(lines) >= 4:
        cleaned = [re.sub(r'^[A-Da-d][\.\)\:]\s*', '', line).strip() for line in lines]
        return cleaned

    return [segment.strip() for segment in text.split('|||') if segment.strip()]


def _normalize_gold_answer(answer_value, choices):
    if isinstance(answer_value, dict):
        for key in ['answer', 'label', 'target', 'gold', 'text', 'value']:
            if key in answer_value:
                normalized = _normalize_gold_answer(answer_value.get(key), choices)
                if normalized is not None:
                    return normalized
        for key in ['index', 'idx']:
            if key in answer_value:
                normalized = _normalize_gold_answer(answer_value.get(key), choices)
                if normalized is not None:
                    return normalized

    if isinstance(answer_value, (list, tuple)) and len(answer_value) == 1:
        return _normalize_gold_answer(answer_value[0], choices)

    if isinstance(answer_value, numbers.Integral):
        if 0 <= answer_value < 4:
            return ANSWER_LETTERS[answer_value]
        if 1 <= answer_value <= 4:
            return ANSWER_LETTERS[answer_value - 1]

    answer_text = _to_text(answer_value).strip()
    if not answer_text:
        return None

    upper = answer_text.upper()
    if upper in ANSWER_LETTERS:
        return upper

    matched_letter = re.search(r'\b([ABCD])\b', upper)
    if matched_letter:
        return matched_letter.group(1)

    if upper.isdigit():
        idx = int(upper)
        if 0 <= idx < 4:
            return ANSWER_LETTERS[idx]
        if 1 <= idx <= 4:
            return ANSWER_LETTERS[idx - 1]

    if choices:
        for idx, option_text in enumerate(choices[:4]):
            if answer_text.strip().lower() == _to_text(option_text).strip().lower():
                return ANSWER_LETTERS[idx]

    return None


def _extract_predicted_answer(text):
    upper = _to_text(text).upper()

    for pattern in [
        r'ANSWER\s*[:：]?\s*([ABCD])',
        r'OPTION\s*([ABCD])',
        r'\(([ABCD])\)',
        r'\b([ABCD])\b',
    ]:
        matched = re.search(pattern, upper)
        if matched:
            return matched.group(1)
    return None


def _resolve_single_token_variant(tokenizer, target_text: str):
    variants = [target_text, f' {target_text}', f'\n{target_text}']
    for variant in variants:
        token_ids = tokenizer.encode(variant, add_special_tokens=False)
        if len(token_ids) == 1:
            token_id = int(token_ids[0])
            token_str = tokenizer.convert_ids_to_tokens([token_id])[0]
            return {
                'target_text': target_text,
                'variant_text': variant,
                'token_id': token_id,
                'token_str': token_str,
                'fallback_used': False,
            }

    fallback_ids = tokenizer.encode(target_text, add_special_tokens=False)
    if not fallback_ids:
        raise ValueError(f"Tokenizer could not encode target text {target_text!r}")
    token_id = int(fallback_ids[0])
    token_str = tokenizer.convert_ids_to_tokens([token_id])[0]
    return {
        'target_text': target_text,
        'variant_text': target_text,
        'token_id': token_id,
        'token_str': token_str,
        'fallback_used': True,
    }


def _build_choice_token_infos(tokenizer):
    return {
        letter: _resolve_single_token_variant(tokenizer, letter)
        for letter in ANSWER_LETTERS
    }


def _build_prompt(question, choices):
    options_lines = [f'{ANSWER_LETTERS[i]}. {choices[i]}' for i in range(4)]
    return (
        'You are taking a multiple-choice exam.\n'
        'Read the question and return only one letter in {A, B, C, D}.\n\n'
        f'Question: {question}\n'
        + '\n'.join(options_lines)
        + '\n\nAnswer:'
    )


def _compute_choice_logits(model, tokenizer, prompt, device, choice_token_infos):
    inputs = tokenizer(prompt, return_tensors='pt')
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        next_token_logits = outputs.logits[:, -1, :]

    choice_scores = {
        letter: float(next_token_logits[0, info['token_id']].detach().cpu().item())
        for letter, info in choice_token_infos.items()
    }
    pred = max(choice_scores.items(), key=lambda item: item[1])[0]
    return pred, choice_scores, inputs


def _resolve_device(device_arg):
    if device_arg == 'flexible':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return device_arg


def _uses_hf_device_map(model) -> bool:
    device_map = getattr(model, 'hf_device_map', None)
    return isinstance(device_map, dict) and len(device_map) > 0


def _resolve_model_input_device(model, fallback_device):
    input_embeddings = getattr(model, 'get_input_embeddings', lambda: None)()
    if input_embeddings is not None and hasattr(input_embeddings, 'weight'):
        return input_embeddings.weight.device

    first_param = next(model.parameters(), None)
    if first_param is not None:
        return first_param.device

    return torch.device(fallback_device)


def _is_adapter_checkpoint_path(checkpoint_path: str) -> bool:
    checkpoint_dir = Path(checkpoint_path)
    return checkpoint_dir.is_dir() and (checkpoint_dir / 'adapter_config.json').exists()


def _load_checkpoint_into_causallm(model, checkpoint_path, args, device):
    checkpoint_path = str(checkpoint_path)

    if _is_adapter_checkpoint_path(checkpoint_path):
        print(f'Loading LoRA adapter checkpoint into CausalLM: {checkpoint_path}')
        return load_model_checkpoint(
            model,
            checkpoint_path,
            args=args,
            device=device,
            is_trainable=False,
        )

    checkpoint_file = Path(checkpoint_path)
    if checkpoint_file.is_dir():
        raise ValueError(
            f'--model_load_path must point to a concrete checkpoint file when evaluating a CausalLM, '
            f'got directory: {checkpoint_path}'
        )

    state_dict = torch.load(checkpoint_path, map_location='cpu')
    state_dict = finetune_utils.modify_dict_from_dataparallel(state_dict, args)
    model_state = model.state_dict()

    ignored_prefixes = (
        'score.',
        'classifier.',
        'bert.pooler.',
    )
    filtered_state_dict = {}
    ignored_keys = []
    shape_mismatch_keys = []
    unexpected_keys = []

    for key, value in state_dict.items():
        if key.startswith(ignored_prefixes):
            ignored_keys.append(key)
            continue
        if key not in model_state:
            unexpected_keys.append(key)
            continue
        if tuple(model_state[key].shape) != tuple(value.shape):
            shape_mismatch_keys.append(key)
            continue
        filtered_state_dict[key] = value

    load_result = model.load_state_dict(filtered_state_dict, strict=False)

    print(
        'Loaded backbone-compatible checkpoint weights into CausalLM: '
        f'matched={len(filtered_state_dict)}, '
        f'ignored_task_head={len(ignored_keys)}, '
        f'unexpected={len(unexpected_keys)}, '
        f'shape_mismatch={len(shape_mismatch_keys)}, '
        f'missing_after_partial_load={len(load_result.missing_keys)}'
    )
    if ignored_keys:
        preview = ', '.join(ignored_keys[:8])
        suffix = ' ...' if len(ignored_keys) > 8 else ''
        print(f'Ignored non-CausalLM task-head keys: {preview}{suffix}')
    if unexpected_keys:
        preview = ', '.join(unexpected_keys[:8])
        suffix = ' ...' if len(unexpected_keys) > 8 else ''
        print(f'Ignored checkpoint keys not present in CausalLM: {preview}{suffix}')
    if shape_mismatch_keys:
        preview = ', '.join(shape_mismatch_keys[:8])
        suffix = ' ...' if len(shape_mismatch_keys) > 8 else ''
        print(f'Ignored checkpoint keys with shape mismatch: {preview}{suffix}')

    return model


def _load_model_and_tokenizer(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = str(args.pretrained_model)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=False,
    )
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token_id is not None:
            tokenizer.pad_token = tokenizer.unk_token

    torch_dtype = None
    if args.torch_dtype == 'float16':
        torch_dtype = torch.float16
    elif args.torch_dtype == 'bfloat16':
        torch_dtype = torch.bfloat16
    elif args.torch_dtype == 'float32':
        torch_dtype = torch.float32

    model_kwargs = {
        'trust_remote_code': args.trust_remote_code,
    }
    if torch_dtype is not None:
        model_kwargs['torch_dtype'] = torch_dtype
    if args.attn_implementation != 'auto':
        model_kwargs['attn_implementation'] = args.attn_implementation
    resolved_device = _resolve_device(args.device)
    if resolved_device != 'cpu':
        model_kwargs['device_map'] = 'auto'
        model_kwargs['low_cpu_mem_usage'] = True

    model = AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs)

    if args.model_load_path:
        model = _load_checkpoint_into_causallm(
            model,
            args.model_load_path,
            args,
            resolved_device,
        )

    model.eval()
    device = _resolve_model_input_device(model, resolved_device)
    if not _uses_hf_device_map(model):
        model.to(device)
    return model, tokenizer, device


def _read_dataset(args):
    pd = _safe_import_pandas()
    df = pd.read_parquet(args.dataset_path)

    question_col = args.question_col or _find_column(
        df.columns,
        ['question', 'input', 'prompt', 'stem']
    )
    choices_col = args.choices_col or _find_column(
        df.columns,
        ['choices', 'options', 'candidates']
    )
    answer_col = args.answer_col or _find_column(
        df.columns,
        ['answer', 'label', 'target', 'gold']
    )
    subject_col = args.subject_col or _find_column(
        df.columns,
        ['subject', 'category', 'task', 'domain']
    )

    if question_col is None or choices_col is None or answer_col is None:
        raise ValueError(
            'Failed to infer required columns from parquet. '
            f'Available columns: {list(df.columns)}. '
            'Please pass --question_col --choices_col --answer_col explicitly.'
        )

    log.info(
        'Resolved dataset columns: question_col=%s, choices_col=%s, answer_col=%s, subject_col=%s',
        question_col,
        choices_col,
        answer_col,
        subject_col,
    )
    if len(df) > 0:
        first_row = df.iloc[0]
        log.info(
            'Dataset first-row types: question=%s, choices=%s, answer=%s',
            type(first_row[question_col]).__name__,
            type(first_row[choices_col]).__name__,
            type(first_row[answer_col]).__name__,
        )
        log.info(
            'Dataset first-row preview: choices=%s, answer=%s',
            repr(first_row[choices_col])[:500],
            repr(first_row[answer_col])[:200],
        )

    return df, question_col, choices_col, answer_col, subject_col


def evaluate(args):
    df, question_col, choices_col, answer_col, subject_col = _read_dataset(args)
    model, tokenizer, device = _load_model_and_tokenizer(args)
    choice_token_infos = _build_choice_token_infos(tokenizer)

    total = 0
    correct = 0
    records = []
    subject_stats = {}
    skipped_empty_question = 0
    skipped_bad_choices = 0
    skipped_bad_gold = 0
    skipped_examples = []

    iterator = tqdm(df.itertuples(index=False), total=len(df), disable=not args.show_progress)
    for row in iterator:
        row_dict = row._asdict()
        question = _to_text(row_dict.get(question_col)).strip()
        choices = _parse_choices(row_dict.get(choices_col))
        if not question or len(choices) < 4:
            if not question:
                skipped_empty_question += 1
                reason = 'empty_question'
            else:
                skipped_bad_choices += 1
                reason = 'bad_choices'
            if len(skipped_examples) < 5:
                skipped_examples.append({
                    'reason': reason,
                    'question_preview': question[:120],
                    'raw_choices': repr(row_dict.get(choices_col))[:300],
                    'parsed_choices': choices,
                    'raw_answer': repr(row_dict.get(answer_col))[:120],
                })
            continue

        gold = _normalize_gold_answer(row_dict.get(answer_col), choices)
        if gold is None:
            skipped_bad_gold += 1
            if len(skipped_examples) < 5:
                skipped_examples.append({
                    'reason': 'bad_gold',
                    'question_preview': question[:120],
                    'raw_choices': repr(row_dict.get(choices_col))[:300],
                    'parsed_choices': choices,
                    'raw_answer': repr(row_dict.get(answer_col))[:120],
                })
            continue

        prompt = _build_prompt(question, choices)
        pred, choice_scores, inputs = _compute_choice_logits(
            model,
            tokenizer,
            prompt,
            device,
            choice_token_infos,
        )

        pred_text = ''
        if getattr(args, 'store_generation_text', False):
            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = generated[0, inputs['input_ids'].shape[1]:]
            pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        is_correct = int(pred == gold)
        total += 1
        correct += is_correct

        subject = _to_text(row_dict.get(subject_col)).strip() if subject_col else ''
        if subject not in subject_stats:
            subject_stats[subject] = {'correct': 0, 'total': 0}
        subject_stats[subject]['correct'] += is_correct
        subject_stats[subject]['total'] += 1

        records.append({
            'question': question,
            'gold': gold,
            'pred': pred,
            'correct': is_correct,
            'subject': subject,
            'raw_generation': pred_text,
            'choice_token_A': choice_token_infos['A']['variant_text'],
            'choice_token_B': choice_token_infos['B']['variant_text'],
            'choice_token_C': choice_token_infos['C']['variant_text'],
            'choice_token_D': choice_token_infos['D']['variant_text'],
            'score_A': choice_scores['A'],
            'score_B': choice_scores['B'],
            'score_C': choice_scores['C'],
            'score_D': choice_scores['D'],
        })

    log.info(
        'MMLU parsing summary: rows=%s, evaluated=%s, skipped_empty_question=%s, '
        'skipped_bad_choices=%s, skipped_bad_gold=%s',
        len(df),
        total,
        skipped_empty_question,
        skipped_bad_choices,
        skipped_bad_gold,
    )
    for idx, sample in enumerate(skipped_examples, start=1):
        log.info('Skipped example %s: %s', idx, sample)

    if total == 0:
        raise RuntimeError(
            'MMLU evaluation produced zero valid examples after preprocessing. '
            f'rows={len(df)}, skipped_empty_question={skipped_empty_question}, '
            f'skipped_bad_choices={skipped_bad_choices}, skipped_bad_gold={skipped_bad_gold}. '
            'Check parquet column formats; this script now logs representative skipped examples.'
        )

    acc = (correct / total) if total else 0.0
    return acc, total, correct, subject_stats, records


def _save_results(records, subject_stats, args):
    pd = _safe_import_pandas()

    output_path = Path(args.csv_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_path, index=False, encoding='utf-8-sig')

    if args.subject_output_path:
        subject_rows = []
        for subject, stat in sorted(subject_stats.items(), key=lambda kv: kv[0]):
            total = stat['total']
            correct = stat['correct']
            subject_rows.append({
                'subject': subject,
                'correct': correct,
                'total': total,
                'accuracy': (correct / total) if total else 0.0,
            })
        subject_path = Path(args.subject_output_path)
        subject_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(subject_rows).to_csv(subject_path, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset_path',
        type=str,
        default=str(PROJECT_ROOT / 'data_mmlu' / 'test-00000-of-00001.parquet'),
    )
    parser.add_argument('--question_col', type=str, default=None)
    parser.add_argument('--choices_col', type=str, default=None)
    parser.add_argument('--answer_col', type=str, default=None)
    parser.add_argument('--subject_col', type=str, default=None)

    parser.add_argument('--device', type=str, default='flexible')
    parser.add_argument(
        '--pretrained_model',
        type=str,
        default=resolve_default_llama_model_path(),
        help='huggingface model name or local checkpoint path',
    )
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--use_lora', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--model_load_path', type=str, default='/home/swufe/DHM/Our_method_llm/code/our_qwen/mine_fintune/model_save/20260702-17:09:52_binary_0.1_1_0.pt')#'/home/swufe/DHM/Our_method_llm/code/our_method_llama/model_save/20260410-00:41:52_binary_0.pt')
    parser.add_argument('--torch_dtype', type=str, default='auto',
                        choices=['auto', 'float32', 'float16', 'bfloat16'])
    parser.add_argument('--attn_implementation', type=str, default='eager',
                        choices=['auto', 'eager', 'sdpa', 'flash_attention_2'])

    parser.add_argument('--max_new_tokens', type=int, default=8)
    parser.add_argument('--store_generation_text', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--show_progress', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--log_dir', type=str, default=str(PROJECT_ROOT / 'log'))
    parser.add_argument(
        '--csv_output_path',
        type=str,
        default=str(PROJECT_ROOT / 'log' / 'mmlu_eval_predictions.csv'),
    )
    parser.add_argument(
        '--subject_output_path',
        type=str,
        default=str(PROJECT_ROOT / 'log' / 'mmlu_eval_subject_metrics.csv'),
    )

    args = parser.parse_args()
    now = datetime.now().strftime('%Y%m%d-%H:%M:%S')
    log, log_paths = setup_runtime_logging(args.log_dir, 'mmlu_eval', now)
    log.info(f'Output log path: {log_paths["output_log_path"]}')
    log_args(args, log)

    accuracy, total, correct, subject_stats, records = evaluate(args)
    _save_results(records, subject_stats, args)

    log.info(f'MMLU accuracy: {accuracy:.6f} ({correct}/{total})')
    print(f'MMLU accuracy: {accuracy:.6f} ({correct}/{total})')
