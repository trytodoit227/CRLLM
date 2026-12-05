import argparse
import ast
import faulthandler
import json
import math
import os
import re
import sys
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

DEFAULT_MODEL_LOAD_PATH = ('/home/swufe/DHM/Our_method_llm/code/our_qwen/mine_fintune/model_save/20261101-15:51:06_our_qwen_best_checkpoint.pt')

from bootstrap_runtime import bootstrap_local_imports  # noqa: E402

bootstrap_local_imports(PROJECT_ROOT, ('utils', 'models'))

from models import load_model_checkpoint  # noqa: E402
import utils as finetune_utils  # noqa: E402

log_args = finetune_utils.log_args
setup_runtime_logging = finetune_utils.setup_runtime_logging
resolve_default_qwen_model_path = finetune_utils.resolve_default_qwen_model_path

ANSWER_LETTERS = ['A', 'B', 'C', 'D']


def _safe_import_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            'medmcqa_eval.py requires pandas for tabular result output. '
            'Please install: pip install pandas'
        ) from exc
    return pd


def _to_text(value):
    if value is None:
        return ''
    if isinstance(value, float) and str(value) == 'nan':
        return ''
    return str(value)


def _to_builtin(value):
    if hasattr(value, 'item') and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _is_nan(value):
    try:
        return isinstance(value, float) and math.isnan(value)
    except TypeError:
        return False


def _find_column(columns, candidates):
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _find_choice_columns(columns):
    lower_map = {col.lower(): col for col in columns}
    for candidates in [
        ['A', 'B', 'C', 'D'],
        ['option_a', 'option_b', 'option_c', 'option_d'],
        ['choice_a', 'choice_b', 'choice_c', 'choice_d'],
    ]:
        resolved = [lower_map.get(candidate.lower()) for candidate in candidates]
        if all(resolved):
            return resolved
    return None


def _parse_choices(value):
    value = _to_builtin(value)
    if _is_nan(value):
        return []

    if isinstance(value, dict):
        for key in ['choices', 'options', 'candidates', 'text']:
            if key in value:
                parsed = _parse_choices(value[key])
                if parsed:
                    return parsed
        letter_values = []
        for letter in ANSWER_LETTERS:
            if letter in value:
                letter_values.append(value[letter])
            elif letter.lower() in value:
                letter_values.append(value[letter.lower()])
        if len(letter_values) >= 4:
            return [_to_text(item).strip() for item in letter_values[:4]]

    if hasattr(value, 'tolist') and not isinstance(value, (str, bytes)):
        try:
            value = value.tolist()
        except Exception:
            pass

    if isinstance(value, (list, tuple)):
        return [_to_text(item).strip() for item in value]

    text = _to_text(value).strip()
    if not text:
        return []

    for parser in [json.loads, ast.literal_eval]:
        try:
            parsed = parser(text)
            parsed_choices = _parse_choices(parsed)
            if parsed_choices:
                return parsed_choices
        except Exception:
            continue

    labeled_matches = re.findall(
        r'(?:^|[\n\r;])\s*([A-Da-d])[\.\)\:]\s*(.*?)(?=(?:[\n\r;]\s*[A-Da-d][\.\)\:])|$)',
        text,
        flags=re.DOTALL,
    )
    if len(labeled_matches) >= 4:
        by_letter = {letter.upper(): option.strip() for letter, option in labeled_matches}
        return [by_letter[letter] for letter in ANSWER_LETTERS if letter in by_letter]

    lines = [line.strip() for line in re.split(r'[\n\r;]+', text) if line.strip()]
    if len(lines) >= 4:
        cleaned = [re.sub(r'^[A-Da-d][\.\)\:]\s*', '', line).strip() for line in lines]
        return cleaned

    return [segment.strip() for segment in text.split('|||') if segment.strip()]


def _normalize_gold_answer(answer_value, choices):
    answer_value = _to_builtin(answer_value)
    if isinstance(answer_value, int):
        if 1 <= answer_value <= 4:
            return ANSWER_LETTERS[answer_value - 1]
        if 0 <= answer_value < 4:
            return ANSWER_LETTERS[answer_value]

    if isinstance(answer_value, float) and math.isfinite(answer_value) and answer_value.is_integer():
        idx = int(answer_value)
        if 1 <= idx <= 4:
            return ANSWER_LETTERS[idx - 1]
        if 0 <= idx < 4:
            return ANSWER_LETTERS[idx]

    answer_text = _to_text(answer_value).strip()
    if not answer_text:
        return None

    upper = answer_text.upper()
    if upper in ANSWER_LETTERS:
        return upper

    if upper.isdigit():
        idx = int(upper)
        if 1 <= idx <= 4:
            return ANSWER_LETTERS[idx - 1]
        if 0 <= idx < 4:
            return ANSWER_LETTERS[idx]

    decimal_match = re.fullmatch(r'([0-9]+)\.0+', upper)
    if decimal_match:
        idx = int(decimal_match.group(1))
        if 1 <= idx <= 4:
            return ANSWER_LETTERS[idx - 1]
        if 0 <= idx < 4:
            return ANSWER_LETTERS[idx]

    letter_match = re.search(r'\b([ABCD])\b', upper)
    if letter_match:
        return letter_match.group(1)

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
    checkpoint_path = str(Path(checkpoint_path).expanduser())
    checkpoint_file = Path(checkpoint_path)

    if not checkpoint_file.exists():
        raise FileNotFoundError(f'--model_load_path does not exist: {checkpoint_path}')

    if _is_adapter_checkpoint_path(checkpoint_path):
        print(f'Loading LoRA adapter checkpoint into CausalLM: {checkpoint_path}')
        return load_model_checkpoint(
            model,
            checkpoint_path,
            args=args,
            device=device,
            is_trainable=False,
        )

    if checkpoint_file.is_dir():
        raise ValueError(
            '--model_load_path points to a directory, but it is not a valid LoRA '
            f'adapter checkpoint because adapter_config.json is missing: {checkpoint_path}'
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
    dataset_path = Path(args.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f'--dataset_path does not exist: {dataset_path}')

    rows = []
    with dataset_path.open('r', encoding='utf-8') as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f'Invalid JSON on line {line_no} of {dataset_path}: {exc}'
                ) from exc

    if not rows:
        raise ValueError(f'No JSONL records found in {dataset_path}')

    question_col = args.question_col or 'question'
    choices_col = (
        args.choices_col.split(',')
        if isinstance(args.choices_col, str) and ',' in args.choices_col
        else args.choices_col
    ) or ['opa', 'opb', 'opc', 'opd']
    answer_col = args.answer_col or 'cop'
    subject_col = args.subject_col or 'subject_name'

    required_columns = [question_col, answer_col]
    required_columns.extend(choices_col if isinstance(choices_col, list) else [choices_col])
    missing_columns = [
        column
        for column in required_columns
        if any(column not in row for row in rows[:20])
    ]
    if missing_columns:
        raise ValueError(
            'MedMCQA dataset is missing required columns in the first records. '
            f'missing_columns={sorted(set(missing_columns))}, '
            f'available_columns={sorted(rows[0].keys())}. '
            'Expected JSONL fields include question, opa, opb, opc, opd, cop.'
        )

    return rows, question_col, choices_col, answer_col, subject_col


def _extract_choices(row_dict, choices_col):
    if isinstance(choices_col, (list, tuple)):
        return [_to_text(row_dict.get(col)).strip() for col in choices_col]
    return _parse_choices(row_dict.get(choices_col))


def _preview_row(row_dict, question_col, choices_col, answer_col, subject_col):
    keys = [question_col, answer_col]
    if isinstance(choices_col, (list, tuple)):
        keys.extend(choices_col)
    else:
        keys.append(choices_col)
    if subject_col:
        keys.append(subject_col)
    return {str(key): _to_text(row_dict.get(key))[:200] for key in keys if key is not None}


def _format_skip_stats(skip_stats):
    return ', '.join(f'{key}={value}' for key, value in sorted(skip_stats.items()))


def evaluate(args):
    rows, question_col, choices_col, answer_col, subject_col = _read_dataset(args)
    model, tokenizer, device = _load_model_and_tokenizer(args)
    choice_token_infos = _build_choice_token_infos(tokenizer)

    total = 0
    correct = 0
    records = []
    subject_stats = {}
    skip_stats = {
        'missing_question': 0,
        'invalid_choices': 0,
        'invalid_answer': 0,
    }
    skipped_examples = []

    iterator = tqdm(rows, total=len(rows), disable=not args.show_progress)
    for row_dict in iterator:
        question = _to_text(row_dict.get(question_col)).strip()
        choices = _extract_choices(row_dict, choices_col)
        if not question:
            skip_stats['missing_question'] += 1
            if len(skipped_examples) < 3:
                skipped_examples.append(_preview_row(row_dict, question_col, choices_col, answer_col, subject_col))
            continue
        if len(choices) < 4:
            skip_stats['invalid_choices'] += 1
            if len(skipped_examples) < 3:
                skipped_examples.append(_preview_row(row_dict, question_col, choices_col, answer_col, subject_col))
            continue

        gold = _normalize_gold_answer(row_dict.get(answer_col), choices)
        if gold is None:
            skip_stats['invalid_answer'] += 1
            if len(skipped_examples) < 3:
                skipped_examples.append(_preview_row(row_dict, question_col, choices_col, answer_col, subject_col))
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
        topic = _to_text(row_dict.get('topic_name')).strip()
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
            'topic': topic,
            'id': _to_text(row_dict.get('id')).strip(),
            'choice_type': _to_text(row_dict.get('choice_type')).strip(),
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

    if total == 0:
        raise ValueError(
            'No valid MedMCQA examples were evaluated. '
            f'dataset_path={args.dataset_path!r}, rows={len(rows)}, '
            f'question_col={question_col!r}, choices_col={choices_col!r}, '
            f'answer_col={answer_col!r}, subject_col={subject_col!r}, '
            f'skip_stats={_format_skip_stats(skip_stats)}, '
            f'skipped_examples={skipped_examples}'
        )

    print(
        'MedMCQA evaluated examples: '
        f'total={total}, skipped={sum(skip_stats.values())} '
        f'({_format_skip_stats(skip_stats)})'
    )
    acc = correct / total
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
        default=str(PROJECT_ROOT / 'data_medmcqa' / 'MedMCQA_test.json'),
    )
    parser.add_argument('--question_col', type=str, default=None)
    parser.add_argument('--choices_col', type=str, default=None)
    parser.add_argument('--answer_col', type=str, default=None)
    parser.add_argument('--subject_col', type=str, default=None)

    parser.add_argument('--device', type=str, default='flexible')
    parser.add_argument(
        '--pretrained_model',
        type=str,
        default=resolve_default_qwen_model_path(),
        help='huggingface model name or local checkpoint path',
    )
    parser.add_argument('--trust_remote_code', action='store_true')
    parser.add_argument('--use_lora', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        '--model_load_path',
        type=str,
        default=DEFAULT_MODEL_LOAD_PATH,
        help='LoRA adapter checkpoint directory or a concrete full-model checkpoint file.',
    )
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
        default=str(PROJECT_ROOT / 'log' / 'qlora_medmcqa_eval_predictions.csv'),
    )
    parser.add_argument(
        '--subject_output_path',
        type=str,
        default=str(PROJECT_ROOT / 'log' / 'qlora_medmcqa_eval_subject_metrics.csv'),
    )

    args = parser.parse_args()
    now = datetime.now().strftime('%Y%m%d-%H:%M:%S')
    log, log_paths = setup_runtime_logging(args.log_dir, 'medmcqa_eval', now)
    log.info(f'Output log path: {log_paths["output_log_path"]}')
    log_args(args, log)

    accuracy, total, correct, subject_stats, records = evaluate(args)
    _save_results(records, subject_stats, args)

    log.info(f'MedMCQA accuracy: {accuracy:.6f} ({correct}/{total})')
    print(f'MedMCQA accuracy: {accuracy:.6f} ({correct}/{total})')
