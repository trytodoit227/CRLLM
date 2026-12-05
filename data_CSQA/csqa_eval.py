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

DEFAULT_MODEL_LOAD_PATH = (
    '/home/swufe/DHM/Our_method_llm/code/our_qwen/mine_fintune/model_save/20261101-15:51:06_our_qwen_best_checkpoint.pt'
)

from bootstrap_runtime import bootstrap_local_imports  # noqa: E402

bootstrap_local_imports(PROJECT_ROOT, ('utils', 'models'))

from models import load_model_checkpoint  # noqa: E402
import utils as finetune_utils  # noqa: E402

log_args = finetune_utils.log_args
setup_runtime_logging = finetune_utils.setup_runtime_logging
resolve_default_qwen_model_path = finetune_utils.resolve_default_qwen_model_path

ANSWER_LETTERS = ['A', 'B', 'C', 'D', 'E']


def _safe_import_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            'csqa_eval.py requires pandas + parquet engine (e.g. pyarrow). '
            'Please install: pip install pandas pyarrow'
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
        ['A', 'B', 'C', 'D', 'E'],
        ['option_a', 'option_b', 'option_c', 'option_d', 'option_e'],
        ['choice_a', 'choice_b', 'choice_c', 'choice_d', 'choice_e'],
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
        labels = value.get('label') if 'label' in value else value.get('labels')
        texts = value.get('text') if 'text' in value else value.get('texts')
        if labels is not None and texts is not None:
            labels = _to_builtin(labels)
            texts = _to_builtin(texts)
            if hasattr(labels, 'tolist'):
                labels = labels.tolist()
            if hasattr(texts, 'tolist'):
                texts = texts.tolist()
            if isinstance(labels, (list, tuple)) and isinstance(texts, (list, tuple)):
                by_label = {
                    _to_text(label).strip().upper(): _to_text(text).strip()
                    for label, text in zip(labels, texts)
                }
                ordered = [by_label.get(letter, '') for letter in ANSWER_LETTERS]
                if all(ordered):
                    return ordered

        for key in ['choices', 'options', 'candidates', 'text', 'texts']:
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
        if len(letter_values) >= 5:
            return [_to_text(item).strip() for item in letter_values[:5]]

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
        r'(?:^|[\n\r;])\s*([A-Ea-e])[\.\)\:]\s*(.*?)(?=(?:[\n\r;]\s*[A-Ea-e][\.\)\:])|$)',
        text,
        flags=re.DOTALL,
    )
    if len(labeled_matches) >= 5:
        by_letter = {letter.upper(): option.strip() for letter, option in labeled_matches}
        return [by_letter[letter] for letter in ANSWER_LETTERS if letter in by_letter]

    lines = [line.strip() for line in re.split(r'[\n\r;]+', text) if line.strip()]
    if len(lines) >= 5:
        return [re.sub(r'^[A-Ea-e][\.\)\:]\s*', '', line).strip() for line in lines[:5]]

    return [segment.strip() for segment in text.split('|||') if segment.strip()]


def _normalize_gold_answer(answer_value, choices):
    answer_value = _to_builtin(answer_value)
    if isinstance(answer_value, int):
        if 0 <= answer_value < 5:
            return ANSWER_LETTERS[answer_value]
        if 1 <= answer_value <= 5:
            return ANSWER_LETTERS[answer_value - 1]

    if isinstance(answer_value, float) and math.isfinite(answer_value) and answer_value.is_integer():
        idx = int(answer_value)
        if 0 <= idx < 5:
            return ANSWER_LETTERS[idx]
        if 1 <= idx <= 5:
            return ANSWER_LETTERS[idx - 1]

    answer_text = _to_text(answer_value).strip()
    if not answer_text:
        return None

    upper = answer_text.upper()
    if upper in ANSWER_LETTERS:
        return upper

    if upper.isdigit():
        idx = int(upper)
        if 0 <= idx < 5:
            return ANSWER_LETTERS[idx]
        if 1 <= idx <= 5:
            return ANSWER_LETTERS[idx - 1]

    decimal_match = re.fullmatch(r'([0-9]+)\.0+', upper)
    if decimal_match:
        idx = int(decimal_match.group(1))
        if 0 <= idx < 5:
            return ANSWER_LETTERS[idx]
        if 1 <= idx <= 5:
            return ANSWER_LETTERS[idx - 1]

    letter_match = re.search(r'\b([ABCDE])\b', upper)
    if letter_match:
        return letter_match.group(1)

    if choices:
        for idx, option_text in enumerate(choices[:5]):
            if answer_text.strip().lower() == _to_text(option_text).strip().lower():
                return ANSWER_LETTERS[idx]

    return None


def _build_prompt(question, choices):
    option_lines = [f'{ANSWER_LETTERS[i]}. {choices[i]}' for i in range(5)]
    return (
        'You are answering a CommonsenseQA multiple-choice question.\n'
        'Choose the single best answer. Return only one letter in {A, B, C, D, E}.\n\n'
        f'Question: {question}\n'
        + '\n'.join(option_lines)
        + '\n\nAnswer:'
    )


def _prepare_generation_prompt(tokenizer, prompt, args):
    if not getattr(args, 'use_chat_template', True):
        return prompt
    if not hasattr(tokenizer, 'apply_chat_template'):
        return prompt

    system_prompt = (
        'You are a careful commonsense reasoning assistant. Answer multiple-choice '
        'questions with exactly one option letter.'
    )
    message_variants = [
        [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': prompt},
        ],
        [{'role': 'user', 'content': f'{system_prompt}\n\n{prompt}'}],
    ]

    for messages in message_variants:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except (TypeError, ValueError):
            continue
    return prompt


def _resolve_single_token_variant(tokenizer, target_text):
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


def _extract_predicted_answer(text):
    upper = _to_text(text).upper()
    for pattern in [
        r'ANSWER\s*[:：]?\s*([ABCDE])',
        r'OPTION\s*([ABCDE])',
        r'\(([ABCDE])\)',
        r'\b([ABCDE])\b',
    ]:
        matched = re.search(pattern, upper)
        if matched:
            return matched.group(1)
    return None


def _resolve_device(device_arg):
    if device_arg == 'flexible':
        return 'cuda:0' if torch.cuda.is_available() else 'cpu'
    return device_arg


def _uses_hf_device_map(model):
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


def _resolve_model_load_path(model_load_path):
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
    try:
        return load_model_checkpoint(
            model,
            args.model_load_path,
            args=args,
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

    dtype = None
    if args.torch_dtype == 'float16':
        dtype = torch.float16
    elif args.torch_dtype == 'bfloat16':
        dtype = torch.bfloat16
    elif args.torch_dtype == 'float32':
        dtype = torch.float32

    model_kwargs = {'trust_remote_code': args.trust_remote_code}
    if dtype is not None:
        model_kwargs['torch_dtype'] = dtype
    if args.attn_implementation != 'auto':
        model_kwargs['attn_implementation'] = args.attn_implementation
    resolved_device = _resolve_device(args.device)
    if resolved_device != 'cpu':
        model_kwargs['device_map'] = 'auto'
        model_kwargs['low_cpu_mem_usage'] = True

    model = AutoModelForCausalLM.from_pretrained(str(args.pretrained_model), **model_kwargs)
    if args.model_load_path:
        resolved_path, checkpoint_kind = _resolve_model_load_path(args.model_load_path)
        args.model_load_path = resolved_path
        if checkpoint_kind in ['file', 'pt_file_in_dir'] and getattr(args, 'use_lora', False):
            args.use_lora = False
        elif checkpoint_kind == 'adapter_dir' and not getattr(args, 'use_lora', False):
            args.use_lora = True
        model = _load_checkpoint_for_generation(model, args, resolved_device)

    model.eval()
    device = _resolve_model_input_device(model, resolved_device)
    if not _uses_hf_device_map(model):
        model.to(device)
    return model, tokenizer, device


def _infer_dataset_columns(df, args):
    columns = list(df.columns)
    lower_columns = {col.lower() for col in columns}

    csqa_majority_schema = {
        'question',
        'choices',
        'answer_majority',
        'question_concept',
    }
    if not any([args.question_col, args.choices_col, args.answer_col]) and csqa_majority_schema.issubset(lower_columns):
        question_col = _find_column(columns, ['question'])
        choices_col = _find_column(columns, ['choices'])
        answer_col = _find_column(columns, ['answer_majority'])
        concept_col = args.concept_col or _find_column(columns, ['question_concept'])
        return question_col, choices_col, answer_col, concept_col

    question_col = args.question_col or _find_column(
        columns,
        ['question', 'input', 'prompt', 'stem']
    )
    choices_col = args.choices_col or _find_column(
        columns,
        ['choices', 'options', 'candidates']
    )
    if choices_col is None and args.choices_col is None:
        choices_col = _find_choice_columns(columns)
    answer_col = args.answer_col or _find_column(
        columns,
        [
            'answerKey',
            'answer_key',
            'answer_majority',
            'gold_answer',
            'correct_answer',
            'answer',
            'label',
            'target',
            'gold',
        ]
    )
    concept_col = args.concept_col or _find_column(
        columns,
        ['question_concept', 'concept', 'subject', 'category']
    )

    if question_col is None or choices_col is None or answer_col is None:
        missing = []
        if question_col is None:
            missing.append('question_col')
        if choices_col is None:
            missing.append('choices_col')
        if answer_col is None:
            missing.append('answer_col')
        raise ValueError(
            'Failed to infer required columns from parquet. '
            f'Missing: {missing}. '
            f'Available columns: {columns}. '
            'Please pass --question_col --choices_col --answer_col explicitly.'
        )

    return question_col, choices_col, answer_col, concept_col


def _count_valid_gold_answers(df, choices_col, answer_col):
    valid_count = 0
    invalid_count = 0
    for row in df.to_dict(orient='records'):
        choices = _extract_choices(row, choices_col)
        gold = _normalize_gold_answer(row.get(answer_col), choices)
        if gold is None:
            invalid_count += 1
        else:
            valid_count += 1
    return valid_count, invalid_count


def _resolve_validation_fallback_path(dataset_path, args):
    if args.validation_dataset_path:
        candidate = Path(args.validation_dataset_path).expanduser()
        return candidate if candidate.exists() else None

    path = Path(dataset_path).expanduser()
    candidates = [
        path.with_name(path.name.replace('test-', 'validation-', 1)),
        path.with_name('validation-00000-of-00001.parquet'),
    ]
    for candidate in candidates:
        if candidate != path and candidate.exists():
            return candidate
    return None


def _read_dataset(args):
    pd = _safe_import_pandas()
    dataset_path = Path(args.dataset_path).expanduser()
    df = pd.read_parquet(dataset_path)
    question_col, choices_col, answer_col, concept_col = _infer_dataset_columns(df, args)
    valid_answers, invalid_answers = _count_valid_gold_answers(df, choices_col, answer_col)

    if valid_answers == 0 and getattr(args, 'auto_fallback_validation', True):
        fallback_path = _resolve_validation_fallback_path(dataset_path, args)
        if fallback_path is not None:
            fallback_df = pd.read_parquet(fallback_path)
            fallback_cols = _infer_dataset_columns(fallback_df, args)
            fallback_valid, fallback_invalid = _count_valid_gold_answers(
                fallback_df,
                fallback_cols[1],
                fallback_cols[2],
            )
            if fallback_valid > 0:
                print(
                    'Selected CSQA dataset has no valid gold answers; '
                    f'using validation fallback instead: {fallback_path} '
                    f'(valid={fallback_valid}, invalid={fallback_invalid})'
                )
                args.dataset_path = str(fallback_path)
                return fallback_df, *fallback_cols

    if valid_answers == 0:
        raise ValueError(
            'Selected CSQA dataset has no valid gold answers. '
            'CommonsenseQA test parquet files commonly leave answerKey empty, '
            'so accuracy cannot be computed on that split. '
            f'dataset_path={str(dataset_path)!r}, rows={len(df)}, '
            f'answer_col={answer_col!r}, invalid_answers={invalid_answers}. '
            'Use --dataset_path pointing to validation/train, or provide '
            '--validation_dataset_path for automatic fallback.'
        )

    return df, question_col, choices_col, answer_col, concept_col


def _extract_choices(row_dict, choices_col):
    if isinstance(choices_col, (list, tuple)):
        return [_to_text(row_dict.get(col)).strip() for col in choices_col]
    return _parse_choices(row_dict.get(choices_col))


def _preview_row(row_dict, question_col, choices_col, answer_col, concept_col):
    keys = [question_col, answer_col]
    if isinstance(choices_col, (list, tuple)):
        keys.extend(choices_col)
    else:
        keys.append(choices_col)
    if concept_col:
        keys.append(concept_col)
    return {str(key): _to_text(row_dict.get(key))[:200] for key in keys if key is not None}


def _format_skip_stats(skip_stats):
    return ', '.join(f'{key}={value}' for key, value in sorted(skip_stats.items()))


def _compute_choice_logits(model, tokenizer, prompt, device, choice_token_infos, args):
    generation_prompt = _prepare_generation_prompt(tokenizer, prompt, args)
    inputs = tokenizer(
        generation_prompt,
        return_tensors='pt',
        truncation=True,
        max_length=int(args.max_input_length),
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        next_token_logits = outputs.logits[:, -1, :]

    choice_scores = {
        letter: float(next_token_logits[0, info['token_id']].detach().cpu().item())
        for letter, info in choice_token_infos.items()
    }
    pred = max(choice_scores.items(), key=lambda item: item[1])[0]
    return pred, choice_scores, inputs, generation_prompt


def evaluate(args):
    df, question_col, choices_col, answer_col, concept_col = _read_dataset(args)
    model, tokenizer, device = _load_model_and_tokenizer(args)
    choice_token_infos = _build_choice_token_infos(tokenizer)

    total = 0
    correct = 0
    records = []
    concept_stats = {}
    skip_stats = {
        'missing_question': 0,
        'invalid_choices': 0,
        'invalid_answer': 0,
    }
    skipped_examples = []

    iterator = tqdm(df.itertuples(index=False), total=len(df), disable=not args.show_progress)
    for row in iterator:
        row_dict = row._asdict()
        question = _to_text(row_dict.get(question_col)).strip()
        choices = _extract_choices(row_dict, choices_col)
        choices = [_to_text(choice).strip() for choice in choices if _to_text(choice).strip()]

        if not question:
            skip_stats['missing_question'] += 1
            if len(skipped_examples) < 3:
                skipped_examples.append(_preview_row(row_dict, question_col, choices_col, answer_col, concept_col))
            continue
        if len(choices) < 5:
            skip_stats['invalid_choices'] += 1
            if len(skipped_examples) < 3:
                skipped_examples.append(_preview_row(row_dict, question_col, choices_col, answer_col, concept_col))
            continue

        choices = choices[:5]
        gold = _normalize_gold_answer(row_dict.get(answer_col), choices)
        if gold is None:
            skip_stats['invalid_answer'] += 1
            if len(skipped_examples) < 3:
                skipped_examples.append(_preview_row(row_dict, question_col, choices_col, answer_col, concept_col))
            continue

        prompt = _build_prompt(question, choices)
        pred, choice_scores, inputs, generation_prompt = _compute_choice_logits(
            model,
            tokenizer,
            prompt,
            device,
            choice_token_infos,
            args,
        )

        pred_text = ''
        generated_pred = ''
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
                    use_cache=args.use_generation_cache,
                )
            new_tokens = generated[0, inputs['input_ids'].shape[1]:]
            pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            generated_pred = _extract_predicted_answer(pred_text) or ''

        is_correct = int(pred == gold)
        total += 1
        correct += is_correct

        concept = _to_text(row_dict.get(concept_col)).strip() if concept_col else ''
        if concept not in concept_stats:
            concept_stats[concept] = {'correct': 0, 'total': 0}
        concept_stats[concept]['correct'] += is_correct
        concept_stats[concept]['total'] += 1

        records.append({
            'question': question,
            'choice_A': choices[0],
            'choice_B': choices[1],
            'choice_C': choices[2],
            'choice_D': choices[3],
            'choice_E': choices[4],
            'gold': gold,
            'pred': pred,
            'correct': is_correct,
            'concept': concept,
            'generated_pred': generated_pred,
            'raw_generation': pred_text,
            'prompt': prompt,
            'generation_prompt': generation_prompt,
            'choice_token_A': choice_token_infos['A']['variant_text'],
            'choice_token_B': choice_token_infos['B']['variant_text'],
            'choice_token_C': choice_token_infos['C']['variant_text'],
            'choice_token_D': choice_token_infos['D']['variant_text'],
            'choice_token_E': choice_token_infos['E']['variant_text'],
            'score_A': choice_scores['A'],
            'score_B': choice_scores['B'],
            'score_C': choice_scores['C'],
            'score_D': choice_scores['D'],
            'score_E': choice_scores['E'],
        })

    if total == 0:
        raise ValueError(
            'No valid CSQA examples were evaluated. '
            f'dataset_path={args.dataset_path!r}, rows={len(df)}, '
            f'question_col={question_col!r}, choices_col={choices_col!r}, '
            f'answer_col={answer_col!r}, concept_col={concept_col!r}, '
            f'skip_stats={_format_skip_stats(skip_stats)}, '
            f'skipped_examples={skipped_examples}'
        )

    print(
        'CSQA evaluated examples: '
        f'total={total}, skipped={sum(skip_stats.values())} '
        f'({_format_skip_stats(skip_stats)})'
    )
    accuracy = correct / total
    return accuracy, total, correct, concept_stats, records


def _save_results(records, concept_stats, args):
    pd = _safe_import_pandas()

    output_path = Path(args.csv_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output_path, index=False, encoding='utf-8-sig')

    if args.concept_output_path:
        concept_rows = []
        for concept, stat in sorted(concept_stats.items(), key=lambda kv: kv[0]):
            total = stat['total']
            correct = stat['correct']
            concept_rows.append({
                'concept': concept,
                'correct': correct,
                'total': total,
                'accuracy': (correct / total) if total else 0.0,
            })
        concept_path = Path(args.concept_output_path)
        concept_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(concept_rows).to_csv(concept_path, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset_path',
        type=str,
        default=str(PROJECT_ROOT / 'data_CSQA' / 'test-00000-of-00001.parquet'),
    )
    parser.add_argument('--question_col', type=str, default=None)
    parser.add_argument('--choices_col', type=str, default=None)
    parser.add_argument('--answer_col', type=str, default=None)
    parser.add_argument('--concept_col', type=str, default=None)
    parser.add_argument(
        '--validation_dataset_path',
        type=str,
        default=None,
        help='labeled CSQA parquet to use when the selected dataset has empty answerKey values',
    )
    parser.add_argument(
        '--auto_fallback_validation',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='if the selected CSQA split is unlabeled, automatically evaluate the validation split when available',
    )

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
        '--dataparallel',
        action=argparse.BooleanOptionalAction,
        default=False,
        help='compatibility flag for checkpoint loading; keep disabled for csqa_eval',
    )
    parser.add_argument(
        '--model_load_path',
        type=str,
        default=DEFAULT_MODEL_LOAD_PATH,
        help='checkpoint file, LoRA adapter dir, or a directory containing *.pt checkpoints',
    )
    parser.add_argument(
        '--torch_dtype',
        type=str,
        default='auto',
        choices=['auto', 'float32', 'float16', 'bfloat16'],
    )
    parser.add_argument(
        '--attn_implementation',
        type=str,
        default='eager',
        choices=['auto', 'eager', 'sdpa', 'flash_attention_2'],
    )
    parser.add_argument('--max_input_length', type=int, default=1024)
    parser.add_argument('--max_new_tokens', type=int, default=8)
    parser.add_argument(
        '--use_chat_template',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='format prompts with tokenizer.apply_chat_template when available; recommended for Qwen chat models',
    )
    parser.add_argument(
        '--use_generation_cache',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='enable/disable KV cache during optional generation text capture',
    )
    parser.add_argument('--store_generation_text', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--show_progress', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--log_dir', type=str, default=str(PROJECT_ROOT / 'log'))
    parser.add_argument(
        '--csv_output_path',
        type=str,
        default=str(PROJECT_ROOT / 'log' / 'csqa_eval_predictions.csv'),
    )
    parser.add_argument(
        '--concept_output_path',
        type=str,
        default=str(PROJECT_ROOT / 'log' / 'csqa_eval_concept_metrics.csv'),
    )

    args = parser.parse_args()
    now = datetime.now().strftime('%Y%m%d-%H:%M:%S')
    log, log_paths = setup_runtime_logging(args.log_dir, 'csqa_eval', now)
    log.info(f'Output log path: {log_paths["output_log_path"]}')
    log_args(args, log)

    accuracy, total, correct, concept_stats, records = evaluate(args)
    _save_results(records, concept_stats, args)

    log.info(f'CSQA accuracy: {accuracy:.6f} ({correct}/{total})')
    print(f'CSQA accuracy: {accuracy:.6f} ({correct}/{total})')
