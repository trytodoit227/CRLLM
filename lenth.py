import argparse
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from utils import resolve_default_mistral_model_path, safe_read_csv, should_trust_remote_code


DEFAULT_DATASET_DF_DIR = '/home/swufe/DHM/Our_method_llm/data'
DEFAULT_SPLIT_FILENAMES = ['train.csv', 'dev.csv', 'test.csv']
PROJECT_ROOT = Path(__file__).resolve().parent
PROMPT_TMPL_FINETUNE_CLS2 = (
    '{premise}'
    ' Is the following statement true, or not necessarily true: '
    '{hypothesis}?'
)
FINETUNE_COMPLETION_BY_LABEL = {
    1: ' true',
    0: ' not necessarily true',
}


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


def _build_finetune_text(row, text_col, y_col):
    raw_text = row.get(text_col, '')
    premise = row.get('premise', None)
    hypothesis = row.get('hypothesis', None)
    if premise is None or hypothesis is None:
        parsed_premise, parsed_hypothesis = _split_premise_and_hypothesis(raw_text)
        if premise is None:
            premise = parsed_premise
        if hypothesis is None:
            hypothesis = parsed_hypothesis

    label = int(row[y_col])
    if label not in FINETUNE_COMPLETION_BY_LABEL:
        raise ValueError(
            f'Unsupported label `{label}`. Expected one of '
            f'{sorted(FINETUNE_COMPLETION_BY_LABEL)}.'
        )

    prompt = PROMPT_TMPL_FINETUNE_CLS2.format(
        premise=str(premise).strip(),
        hypothesis=str(hypothesis).strip(),
    )
    return prompt + FINETUNE_COMPLETION_BY_LABEL[label]


def _resolve_input_paths(args):
    if args.dataset_df_path:
        return [Path(args.dataset_df_path).expanduser()]

    dataset_dir = Path(args.dataset_df_dir).expanduser()
    return [dataset_dir / filename for filename in args.splits_filename]


def _read_inputs(args):
    frames = []
    for path in _resolve_input_paths(args):
        if not path.exists():
            raise FileNotFoundError(f'CSV file does not exist: {path}')
        df = safe_read_csv(path)
        df['_source_file'] = path.name
        frames.append(df)

    if not frames:
        raise ValueError('No input CSV files were provided.')
    return pd.concat(frames, ignore_index=True)


def _texts_for_length(df, args):
    if args.use_finetune_format:
        if args.y_col not in df.columns:
            raise KeyError(
                f'y_col `{args.y_col}` does not exist; available columns: {list(df.columns)}'
            )
        return df.apply(
            lambda row: _build_finetune_text(row, args.text_col, args.y_col),
            axis=1,
        )

    if args.text_col not in df.columns:
        raise KeyError(
            f'text_col `{args.text_col}` does not exist; available columns: {list(df.columns)}'
        )
    return df[args.text_col].fillna('').astype(str)


def _token_lengths(texts, tokenizer, batch_size):
    lengths = []
    text_list = list(texts)
    for start in range(0, len(text_list), batch_size):
        batch = text_list[start:start + batch_size]
        encoded = tokenizer(
            batch,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        lengths.extend(len(input_ids) for input_ids in encoded['input_ids'])
    return lengths


def _print_stats(df, length_col):
    lengths = df[length_col]
    print(f'Total samples: {len(df)}')
    print(f'Min token length: {int(lengths.min()) if len(lengths) else 0}')
    print(f'Max token length: {int(lengths.max()) if len(lengths) else 0}')
    print(f'Mean token length: {float(lengths.mean()) if len(lengths) else 0:.2f}')
    print(f'Median token length: {float(lengths.median()) if len(lengths) else 0:.2f}')


def main():
    parser = argparse.ArgumentParser(
        description='Count sample token lengths and save samples shorter than a threshold.'
    )
    parser.add_argument('--dataset_df_path', type=str, default=None,
                        help='single input CSV path; if set, dataset_df_dir is ignored')
    parser.add_argument('--dataset_df_dir', type=str, default=DEFAULT_DATASET_DF_DIR,
                        help='directory containing split CSV files')
    parser.add_argument('--splits_filename', nargs='*', type=str,
                        default=DEFAULT_SPLIT_FILENAMES)
    parser.add_argument('--output_path', type=str, default=str(PROJECT_ROOT / 'sample.csv'),
                        help='filtered CSV output path')
    parser.add_argument('--text_col', type=str, default='input')
    parser.add_argument('--y_col', type=str, default='label')
    parser.add_argument('--length_col', type=str, default='token_length')
    parser.add_argument('--max_tokens', type=int, default=200,
                        help='keep samples with token count strictly smaller than this value')
    parser.add_argument('--pretrained_model', type=str,
                        default=resolve_default_qwen_model_path(),
                        help='tokenizer checkpoint name or local path')
    parser.add_argument('--trust_remote_code', action='store_true',
                        help='allow custom tokenizer code from the checkpoint')
    parser.add_argument('--tokenizer_use_fast', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--use_finetune_format', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='count tokens after converting premise/hypothesis/label to the train-IB fine-tune text')
    args = parser.parse_args()

    df = _read_inputs(args)
    texts = _texts_for_length(df, args)

    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model,
        use_fast=args.tokenizer_use_fast,
        trust_remote_code=should_trust_remote_code(
            args.pretrained_model,
            args.trust_remote_code,
        ),
    )
    df[args.length_col] = _token_lengths(texts, tokenizer, args.batch_size)

    _print_stats(df, args.length_col)
    filtered = df[df[args.length_col] < args.max_tokens].copy()

    output_path = Path(args.output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(output_path, index=False)
    print(
        f'Saved {len(filtered)} samples with {args.length_col} < {args.max_tokens} '
        f'to {output_path}'
    )


if __name__ == '__main__':
    main()
    print('ok')
