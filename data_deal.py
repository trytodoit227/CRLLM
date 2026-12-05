import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from transformers import AutoTokenizer

import lenth as lenth_filter
from utils import resolve_default_mistral_model_path, safe_read_csv, should_trust_remote_code


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DF_DIR = (
    '/home/swufe/DHM/SelfReg-SAE/src/PretrainSAE/corr2cause-main/data'
)
DEFAULT_SPLIT_FILENAMES = ['train.csv', 'dev.csv', 'test.csv']


def _normalise_lenth_filter_splits(raw_splits):
    split_aliases = {
        'train': 'train',
        'training': 'train',
        'val': 'dev',
        'valid': 'dev',
        'validation': 'dev',
        'dev': 'dev',
        'test': 'test',
        'testing': 'test',
    }
    split_order = []
    for split_name in raw_splits or []:
        split_key = str(split_name).strip().lower()
        if split_key not in split_aliases:
            raise ValueError(
                f'Unsupported --lenth_filter_splits value `{split_name}`. '
                f'Expected one of {sorted(split_aliases)}.'
            )
        normalised = split_aliases[split_key]
        if normalised not in split_order:
            split_order.append(normalised)
    return split_order


def _split_name_from_filename(filename):
    stem = Path(filename).stem.lower()
    if stem in {'valid', 'validation', 'val'}:
        return 'dev'
    if stem in {'training'}:
        return 'train'
    if stem in {'testing'}:
        return 'test'
    return stem


def _resolve_input_paths(args):
    if args.dataset_df_path:
        path = Path(args.dataset_df_path).expanduser()
        return [(_split_name_from_filename(path.name), path)]

    dataset_dir = Path(args.dataset_df_dir).expanduser()
    selected_splits = set(_normalise_lenth_filter_splits(args.lenth_filter_splits))
    paths = []
    for filename in args.splits_filename:
        split_name = _split_name_from_filename(filename)
        if selected_splits and split_name not in selected_splits:
            continue
        paths.append((split_name, dataset_dir / filename))
    return paths


def _read_split(split_name, path):
    if not path.exists():
        raise FileNotFoundError(f'CSV file does not exist: {path}')

    df = safe_read_csv(path)
    df['_source_row'] = df.index
    df['_source_file'] = path.name
    df['_source_split'] = split_name
    return df


def _filter_by_token_length(df, args, tokenizer):
    length_col = args.lenth_filter_length_col
    max_tokens = int(args.lenth_filter_max_tokens)
    batch_size = max(1, int(args.lenth_filter_batch_size))
    length_args = SimpleNamespace(
        text_col=args.text_col,
        y_col=args.y_col,
        use_finetune_format=args.lenth_filter_use_finetune_format,
    )
    filtered = df.copy()
    texts = lenth_filter._texts_for_length(filtered, length_args)
    filtered.loc[:, length_col] = lenth_filter._token_lengths(
        texts,
        tokenizer,
        batch_size,
    )
    return filtered[
        filtered[length_col] < max_tokens
    ].reset_index(drop=True)


def _print_split_stats(split_name, before_count, filtered, args):
    length_col = args.lenth_filter_length_col
    after_count = len(filtered)
    if after_count:
        min_len = int(filtered[length_col].min())
        max_len = int(filtered[length_col].max())
        mean_len = float(filtered[length_col].mean())
    else:
        min_len = 0
        max_len = 0
        mean_len = 0.0

    print(
        f'{split_name}: kept {after_count}/{before_count} samples with '
        f'{length_col} < {args.lenth_filter_max_tokens}; '
        f'min={min_len}, max={max_len}, mean={mean_len:.2f}'
    )


def _save_split(filtered, split_name, args):
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{split_name}.csv'
    filtered.to_csv(output_path, index=False)
    print(f'Saved {len(filtered)} {split_name} samples to {output_path}')
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            'Filter samples by tokenizer length using the same lenth.py logic '
            'used by train-path-patching.py, then save the selected samples as CSV.'
        )
    )
    parser.add_argument('--dataset_df_path', type=str, default=None,
                        help='single input CSV path; if set, dataset_df_dir is ignored')
    parser.add_argument('--dataset_df_dir', type=str, default=DEFAULT_DATASET_DF_DIR,
                        help='directory containing split CSV files')
    parser.add_argument('--splits_filename', nargs='*', type=str,
                        default=DEFAULT_SPLIT_FILENAMES)
    parser.add_argument('--output_dir', type=str,
                        default=str(PROJECT_ROOT / 'data_lenth_filtered'),
                        help='directory used to save filtered split CSV files')
    parser.add_argument('--output_path', type=str, default=str(PROJECT_ROOT / 'sample.csv'),
                        help='path for one merged filtered CSV; pass an empty string to skip')
    parser.add_argument('--text_col', type=str, default='input')
    parser.add_argument('--y_col', type=str, default='label')
    parser.add_argument('--pretrained_model', type=str,
                        default=resolve_default_mistral_model_path(),
                        help='tokenizer checkpoint name or local path')
    parser.add_argument('--trust_remote_code', action='store_true',
                        help='allow custom tokenizer code from the checkpoint')
    parser.add_argument('--tokenizer_use_fast', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--lenth_filter_splits', nargs='*', type=str,
                        default=['train', 'val', 'test'],
                        help='dataset splits to filter; supports train, val/dev, and test')
    parser.add_argument('--lenth_filter_max_tokens', type=int, default=512,
                        help='keep samples whose token count is strictly smaller than this value')
    parser.add_argument('--lenth_filter_length_col', type=str, default='token_length',
                        help='column used to store token lengths')
    parser.add_argument('--lenth_filter_batch_size', type=int, default=512,
                        help='batch size used by lenth.py token-length counting')
    parser.add_argument('--lenth_filter_use_finetune_format',
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='count token lengths after converting samples to lenth.py fine-tune text')
    parser.add_argument('--allow_empty_lenth_filter_split',
                        action=argparse.BooleanOptionalAction,
                        default=False,
                        help='allow filtering to leave a selected split empty')
    args = parser.parse_args()

    input_paths = _resolve_input_paths(args)
    if not input_paths:
        raise ValueError('No input CSV files were selected.')

    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model,
        use_fast=args.tokenizer_use_fast,
        trust_remote_code=should_trust_remote_code(
            args.pretrained_model,
            args.trust_remote_code,
        ),
    )

    filtered_frames = []
    for split_name, path in input_paths:
        df = _read_split(split_name, path)
        filtered = _filter_by_token_length(df, args, tokenizer)
        _print_split_stats(split_name, len(df), filtered, args)

        if len(filtered) == 0 and not args.allow_empty_lenth_filter_split:
            raise ValueError(
                f'Token-length filtering removed every sample from {split_name}. '
                f'before={len(df)}, max_tokens={args.lenth_filter_max_tokens}, '
                f'length_col={args.lenth_filter_length_col}. '
                'Raise --lenth_filter_max_tokens or pass --allow_empty_lenth_filter_split.'
            )

        _save_split(filtered, split_name, args)
        filtered_frames.append(filtered)

    if args.output_path:
        merged = pd.concat(filtered_frames, ignore_index=True)
        output_path = Path(args.output_path).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(output_path, index=False)
        print(f'Saved {len(merged)} merged filtered samples to {output_path}')


if __name__ == '__main__':
    main()
    print('ok')
