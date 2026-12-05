import os
import pickle
import subprocess
import sys
import logging
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent


def _find_pretrainsae_root(start_dir: Path) -> Path:
    """自动向上查找真正的 PretrainSAE 根目录（需要包含 create_actvs-1.py）。"""
    for candidate in [start_dir, *start_dir.parents]:
        if (candidate / "create_actvs-1.py").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate the PretrainSAE root containing `create_actvs-1.py`."
    )


PRETRAINSAE_ROOT = _find_pretrainsae_root(THIS_DIR)
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(PRETRAINSAE_ROOT) not in sys.path:
    sys.path.insert(0, str(PRETRAINSAE_ROOT))

log = logging.getLogger('bert_tune')

from causal_graph_precise_sft1 import (  # noqa: E402
    load_causal_graph,
    save_heads_for_precise_sft,
    register_hooks_for_precise_sft_mistral,
)


def _emit(message: str, level: str = "info"):
    print(message)
    log_fn = getattr(log, level, None)
    if callable(log_fn):
        log_fn(message)


def _load_var_metadata(vars_path: str):
    var_names = []
    var_layers = []
    with open(vars_path, "r", encoding="utf8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            name = parts[1]
            layer = None
            for part in parts[2:]:
                if part.startswith("layer="):
                    layer = int(part.split("=", 1)[1])
                    break
            if layer is None and name.startswith("L") and "_H" in name:
                layer = int(name.split("_H", 1)[0][1:])
            if layer is None:
                continue
            var_names.append(name)
            var_layers.append(layer)
    if not var_names:
        raise RuntimeError(f"No variable metadata could be parsed from vars_path={vars_path}")
    return var_names, var_layers

def _var_role(name: str) -> str:
    if name.endswith("MLP") and "RESID" not in name:
        return "mlp"
    if "_H" in name and "RESID" not in name:
        return "head"
    if "RESID" in name:
        return "residual"
    return "other"


def _parse_head_id(name: str) -> int | None:
    try:
        return int(str(name).split("_H", 1)[1])
    except (IndexError, ValueError):
        return None


def _load_head_metadata(vars_path: str | None):
    if vars_path is None or not os.path.exists(vars_path):
        return []
    try:
        var_names, var_layers = _load_var_metadata(vars_path)
    except Exception:
        return []

    records = []
    for idx, (name, layer) in enumerate(zip(var_names, var_layers)):
        if _var_role(str(name)) != "head":
            continue
        head_id = _parse_head_id(str(name))
        if head_id is None:
            continue
        records.append(
            {
                "idx": int(idx),
                "name": str(name),
                "layer": int(layer),
                "head": int(head_id),
            }
        )
    return records


def _infer_heads_per_layer_from_vars(vars_path: str | None) -> int | None:
    head_records = _load_head_metadata(vars_path)
    if not head_records:
        return None

    counts_by_layer = {}
    for record in head_records:
        counts_by_layer.setdefault(int(record["layer"]), set()).add(int(record["head"]))
    counts = {len(heads) for heads in counts_by_layer.values() if heads}
    if len(counts) == 1:
        return counts.pop()
    if counts:
        return max(counts)
    return None


def _infer_layer_head_axes_from_vars(
    rows: int,
    cols: int,
    vars_path: str | None,
) -> tuple[list[int] | None, list[int] | None]:
    head_records = _load_head_metadata(vars_path)
    if not head_records:
        return None, None

    heads_by_layer = {}
    for record in head_records:
        heads_by_layer.setdefault(int(record["layer"]), set()).add(int(record["head"]))

    layers = sorted(heads_by_layer)
    layer_axis = layers if len(layers) == rows else None

    head_sets = [tuple(sorted(heads_by_layer[layer])) for layer in layers]
    unique_head_sets = set(head_sets)
    head_axis = None
    if len(unique_head_sets) == 1:
        candidate_heads = list(head_sets[0])
        if len(candidate_heads) == cols:
            head_axis = candidate_heads

    return layer_axis, head_axis


def _layer_head_axes_for_score_matrix(
    score_array: np.ndarray,
    args,
    vars_path: str | None = None,
) -> tuple[list[int], list[int]]:
    rows, cols = score_array.shape
    layer_axis, head_axis = _infer_layer_head_axes_from_vars(rows, cols, vars_path)

    if layer_axis is None:
        layer_start = int(getattr(args, "graph_layer_start", 0))
        layer_axis = [layer_start + row_idx for row_idx in range(rows)]
    if head_axis is None:
        head_axis = list(range(cols))

    return layer_axis, head_axis


def _expected_layer_head_shape(score_array: np.ndarray, args, vars_path: str | None = None) -> tuple[int | None, int | None]:
    expected_layers = None
    graph_layer_start = getattr(args, "graph_layer_start", None)
    graph_layer_end = getattr(args, "graph_layer_end", None)
    if graph_layer_start is not None and graph_layer_end is not None:
        expected_layers = int(graph_layer_end) - int(graph_layer_start) + 1

    expected_heads = getattr(args, "head_importance_heads_per_layer", None)
    if expected_heads is not None:
        expected_heads = int(expected_heads)
    else:
        expected_heads = _infer_heads_per_layer_from_vars(vars_path)

    if expected_layers is not None and expected_layers <= 0:
        expected_layers = None
    if expected_heads is not None and expected_heads <= 0:
        expected_heads = None
    return expected_layers, expected_heads


def _looks_like_layer_head_score_matrix(
    score_array: np.ndarray,
    args,
    vars_path: str | None = None,
) -> bool:
    if score_array.ndim != 2:
        return False
    if score_array.shape[0] != score_array.shape[1]:
        return True

    expected_layers, expected_heads = _expected_layer_head_shape(score_array, args, vars_path)
    rows, cols = score_array.shape

    vars_layers, vars_heads = _infer_layer_head_axes_from_vars(rows, cols, vars_path)
    if vars_layers is not None and vars_heads is not None:
        return True

    if (
        expected_layers is not None
        and expected_heads is not None
        and rows == expected_layers
        and cols == expected_heads
    ):
        return True
    if expected_layers is not None and rows == expected_layers and expected_heads is None:
        return True
    if expected_heads is not None and cols == expected_heads and expected_layers is None:
        return True

    return False


def _infer_model_tag(model_name_or_path: str) -> str:
    raw_name = os.path.basename(os.path.normpath(str(model_name_or_path)))
    lower_name = raw_name.lower()
    if "mistral" in lower_name:
        return "mistral"
    if "llama" in lower_name or "llama-3" in lower_name:
        return "llama"
    if "qwen" in lower_name:
        return "qwen"
    if "glm" in lower_name or "chatglm" in lower_name:
        return "glm"
    sanitized = "".join(ch if ch.isalnum() else "_" for ch in lower_name).strip("_")
    return sanitized or "model"


def _expected_causal_graph_paths(
    datasets_dir: str,
    discovery_model_name_or_path: str,
    layer_start: int,
    layer_end: int,
):
    model_tag = _infer_model_tag(discovery_model_name_or_path)
    output_tag = f"{model_tag}_heads_l{int(layer_start)}_{int(layer_end)}"
    return (
        os.path.join(datasets_dir, f"causal_graph_{output_tag}.npy"),
        os.path.join(datasets_dir, f"causal_variables_{output_tag}.txt"),
    )


def _find_latest_causal_graph_outputs(datasets_dir: str, required_prefix=None):
    pairs = []
    for graph_name in os.listdir(datasets_dir):
        if not graph_name.startswith("causal_graph_") or not graph_name.endswith(".npy"):
            continue
        tag = graph_name[len("causal_graph_") : -len(".npy")]
        if required_prefix is not None and not tag.startswith(required_prefix):
            continue
        graph_path = os.path.join(datasets_dir, graph_name)
        vars_path = os.path.join(datasets_dir, f"causal_variables_{tag}.txt")
        if not os.path.exists(vars_path):
            continue
        pairs.append((os.path.getmtime(graph_path), graph_path, vars_path))

    if not pairs:
        return None, None

    _, graph_path, vars_path = max(pairs, key=lambda row: row[0])
    return graph_path, vars_path


def _collect_head_degree_records(causal_graph: np.ndarray, var_names, var_layers):
    n_vars = len(var_names)
    if causal_graph.shape != (n_vars, n_vars):
        raise ValueError(
            f"Adjacency shape does not match variable count: {causal_graph.shape} vs ({n_vars}, {n_vars})"
        )

    head_layers = sorted(
        int(layer)
        for name, layer in zip(var_names, var_layers)
        if _var_role(name) == "head"
    )
    head_layers = sorted(set(head_layers))
    start_layer = head_layers[0] if head_layers else None
    end_layer = head_layers[-1] if head_layers else None

    in_degrees = causal_graph.sum(axis=0)
    out_degrees = causal_graph.sum(axis=1)
    records = []
    for idx, (name, layer) in enumerate(zip(var_names, var_layers)):
        if _var_role(name) != "head":
            continue

        layer = int(layer)
        in_degree = int(in_degrees[idx])
        out_degree = int(out_degrees[idx])
        total_degree = in_degree + out_degree
        is_start_layer = layer == start_layer
        is_end_layer = layer == end_layer
        is_endpoint_layer = is_start_layer or is_end_layer

        if total_degree == 0:
            status = "isolated"
        elif is_endpoint_layer:
            status = "endpoint_connected"
        elif in_degree == 0:
            status = "non_endpoint_out_only"
        elif out_degree == 0:
            status = "non_endpoint_in_only"
        else:
            status = "non_endpoint_in_and_out"

        records.append(
            {
                "idx": int(idx),
                "name": name,
                "layer": layer,
                "in_degree": in_degree,
                "out_degree": out_degree,
                "status": status,
                "is_start_layer": bool(is_start_layer),
                "is_end_layer": bool(is_end_layer),
            }
        )
    return records


def _should_keep_head_endpoint_aware(head_row) -> bool:
    in_degree = int(head_row["in_degree"])
    out_degree = int(head_row["out_degree"])

    if bool(head_row.get("is_start_layer", False)) and bool(head_row.get("is_end_layer", False)):
        return bool(in_degree > 0 or out_degree > 0)
    if bool(head_row.get("is_start_layer", False)):
        return bool(out_degree > 0)
    if bool(head_row.get("is_end_layer", False)):
        return bool(in_degree > 0)
    return bool(in_degree > 0 and out_degree > 0)


def _endpoint_aware_zero_reason(head_row) -> str:
    in_degree = int(head_row["in_degree"])
    out_degree = int(head_row["out_degree"])

    if in_degree == 0 and out_degree == 0:
        return "isolated"
    if bool(head_row.get("is_start_layer", False)) and bool(head_row.get("is_end_layer", False)):
        return "single_layer_endpoint_without_edges"
    if bool(head_row.get("is_start_layer", False)):
        return "start_layer_no_outgoing"
    if bool(head_row.get("is_end_layer", False)):
        return "end_layer_no_incoming"
    if in_degree == 0:
        return "middle_layer_out_only"
    if out_degree == 0:
        return "middle_layer_in_only"
    return "kept"


def extract_precise_components_endpoint_aware(
    causal_graph: np.ndarray,
    var_names,
    var_layers,
    update_mlp: bool = False,
    mlp_target_layer: int | None = None,
) -> dict:
    in_degrees = causal_graph.sum(axis=0)
    out_degrees = causal_graph.sum(axis=1)
    total_degrees = in_degrees + out_degrees
    has_mlp_nodes = any(_var_role(name) == "mlp" for name in var_names)

    head_record_map = {
        int(row["idx"]): row
        for row in _collect_head_degree_records(causal_graph, var_names, var_layers)
    }
    all_heads = {}
    zeroed_head_rows = []

    _emit("\n" + "=" * 80)
    _emit("Extracting precise-SFT components from causal graph")
    _emit("=" * 80)
    _emit("Selection rule for attention heads: endpoint-aware")
    _emit("  start layer: keep iff out_degree > 0")
    _emit("  end layer: keep iff in_degree > 0")
    _emit("  middle layers: keep iff in_degree > 0 and out_degree > 0")
    if update_mlp and has_mlp_nodes:
        if mlp_target_layer is None:
            _emit("Selection rule for MLP: keep iff total_degree > 0")
        else:
            _emit(
                "Selection rule for MLP: "
                f"only layer {mlp_target_layer} is eligible, and it is kept iff total_degree > 0"
            )
    elif update_mlp:
        if mlp_target_layer is None:
            _emit("Selection rule for MLP: keep the MLP in every layer that retains at least one causal head")
        else:
            _emit(
                "Selection rule for MLP: "
                f"only layer {mlp_target_layer} is eligible, and it is kept iff that layer retains at least one causal head"
            )
    else:
        _emit("Selection rule for MLP: disabled")

    for idx, (name, layer) in enumerate(zip(var_names, var_layers)):
        role = _var_role(name)
        layer = int(layer)

        if role == "head":
            row = head_record_map.get(int(idx))
            keep = _should_keep_head_endpoint_aware(row) if row is not None else False
            if keep:
                head_id = int(name.split("_H")[1])
                all_heads.setdefault(layer, set()).add(head_id)
            else:
                item = dict(row) if row is not None else {
                    "idx": int(idx),
                    "name": name,
                    "layer": layer,
                    "in_degree": int(in_degrees[idx]),
                    "out_degree": int(out_degrees[idx]),
                }
                item["zero_reason"] = (
                    _endpoint_aware_zero_reason(row) if row is not None else "missing_head_record"
                )
                zeroed_head_rows.append(item)
        elif (
            role == "mlp"
            and update_mlp
            and has_mlp_nodes
            and (mlp_target_layer is None or layer == int(mlp_target_layer))
            and int(total_degrees[idx]) > 0
        ):
            all_heads.setdefault(layer, set()).add(None)

    if update_mlp and not has_mlp_nodes:
        for layer_id, layer_items in list(all_heads.items()):
            if mlp_target_layer is not None and int(layer_id) != int(mlp_target_layer):
                continue
            if any(head_id is not None for head_id in layer_items):
                layer_items.add(None)

    _emit("Selected causal components:")
    for layer_id in sorted(all_heads.keys()):
        layer_items = all_heads[layer_id]
        has_mlp = None in layer_items
        num_heads = len(layer_items) - (1 if has_mlp else 0)
        suffix = " + MLP" if has_mlp else ""
        _emit(f"  Layer {layer_id}: {num_heads} heads{suffix}")

    if zeroed_head_rows:
        _emit("Dropped heads:")
        for row in zeroed_head_rows:
            _emit(
                f"  {row['name']} (layer={row['layer']}, in={row['in_degree']}, "
                f"out={row['out_degree']}, reason={row['zero_reason']})"
            )

    return all_heads


def extract_precise_components_from_positive_mine_edges(
    causal_graph: np.ndarray,
    var_names,
    var_layers,
    threshold: float = 0.0,
) -> dict:
    """
    Select attention heads directly from a MINE/causal graph matrix.

    Rule:
      if causal_graph[src, dst] > threshold, then the attention heads
      represented by src and dst are both selected for precise-SFT.

    This intentionally differs from the endpoint-aware discovery rule used by
    create_actvs-1.py: here every head touched by a positive MINE edge is
    trainable, and MLP nodes are ignored.
    """
    if causal_graph.shape != (len(var_names), len(var_names)):
        raise ValueError(
            f"Graph shape does not match variable count: "
            f"{causal_graph.shape} vs ({len(var_names)}, {len(var_names)})"
        )

    threshold = float(threshold)
    positive_edge_mask = np.asarray(causal_graph) > threshold
    np.fill_diagonal(positive_edge_mask, False)

    positive_indices = np.argwhere(positive_edge_mask)
    all_heads = {}
    selected_nodes = set()

    _emit("\n" + "=" * 80)
    _emit("Extracting precise-SFT heads from MINE graph")
    _emit("=" * 80)
    _emit(f"Selection rule: update every attention head touched by graph value > {threshold:g}")
    _emit("Selection rule for MLP: disabled")
    _emit(f"Positive graph edges: {int(positive_indices.shape[0])}")

    for src_idx, dst_idx in positive_indices:
        selected_nodes.add(int(src_idx))
        selected_nodes.add(int(dst_idx))

    for idx in sorted(selected_nodes):
        name = str(var_names[idx])
        if _var_role(name) != "head":
            continue
        try:
            head_id = int(name.split("_H", 1)[1])
        except (IndexError, ValueError):
            _emit(f"Warning: failed to parse head id from variable name: {name}", level="warning")
            continue
        layer = int(var_layers[idx])
        all_heads.setdefault(layer, set()).add(head_id)

    if not all_heads:
        raise RuntimeError(
            "No attention heads were selected from the MINE graph. "
            f"Check graph_path/vars_path and threshold={threshold:g}."
        )

    total_heads = 0
    _emit("Selected MINE heads:")
    for layer_id in sorted(all_heads.keys()):
        heads = sorted(head for head in all_heads[layer_id] if head is not None)
        total_heads += len(heads)
        _emit(f"  Layer {layer_id}: {len(heads)} heads -> {heads}")
    _emit(f"Total selected attention heads: {total_heads}")

    return all_heads


def extract_top_k_heads_from_mine_ib_scores(
    score_array: np.ndarray,
    args,
    vars_path: str | None = None,
    top_k: int = 48,
) -> dict:
    score_array = np.asarray(score_array)
    top_k = int(top_k)
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")

    _emit("\n" + "=" * 80)
    _emit("Extracting precise-SFT heads from MINE-IB scores")
    _emit("=" * 80)

    all_heads = {}
    selected_records = []

    if score_array.ndim == 1:
        if vars_path is None or not os.path.exists(vars_path):
            raise FileNotFoundError(
                "Selecting top-k heads from a 1D MINE-IB score vector requires vars_path. "
                f"vars_path={vars_path}"
            )
        var_names, var_layers = _load_var_metadata(vars_path)
        if len(var_names) != score_array.shape[0]:
            raise ValueError(
                f"Score-vector length does not match vars file: {score_array.shape[0]} vs {len(var_names)}"
            )

        records = []
        for idx, (score, name, layer) in enumerate(zip(score_array.tolist(), var_names, var_layers)):
            if not np.isfinite(score):
                continue
            if _var_role(name) != "head":
                continue
            try:
                head_id = int(str(name).split("_H", 1)[1])
            except (IndexError, ValueError):
                _emit(f"Warning: failed to parse head id from variable name: {name}", level="warning")
                continue
            records.append(
                {
                    "idx": int(idx),
                    "name": str(name),
                    "layer": int(layer),
                    "head": head_id,
                    "score": float(score),
                }
            )
        records.sort(key=lambda row: row["score"], reverse=True)
        selected_records = records[: min(top_k, len(records))]
    elif _looks_like_layer_head_score_matrix(score_array, args, vars_path):
        layer_axis, head_axis = _layer_head_axes_for_score_matrix(score_array, args, vars_path)
        records = []
        for row_idx in range(score_array.shape[0]):
            for head_idx in range(score_array.shape[1]):
                score = float(score_array[row_idx, head_idx])
                if not np.isfinite(score):
                    continue
                layer = int(layer_axis[row_idx])
                head = int(head_axis[head_idx])
                records.append(
                    {
                        "idx": int(row_idx * score_array.shape[1] + head_idx),
                        "name": f"L{layer}_H{head}",
                        "layer": int(layer),
                        "head": int(head),
                        "score": score,
                    }
                )
        records.sort(key=lambda row: row["score"], reverse=True)
        selected_records = records[: min(top_k, len(records))]
    else:
        raise ValueError(
            "Top-k MINE-IB head selection expects a 1D score vector or a 2D "
            "layer-head score matrix. Square 2D matrices are accepted when the "
            "shape matches graph_layer_start/graph_layer_end and/or the vars file "
            f"head metadata; got shape={score_array.shape}"
        )

    if not selected_records:
        raise RuntimeError("No attention heads were selected from the MINE-IB scores.")

    _emit(f"Selection rule: update the top {min(top_k, len(selected_records))} attention heads by MINE-IB score")
    _emit("Selection rule for MLP: disabled")
    for row in selected_records:
        all_heads.setdefault(int(row["layer"]), set()).add(int(row["head"]))

    total_heads = 0
    _emit("Selected MINE-IB heads:")
    for layer_id in sorted(all_heads.keys()):
        heads = sorted(int(head) for head in all_heads[layer_id] if head is not None)
        total_heads += len(heads)
        _emit(f"  Layer {layer_id}: {len(heads)} heads -> {heads}")
    _emit(f"Total selected attention heads: {total_heads}")

    ranked_preview = selected_records[: min(48, len(selected_records))]
    _emit("Top selected heads by score:")
    for rank, row in enumerate(ranked_preview, start=1):
        _emit(
            f"  #{rank}: {row['name']} (layer={row['layer']}, head={row['head']}, score={row['score']:.6f})"
        )

    return all_heads


def extract_heads_from_router_probability_scores(
    score_array: np.ndarray,
    args,
    vars_path: str | None = None,
    threshold: float = 0.35,
) -> dict:
    """
    Select attention heads from Router probability scores by threshold.

    Supported inputs:
      - 2D matrix [num_layers, num_heads], where rows map to
        graph_layer_start + row_idx. Square matrices such as 32x32 are accepted
        when they match graph_layer_start/graph_layer_end or vars metadata.
      - 1D score vector matching vars_path, where each entry maps to a variable.

    A head is trainable iff its probability score is finite and greater than
    threshold. This is used by train-IB.py for Router_l1_35_6976.npy.
    """
    score_array = np.asarray(score_array)
    threshold = float(threshold)

    _emit("\n" + "=" * 80)
    _emit("Extracting precise-SFT heads from Router probability scores")
    _emit("=" * 80)
    _emit(f"Selection rule: update every attention head with Router probability > {threshold:g}")
    _emit("Selection rule for MLP: disabled")

    all_heads = {}
    selected_records = []

    if score_array.ndim == 1:
        if vars_path is None or not os.path.exists(vars_path):
            raise FileNotFoundError(
                "Selecting heads from a 1D Router score vector requires vars_path. "
                f"vars_path={vars_path}"
            )
        var_names, var_layers = _load_var_metadata(vars_path)
        if len(var_names) != score_array.shape[0]:
            raise ValueError(
                f"Router score-vector length does not match vars file: "
                f"{score_array.shape[0]} vs {len(var_names)}"
            )

        for idx, (score, name, layer) in enumerate(zip(score_array.tolist(), var_names, var_layers)):
            score = float(score)
            if not np.isfinite(score) or score <= threshold:
                continue
            if _var_role(name) != "head":
                continue
            try:
                head_id = int(str(name).split("_H", 1)[1])
            except (IndexError, ValueError):
                _emit(f"Warning: failed to parse head id from variable name: {name}", level="warning")
                continue
            selected_records.append(
                {
                    "idx": int(idx),
                    "name": str(name),
                    "layer": int(layer),
                    "head": head_id,
                    "score": score,
                }
            )
    elif _looks_like_layer_head_score_matrix(score_array, args, vars_path):
        layer_axis, head_axis = _layer_head_axes_for_score_matrix(score_array, args, vars_path)
        for row_idx in range(score_array.shape[0]):
            for head_idx in range(score_array.shape[1]):
                score = float(score_array[row_idx, head_idx])
                if not np.isfinite(score) or score <= threshold:
                    continue
                layer = int(layer_axis[row_idx])
                head = int(head_axis[head_idx])
                selected_records.append(
                    {
                        "idx": int(row_idx * score_array.shape[1] + head_idx),
                        "name": f"L{layer}_H{head}",
                        "layer": int(layer),
                        "head": int(head),
                        "score": score,
                    }
                )
    else:
        raise ValueError(
            "Router probability threshold selection expects a 1D score vector or a "
            "2D layer-head score matrix. Square 2D matrices are accepted when the "
            "shape matches graph_layer_start/graph_layer_end and/or the vars file "
            f"head metadata; got shape={score_array.shape}"
        )

    if not selected_records:
        raise RuntimeError(
            "No attention heads were selected from Router probability scores. "
            f"Check graph_path and threshold={threshold:g}."
        )

    selected_records.sort(key=lambda row: (row["layer"], row["head"]))
    for row in selected_records:
        all_heads.setdefault(int(row["layer"]), set()).add(int(row["head"]))

    total_heads = 0
    _emit("Selected Router heads:")
    for layer_id in sorted(all_heads.keys()):
        heads = sorted(int(head) for head in all_heads[layer_id] if head is not None)
        total_heads += len(heads)
        _emit(f"  Layer {layer_id}: {len(heads)} heads -> {heads}")
    _emit(f"Total selected attention heads: {total_heads}")

    ranked_preview = sorted(selected_records, key=lambda row: row["score"], reverse=True)[: min(48, len(selected_records))]
    _emit("Top selected heads by Router probability:")
    for rank, row in enumerate(ranked_preview, start=1):
        _emit(
            f"  #{rank}: {row['name']} (layer={row['layer']}, head={row['head']}, prob={row['score']:.6f})"
        )

    return all_heads


def _resolve_corr2cause_split_paths(args):
    if getattr(args, "dataset_df_dir", None):
        base_dir = Path(args.dataset_df_dir).expanduser()
        filenames = list(getattr(args, "splits_filename", ["train.csv", "dev.csv", "test.csv"]))
        train_path = base_dir / filenames[0]
        test_path = base_dir / filenames[2] if len(filenames) >= 3 else None
        return str(train_path), str(test_path) if test_path is not None else None

    if getattr(args, "dataset_df_path", None):
        return str(Path(args.dataset_df_path).expanduser()), None

    raise ValueError("Cannot resolve Corr2Cause split paths from args.")


def build_causal_graph_from_corr2cause(args):
    proj_root = PRETRAINSAE_ROOT
    datasets_dir = proj_root / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    train_path, test_path = _resolve_corr2cause_split_paths(args)

    model_tag = _infer_model_tag(args.graph_model_name_or_path)
    model_prefix = f"{model_tag}_heads_l{int(args.graph_layer_start)}_"
    expected_graph, expected_vars = _expected_causal_graph_paths(
        str(datasets_dir),
        args.graph_model_name_or_path,
        args.graph_layer_start,
        args.graph_layer_end,
    )
    if getattr(args, "graph_path", None) is None:
        args.graph_path = expected_graph
    if getattr(args, "vars_path", None) is None:
        args.vars_path = expected_vars

    # ===================== 关键分支 1 =====================
    # 若“发现模型 + 层区间”对应的因果图文件已经存在，则这里直接复用，
    # 不再启动 create_actvs-1.py 做新的因果发现。
    # 也就是说，只有在 graph_path / vars_path 缺失时，下面才会真正执行
    # create_actvs-1.py。
    if os.path.exists(args.graph_path) and os.path.exists(args.vars_path):
        _emit(f"Using existing causal graph: {args.graph_path}")
        _emit(f"Using existing variable list: {args.vars_path}")
        return False

    script_path = proj_root / "create_actvs-1.py"
    if not script_path.exists():
        raise FileNotFoundError(f"create_actvs-1.py not found at: {script_path}")

    cmd = [
        sys.executable or "python3",
        str(script_path),
        "--model_name_or_path",
        args.graph_model_name_or_path,
        "--layer_start",
        str(args.graph_layer_start),
        "--layer_end",
        str(args.graph_layer_end),
        "--device",
        args.graph_device,
        "--train_path",
        train_path,
    ]
    if test_path is not None and os.path.exists(test_path):
        cmd.extend(["--test_path", test_path])

    # ===================== 关键分支 2 =====================
    # 走到这里，说明当前没有找到可直接复用的因果图文件。
    # 因此这里才真正调用 create_actvs-1.py 执行因果发现。
    _emit("Running causal discovery command:")
    _emit(" ".join(cmd))

    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout_text = ""
    stderr_text = ""
    graph_ready_while_running = False

    while True:
        # ===================== 关键分支 3 =====================
        # 轮询检查图文件是否已经落盘。
        # 一旦检测到 causal_graph_*.npy 和 causal_variables_*.txt 已生成，
        # 就说明 create_actvs-1.py 已经把后续训练真正需要的图文件写好了。
        # 此时主动终止 create_actvs-1.py，避免它继续做额外的后续工作。
        latest_graph, latest_vars = _find_latest_causal_graph_outputs(
            str(datasets_dir),
            required_prefix=model_prefix,
        )
        graph_ready = (
            (os.path.exists(expected_graph) and os.path.exists(expected_vars))
            or (latest_graph is not None and latest_vars is not None)
        )
        if graph_ready:
            graph_ready_while_running = True
            _emit(
                "Detected causal graph files on disk. "
                "Stopping create_actvs-1.py after graph generation."
            )
            process.terminate()
            try:
                stdout_text, stderr_text = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                _emit("create_actvs-1.py did not exit after SIGTERM; killing it.", level="warning")
                process.kill()
                stdout_text, stderr_text = process.communicate()
            break

        try:
            stdout_text, stderr_text = process.communicate(timeout=5)
            break
        except subprocess.TimeoutExpired:
            continue

    if stdout_text:
        _emit("\n[create_actvs stdout]\n" + stdout_text)
    if stderr_text:
        _emit("\n[create_actvs stderr]\n" + stderr_text, level="warning")

    if process.returncode not in (0, None) and not graph_ready_while_running:
        log.error("create_actvs-1.py exited with non-zero status: %s", process.returncode)
        fallback_graph, fallback_vars = _find_latest_causal_graph_outputs(
            str(datasets_dir),
            required_prefix=model_prefix,
        )
        if fallback_graph is not None and fallback_vars is not None:
            args.graph_path = fallback_graph
            args.vars_path = fallback_vars
            _emit("Causal discovery failed; falling back to existing graph files.", level="warning")
            return False
        raise RuntimeError("create_actvs-1.py failed and no fallback graph files were found.")

    if os.path.exists(expected_graph) and os.path.exists(expected_vars):
        args.graph_path = expected_graph
        args.vars_path = expected_vars
    else:
        latest_graph, latest_vars = _find_latest_causal_graph_outputs(
            str(datasets_dir),
            required_prefix=model_prefix,
        )
        args.graph_path = latest_graph
        args.vars_path = latest_vars

    if args.graph_path is None or args.vars_path is None:
        raise FileNotFoundError("Causal discovery finished, but output graph files were not found.")

    _emit(f"Using newly generated causal graph: {args.graph_path}")
    _emit(f"Using newly generated variable list: {args.vars_path}")
    return True


def prepare_causal_graph_assets(args):
    if getattr(args, "disable_causal_graph", False):
        return None

    datasets_dir = str(PRETRAINSAE_ROOT / "datasets")
    expected_graph, expected_vars = _expected_causal_graph_paths(
        datasets_dir,
        args.graph_model_name_or_path,
        args.graph_layer_start,
        args.graph_layer_end,
    )
    if getattr(args, "graph_path", None) is None:
        args.graph_path = expected_graph
    if getattr(args, "vars_path", None) is None:
        args.vars_path = expected_vars

    # ===================== 关键分支 4 =====================
    # 这是训练前最外层的“有图 / 无图”判断：
    # - 如果 graph_path 和 vars_path 都已存在：直接读取并使用现有因果图；
    # - 如果不存在：调用 build_causal_graph_from_corr2cause(args)，
    #   在当前运行中先生成因果图，再继续后面的 precise fine-tuning。
    graph_exists = bool(args.graph_path) and os.path.exists(args.graph_path)
    vars_exists = bool(args.vars_path) and os.path.exists(args.vars_path)
    router_matrix_without_vars = False
    if graph_exists and bool(getattr(args, "mine_graph_positive_edges", True)) and not vars_exists:
        try:
            graph_preview = np.load(args.graph_path, mmap_mode="r")
            router_matrix_without_vars = (
                _looks_like_layer_head_score_matrix(graph_preview, args, vars_path=None)
                and not bool(getattr(args, "mine_ib_select_top_k", False))
            )
        except Exception:
            router_matrix_without_vars = False

    if graph_exists and vars_exists:
        _emit("Using matching causal graph files:")
        _emit(f"  graph_path = {args.graph_path}")
        _emit(f"  vars_path  = {args.vars_path}")
    elif router_matrix_without_vars:
        _emit("Using Router probability matrix without variable list:")
        _emit(f"  graph_path = {args.graph_path}")
        _emit("  vars_path  = <not required for non-square layer-head Router matrix>")
    elif bool(getattr(args, "mine_graph_positive_edges", True)):
        raise FileNotFoundError(
            "MINE fine-tuning requires existing graph_path and vars_path files, except "
            "for non-square Router probability matrices selected by threshold. "
            "Automatic create_actvs-1.py discovery is disabled for mine_fintune. "
            f"graph_exists={graph_exists}, vars_exists={vars_exists}, "
            f"graph={args.graph_path}, vars={args.vars_path}"
        )
    else:
        created_now = build_causal_graph_from_corr2cause(args)
        if created_now:
            _emit("Causal graph discovery completed in this run.")
            _emit("Continuing directly with causal-graph precise fine-tuning using the new graph files.")

    if not graph_exists or (
        not router_matrix_without_vars and not vars_exists
    ):
        raise FileNotFoundError(
            f"Expected graph files were not found: graph={args.graph_path}, vars={args.vars_path}"
        )

    if getattr(args, "heads_save_path", None) is None:
        heads_filename = (
            (
                f"mine_ib_top{int(getattr(args, 'mine_ib_top_k_heads', 48))}_heads.pkl"
                if bool(getattr(args, "mine_ib_select_top_k", False))
                else "mine_positive_edge_heads.pkl"
            )
            if bool(getattr(args, "mine_graph_positive_edges", True))
            else "causal_heads_endpoint_aware.pkl"
        )
        args.heads_save_path = os.path.join(
            os.path.dirname(args.graph_path),
            heads_filename,
        )

    # ===================== 关键分支 5 =====================
    # 不论图文件是“原本就存在”还是“本次运行刚生成”，从这里开始，
    # 后续逻辑完全统一：
    # 1) 读取因果图；
    # 2) 从图中筛选要更新的 heads / MLP；
    # 3) 保存成 precise-SFT hooks 可直接消费的 pkl 配置文件。
    score_or_graph = np.load(args.graph_path)
    if bool(getattr(args, "mine_graph_positive_edges", True)) and bool(
        getattr(args, "mine_ib_select_top_k", False)
    ):
        all_heads = extract_top_k_heads_from_mine_ib_scores(
            score_or_graph,
            args,
            vars_path=args.vars_path,
            top_k=int(getattr(args, "mine_ib_top_k_heads", 48)),
        )
    elif (
        bool(getattr(args, "mine_graph_positive_edges", True))
        and (
            score_or_graph.ndim == 1
            or _looks_like_layer_head_score_matrix(score_or_graph, args, args.vars_path)
        )
    ):
        all_heads = extract_heads_from_router_probability_scores(
            score_or_graph,
            args,
            vars_path=args.vars_path,
            threshold=float(getattr(args, "mine_graph_threshold", 0.35)),
        )
    else:
        causal_graph, var_names, var_layers = load_causal_graph(args.graph_path, args.vars_path)
        if bool(getattr(args, "mine_graph_positive_edges", True)):
            all_heads = extract_precise_components_from_positive_mine_edges(
                causal_graph,
                var_names,
                var_layers,
                threshold=float(getattr(args, "mine_graph_threshold", 0.0)),
            )
        else:
            all_heads = extract_precise_components_endpoint_aware(
                causal_graph,
                var_names,
                var_layers,
                update_mlp=bool(getattr(args, "update_causal_graph_mlp", False)),
                mlp_target_layer=int(getattr(args, "graph_layer_end", 0)),
            )
    save_heads_for_precise_sft(all_heads, args.heads_save_path)
    return args.heads_save_path


def _unfreeze_sequence_classifier_head(model):
    classifier_attr_names = ["score", "classifier", "classification_head", "l1"]
    unfrozen = []
    for attr_name in classifier_attr_names:
        module = getattr(model, attr_name, None)
        if module is None:
            continue
        for parameter in module.parameters():
            parameter.requires_grad = True
        unfrozen.append(attr_name)

    if unfrozen:
        _emit(f"Unfroze sequence-classification head modules: {', '.join(unfrozen)}")
    else:
        _emit("Warning: no explicit sequence-classification head module was found to unfreeze.", level="warning")


def register_causal_graph_hooks_for_training(model, args):
    heads_path = getattr(args, "heads_save_path", None)
    if not heads_path:
        return model

    model_type = getattr(model.config, "model_type", "").lower()
    if any(marker in model_type for marker in ("mistral", "llama", "qwen", "glm", "chatglm")):
        _emit(
            f"Registering causal-graph hooks for model_type={model_type}, "
            f"precise_level={getattr(args, 'precise_level', 4)}, "
            f"heads_path={heads_path}"
        )
        register_hooks_for_precise_sft_mistral(
            model,
            precise_level=getattr(args, "precise_level", 4),
            heads_update_path=heads_path,
            rescale=getattr(args, "rescale", False),
        )
        _unfreeze_sequence_classifier_head(model)
        return model

    _emit(
        f"Warning: unsupported model type for causal-graph hooks: {model_type}. "
        "Falling back to full-parameter training.",
        level="warning",
    )
    return model
