"""One AR rollout loop shared by training, validation and eval-mode prediction."""

from datetime import datetime, timezone
from typing import Callable, Collection, Dict, List, Optional

import torch
from torch_geometric.data import HeteroData

from ar.buffer import ObsBuffer

_LEGACY_CHECK_DONE = False


def run_rollout(
    model,
    sequence: List[HeteroData],
    on_window: Callable,
    grad_windows: Optional[Collection[int]] = None,
    log_flow: Optional[str] = None,
) -> None:
    """Roll ``model`` through ``sequence`` (one window per AR step).

    Window 0 is encoded from its real observations. Window k > 0 is encoded
    from the buffer's tail over [t_k - input_window, t_k): real observations
    before the rollout init and earlier windows' predictions. Its targets are
    window k's real targets, used only for scoring.

    Args:
        model: GNNLightning module.
        sequence: Windows from ARWindowDataset, one target window apart.
        on_window: Called as ``on_window(k, inputs, predictions, mesh_features)``
            after each forward pass, before the predictions are fed back.
        grad_windows: Windows whose forward pass keeps gradients (training).
            Others run under no_grad. None leaves the grad mode unchanged.
        log_flow: If set (e.g. "TRAIN"), print an [ARFLOW] trace of this
            rollout under that tag: each window's input and target periods,
            where the input rows came from, and what leaves the buffer.
    """
    input_hours = int(model.hparams.get("input_window_hours", 12))
    target_seconds = int(model.hparams.get("target_window_hours", 12)) * 3600
    t0 = model._extract_init_time_unix(sequence[0])
    buffer = ObsBuffer(sequence[0], model.observation_config, t0, input_hours)
    swt = getattr(model, "swt", None)
    prev_predictions: Optional[Dict[str, List[torch.Tensor]]] = None

    for k, window in enumerate(sequence):
        t_k = model._extract_init_time_unix(window)
        if k == 0:
            inputs = window
        else:
            inputs = buffer.write_inputs(window, t_k)
            _legacy_check_once(model, sequence, k, prev_predictions, inputs)
        if log_flow:
            _log_window(log_flow, k, t_k, input_hours * 3600, target_seconds, window, inputs, buffer)

        grad = torch.is_grad_enabled() if grad_windows is None else (torch.is_grad_enabled() and k in grad_windows)
        with torch.set_grad_enabled(grad):
            result = model(inputs, is_first_ar_window=(k == 0))
        predictions, mesh_features = result if isinstance(result, tuple) else (result, None)

        on_window(k, inputs, predictions, mesh_features)

        # Feed back without a gradient path into earlier windows (pushforward).
        prev_predictions = {name: [p.detach() for p in preds] for name, preds in predictions.items()}
        if swt is not None and hasattr(swt, "detach_cache"):
            swt.detach_cache()
        if k < len(sequence) - 1:
            label = f"preds(w{k})"
            buffer.append_predictions(prev_predictions, inputs, t_k, t_k + target_seconds, label=label)
            dropped = buffer.drop_before(t_k + target_seconds - input_hours * 3600)
            if log_flow:
                print(f"[ARFLOW][{log_flow}]   buffer += {label} [{_t(t_k)}, {_t(t_k + target_seconds)})", flush=True)
                for name, _start, end in dropped:
                    print(f"[ARFLOW][{log_flow}]   buffer -= {name} (ended {_t(end)}; "
                          f"before every later input window)", flush=True)


def _t(unix: int, minutes: bool = False) -> str:
    fmt = "%m-%d %H:%MZ" if minutes else "%m-%d %HZ"
    return datetime.fromtimestamp(int(unix), timezone.utc).strftime(fmt)


def _rows(counts: Dict[str, int]) -> str:
    nonzero = {k: v for k, v in counts.items() if v}
    return f"total={sum(nonzero.values())} " + " ".join(f"{k}={v}" for k, v in nonzero.items())


def _log_window(tag, k, t_k, input_seconds, target_seconds, window, inputs, buffer) -> None:
    """Print where window k's input rows came from and its target period."""
    p = f"[ARFLOW][{tag}]"
    print(f"{p} window {k}  bin={getattr(window, 'bin_name', '?')}  init {_t(t_k)}", flush=True)
    print(f"{p}   input  [{_t(t_k - input_seconds)}, {_t(t_k)})", flush=True)
    if k == 0:
        counts, tmin, tmax = {}, None, None
        for nt in inputs.node_types:
            if nt.endswith("_input") and inputs[nt].x is not None:
                counts[nt[: -len("_input")]] = int(inputs[nt].x.shape[0])
                t = getattr(inputs[nt], "input_times", None)
                if t is not None and t.numel():
                    tmin = int(t.min()) if tmin is None else min(tmin, int(t.min()))
                    tmax = int(t.max()) if tmax is None else max(tmax, int(t.max()))
        span = f"obs {_t(tmin, True)}..{_t(tmax, True)}" if tmin is not None else "no obs"
        print(f"{p}     = real obs  ({span})  {_rows(counts)}", flush=True)
    else:
        if not buffer.last_sources:
            print(f"{p}     = (empty: nothing in the buffer falls in this period)", flush=True)
        for i, (name, src) in enumerate(sorted(buffer.last_sources.items(), key=lambda kv: kv[1]["start"])):
            span = f"obs {_t(int(src['tmin']), True)}..{_t(int(src['tmax']), True)}"
            print(f"{p}     {'=' if i == 0 else '+'} {name} [{_t(src['start'])}, {_t(src['end'])})  "
                  f"({span})  {_rows(src['rows'])}", flush=True)
    print(f"{p}   target [{_t(t_k)}, {_t(t_k + target_seconds)})", flush=True)


def _legacy_check_once(model, sequence, k, prev_predictions, inputs) -> None:
    """Once per process: compare the buffer's first synthetic inputs with the
    previous build_synthetic_window, and print where they differ.

    With equal input and target windows they should match row for row, except
    where the old builder kept real observations or dropped predictions.
    """
    global _LEGACY_CHECK_DONE
    if _LEGACY_CHECK_DONE:
        return
    _LEGACY_CHECK_DONE = True
    try:
        from ar.synthetic import build_synthetic_window

        legacy = build_synthetic_window(
            prev_predictions,
            prev_window=sequence[k - 1],
            template_window=sequence[k],
            observation_config=model.observation_config,
        )
        for node_type in inputs.node_types:
            if not node_type.endswith("_input"):
                continue
            new_x, old_x = inputs[node_type].x, legacy[node_type].x
            etype = (node_type, "to", "mesh")
            new_e = inputs[etype].edge_index if etype in inputs.edge_types else None
            old_e = legacy[etype].edge_index if etype in legacy.edge_types else None
            same_x = new_x.shape == old_x.shape and bool(torch.equal(new_x, old_x.to(new_x.dtype)))
            same_e = (new_e is not None and old_e is not None and new_e.shape == old_e.shape
                      and bool(torch.equal(new_e, old_e.to(new_e.device))))
            print(f"[BUFCHECK] ar{k} {node_type}: rows new={new_x.shape[0]} old={old_x.shape[0]} "
                  f"x={'same' if same_x else 'DIFF'} edges={'same' if same_e else 'DIFF'}", flush=True)
    except Exception as e:
        print(f"[BUFCHECK] skipped: {e}", flush=True)
