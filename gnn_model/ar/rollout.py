"""One AR rollout loop shared by training, validation and eval-mode prediction."""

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
            buffer.append_predictions(prev_predictions, inputs, t_k, t_k + target_seconds)
            buffer.drop_before(t_k + target_seconds - input_hours * 3600)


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
