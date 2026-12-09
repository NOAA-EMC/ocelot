"""Observation buffer for AR rollout (GraphCast-style sliding input).

The buffer holds encoder-input rows on a time axis: the real observations
of the first window (all before the rollout init time T0), followed by the
model's predictions for each AR window, placed at that window's target
locations. The input of AR window k is the buffer's tail over
[t_k - input_window, t_k), the analogue of GraphCast's
``concat([inputs, predictions]).tail(input_duration)``.

Every row is stored in the real encoder-input layout (see input_features.py),
together with its channel mask, position, time, optional pressure level and
its input->mesh edges, so a tail can be written straight onto a window's
``*_input`` nodes.
"""

import copy
from typing import Dict, List, Optional

import torch
from torch_geometric.data import HeteroData

from ar.input_features import _build_input_rows, _instrument_layout


def _inst_name(base_type: str) -> Optional[str]:
    if "_target_step" in base_type:
        return base_type.split("_target_step")[0]
    if base_type.endswith("_target"):
        return base_type[: -len("_target")]
    return None


class _Chunk:
    """Rows from one source (real window-0 inputs, or one predicted sub-step).

    ``start``/``end`` bound the period the rows belong to. Row times are
    clamped into [start, end) so an observation on a window boundary stays
    with the window it was predicted in.
    """

    def __init__(self, x, mask, lat, lon, times, pressure_level, edge_src, edge_dst, edge_attr, start, end,
                 label=""):
        self.label = label                # source, for the [ARFLOW] log: "real obs" or "preds(wK)"
        self.x = x
        self.mask = mask
        self.lat = lat
        self.lon = lon
        self.pressure_level = pressure_level
        self.edge_src = edge_src          # local row index of each input->mesh edge
        self.edge_dst = edge_dst          # mesh node index
        self.edge_attr = edge_attr
        self.start = int(start)
        self.end = int(end)
        self.times = times.clamp(min=self.start, max=self.end - 1)


class ObsBuffer:
    """Per-instrument input rows on a time axis for one AR rollout.

    Args:
        first_window: Window 0 of the sequence (real inputs and targets).
        observation_config: Per-instrument config (features, metadata, sat_ids).
        init_time_unix: Rollout init time T0 (start of window 0's targets).
        input_window_hours: Length of an encoder input window.
    """

    def __init__(self, first_window: HeteroData, observation_config: dict, init_time_unix: int, input_window_hours: int):
        self.cfg = observation_config
        self.input_seconds = int(input_window_hours) * 3600
        self._chunks: Dict[str, List[_Chunk]] = {}
        # Real window-0 inputs: the template for fallback columns when a target
        # row lacks a time, metadata or satellite ID. They are all before T0.
        self._first_x: Dict[str, torch.Tensor] = {}
        # Where the rows of the last write_inputs() came from: label -> start, end,
        # rows per instrument, actual time span. Read by the [ARFLOW] log.
        self.last_sources: Dict[str, dict] = {}

        for node_type in first_window.node_types:
            if not node_type.endswith("_input"):
                continue
            store = first_window[node_type]
            x = store.x
            self._first_x[node_type] = x
            self._chunks[node_type] = []
            if x is None or x.shape[0] == 0:
                continue
            times = getattr(store, "input_times", None)
            if times is None or times.numel() != x.shape[0]:
                raise ValueError(
                    f"{node_type}: AR rollout needs per-row input_times on real inputs "
                    f"(always stored since --init_window_freq was added)."
                )
            ei, ea = _edges(first_window, (node_type, "to", "mesh"))
            self._chunks[node_type].append(_Chunk(
                x=x,
                mask=getattr(store, "input_channel_mask", None),
                lat=store.lat,
                lon=store.lon,
                times=times.long(),
                pressure_level=getattr(store, "pressure_level", None),
                edge_src=ei[0],
                edge_dst=ei[1],
                edge_attr=ea,
                start=int(init_time_unix) - self.input_seconds,
                end=int(init_time_unix),
                label="real obs",
            ))

    def append_predictions(self, predictions: Dict[str, List[torch.Tensor]], window: HeteroData,
                           window_start_unix: int, window_end_unix: int, label: str = "preds") -> None:
        """Add one window's predictions at that window's target locations.

        Encoder edges for the predicted rows are the window's decoder edges,
        flipped (mesh->target becomes input->mesh), as before.
        """
        for base_type, pred_list in predictions.items():
            inst_name = _inst_name(base_type)
            input_node_type = f"{inst_name}_input"
            if inst_name is None or input_node_type not in self._chunks or not pred_list:
                continue
            template_x = self._first_x[input_node_type]
            layout = _instrument_layout(self.cfg, inst_name, template_x.shape[1])

            for step_idx, step_pred in enumerate(pred_list):
                step_nt = f"{inst_name}_target_step{step_idx}"
                if step_pred is None or step_pred.numel() == 0 or step_nt not in window.node_types:
                    continue
                tgt = window[step_nt]
                n = step_pred.shape[0]
                n_tgt = int(tgt.y.shape[0]) if getattr(tgt, "y", None) is not None else -1
                if n_tgt != n or not hasattr(tgt, "lat"):
                    raise RuntimeError(
                        f"{step_nt}: pred rows={n} target rows={n_tgt} has_lat={hasattr(tgt, 'lat')}"
                    )

                device = template_x.device
                tmask = getattr(tgt, "target_channel_mask", None)
                if tmask is not None and tmask.ndim == 2 and tmask.shape == (n, layout["n_ch"]):
                    chan_mask = tmask.to(device=device, dtype=torch.bool)
                else:
                    print(f"[MASKDIAG] {step_nt}: fallback all-valid mask "
                          f"(tmask={None if tmask is None else tuple(tmask.shape)}, N_step={n})", flush=True)
                    chan_mask = torch.ones(n, layout["n_ch"], dtype=torch.bool, device=device)

                x = _build_input_rows(step_pred.to(device=device, dtype=template_x.dtype),
                                      chan_mask, tgt, template_x, layout, inst_name)
                times = getattr(tgt, "obs_time_unix", None)
                if times is None or times.numel() != n:
                    times = torch.full((n,), int(window_start_unix), dtype=torch.long, device=device)
                ei, ea = _edges(window, ("mesh", "to", step_nt))
                self._chunks[input_node_type].append(_Chunk(
                    x=x,
                    mask=chan_mask,
                    lat=tgt.lat[:n].to(device=device, dtype=torch.float32),
                    lon=tgt.lon[:n].to(device=device, dtype=torch.float32),
                    times=times.to(device=device).long(),
                    pressure_level=getattr(tgt, "pressure_level", None),
                    edge_src=ei[1],
                    edge_dst=ei[0],
                    edge_attr=ea,
                    start=window_start_unix,
                    end=window_end_unix,
                    label=label,
                ))

    def drop_before(self, t_unix: int) -> List[tuple]:
        """Forget chunks whose whole period ends at or before ``t_unix``.

        Returns the (label, start, end) of each dropped source, for the [ARFLOW] log.
        """
        dropped = {}
        for node_type, chunks in self._chunks.items():
            for c in chunks:
                if c.end <= int(t_unix):
                    dropped[c.label] = (c.label, c.start, c.end)
            self._chunks[node_type] = [c for c in chunks if c.end > int(t_unix)]
        return sorted(dropped.values(), key=lambda d: d[1])

    def write_inputs(self, template: HeteroData, t_unix: int) -> HeteroData:
        """Return a copy of ``template`` whose inputs are the buffer's tail
        over [t_unix - input_window, t_unix).

        Every ``*_input`` node is replaced; the template's own real inputs are
        never kept, so no observation after T0 can reach the encoder.
        """
        t_start, t_end = int(t_unix) - self.input_seconds, int(t_unix)
        out = copy.deepcopy(template)
        self.last_sources = {}
        for node_type, chunks in self._chunks.items():
            if node_type not in out.node_types:
                continue
            inst_name = node_type[: -len("_input")]
            n_ch = len(_instrument_cfg(self.cfg, inst_name).get("features") or [])
            ref_x = self._first_x[node_type]

            xs, masks, lats, lons, times, plevs = [], [], [], [], [], []
            srcs, dsts, attrs = [], [], []
            offset = 0
            for c in chunks:
                keep = (c.times >= t_start) & (c.times < t_end)
                if not bool(keep.any()):
                    continue
                rows = keep.nonzero(as_tuple=True)[0]
                src = self.last_sources.setdefault(
                    c.label, {"start": c.start, "end": c.end, "rows": {}, "tmin": None, "tmax": None})
                src["rows"][inst_name] = src["rows"].get(inst_name, 0) + rows.numel()
                kept_t = c.times[rows]
                src["tmin"] = kept_t.min() if src["tmin"] is None else torch.minimum(src["tmin"], kept_t.min())
                src["tmax"] = kept_t.max() if src["tmax"] is None else torch.maximum(src["tmax"], kept_t.max())
                new_idx = torch.full((c.x.shape[0],), -1, dtype=torch.long, device=c.x.device)
                new_idx[rows] = torch.arange(rows.numel(), device=c.x.device) + offset

                xs.append(c.x[rows])
                masks.append(c.mask[rows] if c.mask is not None
                             else torch.ones(rows.numel(), n_ch, dtype=torch.bool, device=c.x.device))
                lats.append(c.lat[rows])
                lons.append(c.lon[rows])
                times.append(c.times[rows])
                plevs.append(c.pressure_level[rows] if c.pressure_level is not None else None)

                e_keep = keep[c.edge_src]
                srcs.append(new_idx[c.edge_src[e_keep]])
                dsts.append(c.edge_dst[e_keep])
                if c.edge_attr is not None:
                    attrs.append(c.edge_attr[e_keep].float())
                offset += rows.numel()

            store = out[node_type]
            dev = ref_x.device
            store.x = torch.cat(xs) if xs else ref_x.new_zeros((0, ref_x.shape[1]))
            store.input_channel_mask = torch.cat(masks) if masks else torch.zeros((0, n_ch), dtype=torch.bool, device=dev)
            store.lat = torch.cat(lats) if lats else torch.zeros((0,), device=dev)
            store.lon = torch.cat(lons) if lons else torch.zeros((0,), device=dev)
            store.input_times = torch.cat(times) if times else torch.zeros((0,), dtype=torch.long, device=dev)
            if plevs and all(p is not None for p in plevs):
                store.pressure_level = torch.cat(plevs).long()
            elif "pressure_level" in store:
                del store.pressure_level
            # Row-aligned with the template's real inputs; meaningless for buffer rows.
            if "input_features_raw" in store:
                del store.input_features_raw

            etype = (node_type, "to", "mesh")
            attr_dim = attrs[0].shape[1] if attrs else 4
            out[etype].edge_index = (torch.stack([torch.cat(srcs), torch.cat(dsts)]) if srcs
                                     else torch.zeros((2, 0), dtype=torch.long, device=dev))
            out[etype].edge_attr = (torch.cat(attrs) if len(attrs) == len(srcs) and attrs
                                    else torch.zeros((0, attr_dim), device=dev))
        return out


def _instrument_cfg(observation_config: dict, inst_name: str) -> dict:
    for obs_type in ("satellite", "conventional"):
        cfg = (observation_config or {}).get(obs_type, {}).get(inst_name)
        if cfg is not None:
            return cfg
    raise KeyError(f"{inst_name}: not found in observation_config")


def _edges(window: HeteroData, etype):
    """(edge_index [2,E] long, edge_attr [E,F] or None) for ``etype``, empty if absent."""
    if etype in window.edge_types:
        ei = getattr(window[etype], "edge_index", None)
        if ei is not None:
            ea = getattr(window[etype], "edge_attr", None)
            return ei.long(), (ea if ea is not None and ea.shape[0] == ei.shape[1] else None)
    dev = None
    for nt in window.node_types:
        x = getattr(window[nt], "x", None)
        if x is not None:
            dev = x.device
            break
    return torch.zeros((2, 0), dtype=torch.long, device=dev), None
