"""Trace-grounded live telemetry HUD computation & 2x-supersampled PIL video compositors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_REGULAR_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
)

_BOLD_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
    ("/System/Library/Fonts/SFNS.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
)

_MONO_FONT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("/System/Library/Fonts/Menlo.ttc", 1),
    ("/System/Library/Fonts/Menlo.ttc", 0),
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
    ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
)


def compute_live_trace_hud_timeline(
    trace_dict: Mapping[str, Any],
    eval_times: Sequence[float] | np.ndarray,
    *,
    policy_name: str | None = None,
) -> dict[str, Any]:
    """Compute deterministic, trace-grounded live per-frame HUD telemetry bound to `trace_sha256`."""
    frames = list(trace_dict.get("frames") or ())
    if not frames:
        raise ValueError("Cannot compute live HUD timeline from empty trace frames.")

    metrics = dict(trace_dict.get("metrics") or {})
    dt_ctrl = float(trace_dict.get("dt_ctrl", 0.10))
    sim_times = np.array([float(fr["t"]) for fr in frames], dtype=np.float64)
    n_sim = len(frames)

    veh_first_t: dict[str, float] = {}
    veh_last_t: dict[str, float] = {}
    veh_first_stop_t: dict[str, float] = {}
    ped_first_t: dict[str, float] = {}
    ped_last_t: dict[str, float] = {}

    last_frame_vids = {str(v["id"]) for v in (frames[-1].get("vehicles") or ())}
    last_frame_pids = {str(p["id"]) for p in (frames[-1].get("pedestrians") or ())}

    step_active_v = np.zeros((n_sim,), dtype=np.int64)
    step_stopped_v = np.zeros((n_sim,), dtype=np.int64)
    step_mean_spd = np.zeros((n_sim,), dtype=np.float64)
    step_seen_v = np.zeros((n_sim,), dtype=np.int64)
    step_ever_stopped_v = np.zeros((n_sim,), dtype=np.int64)
    step_cum_stop_s = np.zeros((n_sim,), dtype=np.float64)

    has_peds = ("ped_total" in metrics) or any(bool(fr.get("pedestrians")) for fr in frames)
    step_seen_p = np.zeros((n_sim,), dtype=np.int64)
    step_active_p = np.zeros((n_sim,), dtype=np.int64)
    step_cum_ped_wait_s = np.zeros((n_sim,), dtype=np.float64)

    cum_stop_total_s = 0.0
    cum_ped_wait_total_s = 0.0

    for idx, fr in enumerate(frames):
        ft = float(fr["t"])
        vehs = fr.get("vehicles") or ()
        step_active_v[idx] = len(vehs)
        spd_sum = 0.0
        n_stop_now = 0
        for v in vehs:
            vid = str(v["id"])
            spd = max(0.0, float(v.get("v", 0.0)))
            spd_sum += spd
            if vid not in veh_first_t:
                veh_first_t[vid] = ft
            veh_last_t[vid] = ft
            if spd < 0.5:
                n_stop_now += 1
                cum_stop_total_s += dt_ctrl
                if vid not in veh_first_stop_t:
                    veh_first_stop_t[vid] = ft
        step_stopped_v[idx] = n_stop_now
        step_mean_spd[idx] = (spd_sum / float(len(vehs))) if vehs else 0.0
        step_seen_v[idx] = len(veh_first_t)
        step_ever_stopped_v[idx] = len(veh_first_stop_t)
        step_cum_stop_s[idx] = cum_stop_total_s

        if has_peds:
            peds = fr.get("pedestrians") or ()
            step_active_p[idx] = len(peds)
            for p in peds:
                pid = str(p["id"])
                if pid not in ped_first_t:
                    ped_first_t[pid] = ft
                ped_last_t[pid] = ft
                if str(p.get("state", "")) == "waiting_curb":
                    cum_ped_wait_total_s += dt_ctrl
            step_seen_p[idx] = len(ped_first_t)
            step_cum_ped_wait_s[idx] = cum_ped_wait_total_s

    veh_retire_arr = np.array(
        sorted(lt + 0.5 * dt_ctrl for vid, lt in veh_last_t.items() if vid not in last_frame_vids),
        dtype=np.float64,
    )
    ped_retire_arr = np.array(
        sorted(lt + 0.5 * dt_ctrl for pid, lt in ped_last_t.items() if pid not in last_frame_pids),
        dtype=np.float64,
    )

    # First occurrence timestamp of each unique colliding pair so collision counter ticks dynamically
    veh_col_pair_t: dict[tuple[str, str], float] = {}
    for evt in trace_dict.get("collisions") or ():
        vi, vj = str(evt.get("veh_i", "")), str(evt.get("veh_j", ""))
        pair = (vi, vj) if vi <= vj else (vj, vi)
        et = float(evt.get("t", 0.0))
        if pair not in veh_col_pair_t or et < veh_col_pair_t[pair]:
            veh_col_pair_t[pair] = et
    veh_col_times = np.array(sorted(veh_col_pair_t.values()), dtype=np.float64)

    ped_col_pair_t: dict[tuple[str, str], float] = {}
    for evt in trace_dict.get("ped_collisions") or ():
        pair = (str(evt.get("veh_id", "")), str(evt.get("ped_id", "")))
        et = float(evt.get("t", 0.0))
        if pair not in ped_col_pair_t or et < ped_col_pair_t[pair]:
            ped_col_pair_t[pair] = et
    ped_col_times = np.array(sorted(ped_col_pair_t.values()), dtype=np.float64)

    n_total_v = int(metrics.get("n_total", len(veh_first_t)))
    n_total_p = int(metrics.get("ped_total", len(ped_first_t))) if has_peds else 0
    ep_delay_s = float(metrics.get("mean_delay_all_s", 0.0))
    ep_nonstop = float(metrics.get("nonstop_rate", 1.0))
    ep_ped_wait_s = float(metrics["ped_mean_wait_s"]) if "ped_mean_wait_s" in metrics else None

    eval_arr = np.asarray(eval_times, dtype=np.float64)
    hud_frames: list[dict[str, Any]] = []
    for f_idx, t_val in enumerate(eval_arr.tolist()):
        s_i = int(np.clip(np.searchsorted(sim_times, t_val, side="right") - 1, 0, n_sim - 1))
        cleared_v = int(np.searchsorted(veh_retire_arr, t_val + 1e-7, side="right"))
        seen_v = int(step_seen_v[s_i])
        ever_st = int(step_ever_stopped_v[s_i])
        live_ns = (float(seen_v - ever_st) / float(seen_v)) if seen_v > 0 else 1.0
        live_stop_wait = (float(step_cum_stop_s[s_i]) / float(seen_v)) if seen_v > 0 else 0.0
        live_v_cols = int(np.searchsorted(veh_col_times, t_val + 1e-7, side="right"))
        live_p_cols = int(np.searchsorted(ped_col_times, t_val + 1e-7, side="right"))

        row: dict[str, Any] = {
            "frame_idx": int(f_idx),
            "t_s": round(float(t_val), 4),
            "cleared_vehicles": cleared_v,
            "total_vehicles": n_total_v,
            "active_vehicles": int(step_active_v[s_i]),
            "stopped_vehicles": int(step_stopped_v[s_i]),
            "live_mean_speed_mps": round(float(step_mean_spd[s_i]), 3),
            "live_nonstop_rate": round(live_ns, 5),
            "live_mean_stop_wait_s": round(live_stop_wait, 3),
            "episode_mean_delay_s": round(ep_delay_s, 4),
            "episode_nonstop_rate": round(ep_nonstop, 5),
            "live_veh_collisions": live_v_cols,
            "live_ped_collisions": live_p_cols,
            "live_total_collisions": live_v_cols + live_p_cols,
            "has_pedestrians": bool(has_peds),
        }
        if has_peds:
            seen_p = int(step_seen_p[s_i])
            cleared_p = int(np.searchsorted(ped_retire_arr, t_val + 1e-7, side="right"))
            live_pw = (float(step_cum_ped_wait_s[s_i]) / float(seen_p)) if seen_p > 0 else 0.0
            row["ped_cleared"] = cleared_p
            row["ped_total"] = n_total_p
            row["active_pedestrians"] = int(step_active_p[s_i])
            row["live_ped_mean_wait_s"] = round(live_pw, 4)
            row["episode_ped_mean_wait_s"] = round(ep_ped_wait_s, 4) if ep_ped_wait_s is not None else round(live_pw, 4)
        hud_frames.append(row)

    return {
        "trace_sha256": str(trace_dict.get("trace_sha256", "")),
        "frames_sha256": str(trace_dict.get("frames_sha256", "")),
        "cohort_sha256": str(trace_dict.get("cohort_sha256", metrics.get("cohort_sha256", ""))),
        "ped_cohort_sha256": trace_dict.get("ped_cohort_sha256", metrics.get("ped_cohort_sha256")),
        "network_name": str(trace_dict.get("network_name", metrics.get("network_name", ""))),
        "seed": int(trace_dict.get("seed", metrics.get("seed", 0))),
        "policy_name": str(policy_name or trace_dict.get("policy_name", "unknown")),
        "has_pedestrians": bool(has_peds),
        "frames": hud_frames,
    }


def _load_clean_font(
    size_px: int,
    *,
    bold: bool = False,
    mono: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = _MONO_FONT_CANDIDATES if mono else (_BOLD_FONT_CANDIDATES if bold else _REGULAR_FONT_CANDIDATES)
    for path_s, face_idx in cands:
        p = Path(path_s)
        if p.is_file():
            return ImageFont.truetype(str(p), size=size_px, index=face_idx)
    return ImageFont.load_default()


def _draw_frosted_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    radius: int,
    fill: tuple[int, int, int, int] = (10, 14, 22, 196),
    outline: tuple[int, int, int, int] = (232, 240, 255, 44),
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _text_size(
    draw: ImageDraw.ImageDraw,
    txt: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), txt, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def overlay_single_view_hud_image(
    img: Image.Image,
    hud_frame: Mapping[str, Any],
    *,
    policy_label: str = "Lightless Neural-DBN Weaving",
    scenario_label: str = "Unseen 3x3 Asymmetric",
    trace_sha256: str = "",
    show_dbn_legend: bool = False,
) -> Image.Image:
    """Composite translucent dark-glass trace-grounded telemetry HUD onto one frame."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    canvas = rgb.convert("RGBA")

    # 2x supersampled overlay so rounded pill corners & small monospace text anti-alias cleanly
    W, H = w * 2, h * 2
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    sf = h / 720.0
    pad_x = int(round(32 * sf))
    pad_y = int(round(24 * sf))

    f_title = _load_clean_font(max(22, int(round(32 * sf))), bold=True)
    f_sub = _load_clean_font(max(16, int(round(20 * sf))), bold=False)
    f_mono_lg = _load_clean_font(max(22, int(round(30 * sf))), mono=True)
    f_stat_val = _load_clean_font(max(18, int(round(25 * sf))), mono=True)
    f_stat_lbl = _load_clean_font(max(13, int(round(16 * sf))), bold=True)
    f_badge = _load_clean_font(max(17, int(round(22 * sf))), bold=True)
    f_tiny = _load_clean_font(max(14, int(round(17 * sf))), mono=True)

    # Top bar
    top_h = int(round(88 * sf))
    top_box = (pad_x, pad_y, W - pad_x, pad_y + top_h)
    _draw_frosted_pill(dr, top_box, radius=int(round(18 * sf)), fill=(10, 14, 22, 188), outline=(255, 255, 255, 42), width=2)

    acc_x0 = top_box[0] + int(round(18 * sf))
    dr.rounded_rectangle(
        (acc_x0, top_box[1] + int(round(18 * sf)), acc_x0 + int(round(7 * sf)), top_box[3] - int(round(18 * sf))),
        radius=4,
        fill=(14, 212, 245, 245),
    )

    tx = acc_x0 + int(round(22 * sf))
    dr.text((tx, top_box[1] + int(round(14 * sf))), policy_label, font=f_title, fill=(246, 250, 255, 250))
    dr.text((tx, top_box[1] + int(round(52 * sf))), scenario_label, font=f_sub, fill=(176, 192, 214, 232))

    n_cols = int(hud_frame.get("live_total_collisions", 0))
    col_txt = "0 COLLISIONS" if n_cols == 0 else f"{n_cols} COLLISION{'S' if n_cols != 1 else ''}"
    col_bg = (16, 148, 86, 224) if n_cols == 0 else (206, 36, 44, 238)
    col_outline = (110, 242, 178, 120) if n_cols == 0 else (255, 130, 130, 150)
    cw_b, ch_b = _text_size(dr, col_txt, f_badge)
    b_pad_x, b_pad_y = int(round(18 * sf)), int(round(12 * sf))
    bx1 = top_box[2] - int(round(18 * sf))
    bx0 = bx1 - cw_b - 2 * b_pad_x
    by0 = top_box[1] + (top_h - (ch_b + 2 * b_pad_y)) // 2
    dr.rounded_rectangle((bx0, by0, bx1, by0 + ch_b + 2 * b_pad_y), radius=int(round(12 * sf)), fill=col_bg, outline=col_outline, width=2)
    dr.text((bx0 + b_pad_x, by0 + b_pad_y - int(round(2 * sf))), col_txt, font=f_badge, fill=(252, 255, 253, 255))

    t_str = f"t = {float(hud_frame.get('t_s', 0.0)):5.1f}s"
    tw_t, th_t = _text_size(dr, t_str, f_mono_lg)
    dr.text((bx0 - int(round(28 * sf)) - tw_t, top_box[1] + (top_h - th_t) // 2 - int(round(3 * sf))), t_str, font=f_mono_lg, fill=(244, 249, 255, 250))

    # Bottom bar
    bot_h = int(round(78 * sf))
    bot_box = (pad_x, H - pad_y - bot_h, W - pad_x, H - pad_y)
    _draw_frosted_pill(dr, bot_box, radius=int(round(16 * sf)), fill=(10, 14, 22, 188), outline=(255, 255, 255, 40), width=2)

    cleared_v = int(hud_frame.get("cleared_vehicles", 0))
    total_v = int(hud_frame.get("total_vehicles", 0))
    ns_pct = 100.0 * float(hud_frame.get("live_nonstop_rate", 1.0))
    spd_mps = float(hud_frame.get("live_mean_speed_mps", 0.0))
    ep_delay = float(hud_frame.get("episode_mean_delay_s", 0.0))
    has_peds = bool(hud_frame.get("has_pedestrians", False))

    stat_items: list[tuple[str, str, tuple[int, int, int, int]]] = [
        ("CLEARED", f"{cleared_v:2d}/{total_v}", (246, 250, 255, 250)),
        ("LIVE NONSTOP", f"{ns_pct:4.0f}%", (72, 232, 178, 250) if ns_pct >= 75.0 else (250, 194, 84, 250)),
        ("LIVE SPEED", f"{spd_mps:4.1f} m/s", (130, 220, 255, 250)),
        ("EP DELAY", f"{ep_delay:4.1f}s", (246, 250, 255, 250)),
    ]
    if has_peds:
        stat_items.append(("LIVE PED WAIT", f"{float(hud_frame.get('live_ped_mean_wait_s', 0.0)):4.2f}s", (255, 168, 96, 250)))
        stat_items.append(("PEDS", f"{int(hud_frame.get('ped_cleared', 0)):2d}/{int(hud_frame.get('ped_total', 0))}", (255, 198, 146, 250)))

    cur_x = bot_box[0] + int(round(26 * sf))
    gap_stat = int(round(34 * sf)) if has_peds else int(round(48 * sf))
    for idx_s, (lbl, val, val_col) in enumerate(stat_items):
        if idx_s > 0:
            div_x = cur_x - gap_stat // 2
            dr.line([(div_x, bot_box[1] + int(round(16 * sf))), (div_x, bot_box[3] - int(round(16 * sf)))], fill=(255, 255, 255, 36), width=2)
        dr.text((cur_x, bot_box[1] + int(round(12 * sf))), lbl, font=f_stat_lbl, fill=(154, 172, 198, 230))
        dr.text((cur_x, bot_box[1] + int(round(36 * sf))), val, font=f_stat_val, fill=val_col)
        lw_s, _ = _text_size(dr, lbl, f_stat_lbl)
        vw_s, _ = _text_size(dr, val, f_stat_val)
        cur_x += max(lw_s, vw_s) + gap_stat

    rx_end = bot_box[2] - int(round(22 * sf))
    if trace_sha256:
        sha_txt = f"sha {trace_sha256[:8]}"
        sw_t, sh_t = _text_size(dr, sha_txt, f_tiny)
        dr.text((rx_end - sw_t, bot_box[3] - sh_t - int(round(10 * sf))), sha_txt, font=f_tiny, fill=(216, 230, 248, 245))
        if show_dbn_legend:
            leg_y = bot_box[1] + int(round(11 * sf))
            leg_items = (
                ((255, 108, 42, 245), "Ped Yield"),
                ((16, 212, 255, 245), "DBN Conflict"),
            ) if has_peds else (((16, 212, 255, 245), "DBN Conflict Arc"),)
            lx_cur = rx_end
            dot_r = int(round(6 * sf))
            for dot_col, ltxt in leg_items:
                ltw, lth = _text_size(dr, ltxt, f_tiny)
                lx_cur -= ltw
                dr.text((lx_cur, leg_y), ltxt, font=f_tiny, fill=(208, 222, 240, 232))
                lx_cur -= int(round(18 * sf))
                cy_d = leg_y + lth // 2 + int(round(2 * sf))
                dr.ellipse((lx_cur - dot_r, cy_d - dot_r, lx_cur + dot_r, cy_d + dot_r), fill=dot_col)
                lx_cur -= int(round(22 * sf))
    elif show_dbn_legend:
        ltxt = "DBN Conflict Arc"
        ltw, lth = _text_size(dr, ltxt, f_tiny)
        dr.text((rx_end - ltw, bot_box[1] + (bot_h - lth) // 2), ltxt, font=f_tiny, fill=(130, 224, 255, 232))

    ov_1x = ov.resize((w, h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(canvas, ov_1x).convert("RGB")


def overlay_single_view_hud_sequence(
    in_frames_dir: Path,
    out_frames_dir: Path,
    hud_timeline: Mapping[str, Any],
    *,
    policy_label: str = "Lightless Neural-DBN Weaving",
    scenario_label: str = "Unseen 3x3 Asymmetric",
    show_dbn_legend: bool = False,
) -> list[Path]:
    """Composite trace-grounded live telemetry HUD onto every PNG frame in `in_frames_dir`."""
    in_files = sorted(in_frames_dir.glob("frame_*.png"))
    hud_frames = list(hud_timeline.get("frames") or ())
    if not in_files or len(in_files) != len(hud_frames):
        raise RuntimeError(
            f"HUD frame count mismatch: pngs={len(in_files)} ({in_frames_dir}) vs hud_frames={len(hud_frames)}."
        )
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    sha_val = str(hud_timeline.get("trace_sha256", ""))
    written: list[Path] = []
    for idx, (src_p, h_fr) in enumerate(zip(in_files, hud_frames, strict=True), start=1):
        with Image.open(src_p) as im:
            comp = overlay_single_view_hud_image(
                im,
                h_fr,
                policy_label=policy_label,
                scenario_label=scenario_label,
                trace_sha256=sha_val,
                show_dbn_legend=show_dbn_legend,
            )
            dst = out_frames_dir / f"frame_{idx:04d}.png"
            comp.save(dst, format="PNG", compress_level=2)
            written.append(dst)
    return written


def compose_split_screen_image(
    left_img: Image.Image,
    right_img: Image.Image,
    *,
    left_label: str = "Municipal Signals + Human Flow",
    right_label: str = "Lightless Neural-DBN Weaving",
    subtitle_left: str | None = None,
    subtitle_right: str | None = None,
    hud_left: Mapping[str, Any] | None = None,
    hud_right: Mapping[str, Any] | None = None,
    left_trace_sha256: str = "",
    right_trace_sha256: str = "",
) -> Image.Image:
    """Join synchronized Left & Right twin frames with center divider & dark-glass HUD."""
    left_rgb = left_img.convert("RGB")
    right_rgb = right_img.convert("RGB")
    half_w, full_h = left_rgb.size
    if right_rgb.size != (half_w, full_h):
        right_rgb = right_rgb.resize((half_w, full_h), Image.Resampling.LANCZOS)

    full_w = 2 * half_w
    canvas = Image.new("RGBA", (full_w, full_h), (0, 0, 0, 255))
    canvas.paste(left_rgb, (0, 0))
    canvas.paste(right_rgb, (half_w, 0))

    overlay_2x = Image.new("RGBA", (full_w * 2, full_h * 2), (0, 0, 0, 0))
    draw_2x = ImageDraw.Draw(overlay_2x)

    seam_x = half_w * 2
    draw_2x.rectangle([seam_x - 4, 0, seam_x + 3, full_h * 2], fill=(10, 14, 22, 110))
    draw_2x.rectangle([seam_x - 2, 0, seam_x + 1, full_h * 2], fill=(246, 249, 255, 228))

    sf = full_h / 720.0
    font_main = _load_clean_font(max(20, int(round(30 * sf))), bold=True)
    font_sub = _load_clean_font(max(15, int(round(19 * sf))), mono=True)
    font_clk = _load_clean_font(max(20, int(round(28 * sf))), mono=True)
    font_badge = _load_clean_font(max(15, int(round(19 * sf))), bold=True)
    font_tiny = _load_clean_font(max(14, int(round(16 * sf))), mono=True)

    pad_x = int(round(20 * sf))
    pad_y = int(round(20 * sf))
    card_h = int(round(92 * sf))
    center_gap = int(round(112 * sf)) if (hud_left is not None and hud_right is not None) else int(round(20 * sf))

    panel_specs = (
        (pad_x, seam_x - center_gap, left_label, subtitle_left, hud_left, (250, 128, 56, 248), left_trace_sha256),
        (seam_x + center_gap, full_w * 2 - pad_x, right_label, subtitle_right, hud_right, (18, 218, 246, 248), right_trace_sha256),
    )

    for x0, x1, main_txt, sub_txt, hud_fr, acc_col, sha_s in panel_specs:
        _draw_frosted_pill(
            draw_2x, (x0, pad_y, x1, pad_y + card_h),
            radius=int(round(16 * sf)), fill=(10, 14, 22, 196), outline=(255, 255, 255, 44), width=2,
        )
        draw_2x.rounded_rectangle(
            (x0 + int(round(14 * sf)), pad_y + int(round(16 * sf)), x0 + int(round(20 * sf)), pad_y + card_h - int(round(16 * sf))),
            radius=3, fill=acc_col,
        )
        tx = x0 + int(round(32 * sf))
        draw_2x.text((tx, pad_y + int(round(14 * sf))), main_txt, font=font_main, fill=(248, 250, 255, 250))

        if hud_fr is not None:
            live_line = (
                f"Cleared {int(hud_fr.get('cleared_vehicles', 0)):2d}/{int(hud_fr.get('total_vehicles', 0))} · "
                f"Live Nonstop {100.0 * float(hud_fr.get('live_nonstop_rate', 1.0)):3.0f}% · "
                f"{float(hud_fr.get('live_mean_speed_mps', 0.0)):4.1f} m/s · "
                f"Ep Delay {float(hud_fr.get('episode_mean_delay_s', 0.0)):.1f}s"
            )
            draw_2x.text((tx, pad_y + int(round(56 * sf))), live_line, font=font_sub, fill=(216, 230, 248, 242))

            nc = int(hud_fr.get("live_total_collisions", 0))
            c_txt = "0 Cols" if nc == 0 else f"{nc} Cols"
            c_bg = (16, 148, 86, 225) if nc == 0 else (206, 36, 44, 238)
            cw_c, ch_c = _text_size(draw_2x, c_txt, font_badge)
            bp_x, bp_y = int(round(12 * sf)), int(round(6 * sf))
            cb_x1 = x1 - int(round(14 * sf))
            cb_x0 = cb_x1 - cw_c - 2 * bp_x
            cb_y0 = pad_y + int(round(14 * sf))
            draw_2x.rounded_rectangle((cb_x0, cb_y0, cb_x1, cb_y0 + ch_c + 2 * bp_y), radius=int(round(9 * sf)), fill=c_bg)
            draw_2x.text((cb_x0 + bp_x, cb_y0 + bp_y - int(round(2 * sf))), c_txt, font=font_badge, fill=(252, 255, 253, 255))
        elif sub_txt:
            draw_2x.text((tx, pad_y + int(round(56 * sf))), sub_txt, font=font_sub, fill=(216, 230, 248, 238))

        if sha_s:
            sh_txt = f"trace {sha_s[:8]}"
            sw, sh = _text_size(draw_2x, sh_txt, font_tiny)
            bx_sh = x0 + int(round(14 * sf))
            by_sh = full_h * 2 - pad_y - sh - int(round(14 * sf))
            _draw_frosted_pill(
                draw_2x,
                (bx_sh - int(round(10 * sf)), by_sh - int(round(6 * sf)), bx_sh + sw + int(round(10 * sf)), by_sh + sh + int(round(8 * sf))),
                radius=int(round(8 * sf)), fill=(10, 14, 22, 200), outline=(255, 255, 255, 64), width=1,
            )
            draw_2x.text((bx_sh, by_sh), sh_txt, font=font_tiny, fill=(220, 234, 250, 245))

    if hud_left is not None and hud_right is not None:
        t_sync = float(hud_right.get("t_s", hud_left.get("t_s", 0.0)))
        clk_txt = f"t = {t_sync:5.1f}s"
        tw_c, th_c = _text_size(draw_2x, clk_txt, font_clk)
        cp_x = int(round(18 * sf))
        cy0, cy1 = pad_y + int(round(14 * sf)), pad_y + card_h - int(round(14 * sf))
        _draw_frosted_pill(
            draw_2x, (seam_x - tw_c // 2 - cp_x, cy0, seam_x + tw_c // 2 + cp_x, cy1),
            radius=int(round(14 * sf)), fill=(14, 20, 32, 232), outline=(110, 226, 255, 130), width=2,
        )
        draw_2x.text((seam_x - tw_c // 2, cy0 + (cy1 - cy0 - th_c) // 2 - int(round(2 * sf))), clk_txt, font=font_clk, fill=(246, 252, 255, 255))

    overlay_1x = overlay_2x.resize((full_w, full_h), Image.Resampling.LANCZOS)
    return Image.alpha_composite(canvas, overlay_1x).convert("RGB")


def compose_split_screen_sequence(
    left_frames_dir: Path,
    right_frames_dir: Path,
    out_frames_dir: Path,
    *,
    left_label: str = "Municipal Signals + Human Flow",
    right_label: str = "Lightless Neural-DBN Weaving",
    subtitle_left: str | None = None,
    subtitle_right: str | None = None,
    left_hud_timeline: Mapping[str, Any] | None = None,
    right_hud_timeline: Mapping[str, Any] | None = None,
) -> list[Path]:
    """Composite synchronized Left & Right PNG sequences into full-width split-screen PNGs."""
    left_files = sorted(left_frames_dir.glob("frame_*.png"))
    right_files = sorted(right_frames_dir.glob("frame_*.png"))
    if not left_files or len(left_files) != len(right_files):
        raise RuntimeError(
            f"Split-screen frame mismatch: left={len(left_files)} ({left_frames_dir}) vs "
            f"right={len(right_files)} ({right_frames_dir})."
        )
    l_huds = list(left_hud_timeline.get("frames") or ()) if left_hud_timeline is not None else None
    r_huds = list(right_hud_timeline.get("frames") or ()) if right_hud_timeline is not None else None
    if l_huds is not None and len(l_huds) != len(left_files):
        raise RuntimeError(f"Left HUD timeline length mismatch: {len(l_huds)} vs {len(left_files)} frames.")
    if r_huds is not None and len(r_huds) != len(right_files):
        raise RuntimeError(f"Right HUD timeline length mismatch: {len(r_huds)} vs {len(right_files)} frames.")

    l_sha = str(left_hud_timeline.get("trace_sha256", "")) if left_hud_timeline is not None else ""
    r_sha = str(right_hud_timeline.get("trace_sha256", "")) if right_hud_timeline is not None else ""

    out_frames_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for idx, (lf, rf) in enumerate(zip(left_files, right_files, strict=True), start=1):
        with Image.open(lf) as l_im, Image.open(rf) as r_im:
            comp = compose_split_screen_image(
                l_im,
                r_im,
                left_label=left_label,
                right_label=right_label,
                subtitle_left=subtitle_left,
                subtitle_right=subtitle_right,
                hud_left=l_huds[idx - 1] if l_huds is not None else None,
                hud_right=r_huds[idx - 1] if r_huds is not None else None,
                left_trace_sha256=l_sha,
                right_trace_sha256=r_sha,
            )
            dst = out_frames_dir / f"frame_{idx:04d}.png"
            comp.save(dst, format="PNG", compress_level=2)
            written.append(dst)
    return written


__all__ = [
    "compose_split_screen_image",
    "compose_split_screen_sequence",
    "compute_live_trace_hud_timeline",
    "overlay_single_view_hud_image",
    "overlay_single_view_hud_sequence",
]
