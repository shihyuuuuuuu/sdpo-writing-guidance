"""Automatic per-run report (Markdown + PNG) and master summary (Markdown + CSV) generator.

Works for both Phase 1 (`eval_online_sdpo.py`) and Phase 2 (`train_phase2_simulator.py`)
runs, whether launched manually or by an agent.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _get_git_info(repo_root: Path) -> Dict[str, Any]:
    """Return short commit hash, branch name, and dirty flag if inside a git repo."""
    info: Dict[str, Any] = {"git_commit": "", "git_branch": "", "git_dirty": None}
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info["git_branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info["git_dirty"] = bool(status)
    except Exception:
        pass
    return info


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "-"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return rows


def record_run_start(eval_dir: str | Path, repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Record run start timestamp and git provenance in ``summary.json`` under ``_run``."""
    eval_path = Path(eval_dir)
    root = repo_root or Path(__file__).resolve().parents[2]
    meta = {
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "started_ts": time.time(),
        "status": "running",
        **_get_git_info(root),
    }
    summary_path = eval_path / "summary.json"
    summary = _load_json(summary_path) or {}
    summary["_run"] = meta
    eval_path.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return meta


def record_run_end(
    eval_dir: str | Path,
    status: str = "completed",
    error: Optional[str] = None,
    generate_summary: bool = True,
) -> None:
    """Update ``_run`` metadata with end time/duration, then build report + master summary."""
    eval_path = Path(eval_dir)
    summary_path = eval_path / "summary.json"
    summary = _load_json(summary_path)
    if summary is not None:
        run_meta = summary.get("_run", {})
        now_ts = time.time()
        started_ts = run_meta.get("started_ts")
        run_meta["finished_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if isinstance(started_ts, (int, float)):
            run_meta["duration_s"] = round(max(0.0, now_ts - started_ts), 1)
        run_meta["status"] = status
        if error:
            run_meta["error"] = error
        summary["_run"] = run_meta
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    try:
        generate_run_report(eval_path)
    except Exception as exc:
        print(f"[REPORT] Warning: failed to generate report for {eval_path}: {exc}", flush=True)

    if generate_summary:
        try:
            generate_master_summary(eval_path.parent)
        except Exception as exc:
            print(f"[REPORT] Warning: failed to update master summary: {exc}", flush=True)


def _extract_author(cfg: Dict[str, Any]) -> str:
    for key in ("train_jsonl", "val_file", "val_jsonl", "data_dir"):
        val = str(cfg.get(key, "") or "")
        if not val:
            continue
        parts = Path(val).parts
        if "data" in parts:
            idx = parts.index("data")
            if idx + 1 < len(parts):
                return parts[idx + 1]
    return "-"


def _short_model(model: str) -> str:
    if not model:
        return "-"
    return model.split("/")[-1]


def _winrate_inc_ties(row: Dict[str, Any]) -> float:
    if "winrate_a_including_ties" in row:
        return float(row["winrate_a_including_ties"])
    wa = float(row.get("wins_a", 0))
    wb = float(row.get("wins_b", 0))
    ties = float(row.get("ties", 0))
    total = wa + wb + ties
    return 100.0 * (wa + 0.5 * ties) / total if total else 0.0


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(num) or math.isinf(num) else num


def _fmt_float(value: Any, fmt: str = ".1f", default: str = "-") -> str:
    num = _safe_float(value)
    return format(num, fmt) if num is not None else default


def _phase1_selection_key(row: Dict[str, Any]) -> Tuple[float, float]:
    """Match Evaluator._save_best_checkpoint(): rank by ``(wins_a - wins_b) / n``."""
    wa = float(row.get("wins_a", 0))
    wb = float(row.get("wins_b", 0))
    ties = float(row.get("ties", 0))
    n = float(row.get("n", wa + wb + ties))
    score = (wa - wb) / n if n > 0 else -2.0
    wr = _safe_float(row.get("winrate_a"))
    return (score, wr if wr is not None else -1.0)


def _estimate_duration_s(
    run_meta: Dict[str, Any],
    train_rows: List[Dict[str, Any]],
    eval_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
) -> Optional[float]:
    if isinstance(run_meta.get("duration_s"), (int, float)):
        return float(run_meta["duration_s"])
    total = 0.0
    found = False
    for r in train_rows:
        for k in ("gen_time_s", "train_time_s", "score_time_s", "upd_time_s"):
            if isinstance(r.get(k), (int, float)):
                total += float(r[k])
                found = True
    for r in eval_rows + test_rows:
        for k in ("eval_gen_time_s", "judge_time_s", "eval_time_s"):
            if isinstance(r.get(k), (int, float)):
                total += float(r[k])
                found = True
    return round(total, 1) if found else None


def _detect_phase(summary: Dict[str, Any], eval_rows: List[Dict[str, Any]]) -> str:
    if "args" in summary and isinstance(summary["args"], dict):
        if "phase1_adapter" in summary["args"] or "update_mode" in summary["args"]:
            return "phase2"
    if eval_rows and "val_r_mean" in eval_rows[0]:
        return "phase2"
    return "phase1"


def _parse_run(run_dir: Path) -> Optional[Dict[str, Any]]:
    summary = _load_json(run_dir / "summary.json")
    eval_rows = _load_jsonl(run_dir / "eval_metrics.jsonl")
    train_rows = _load_jsonl(run_dir / "train_steps.jsonl")
    test_rows = _load_jsonl(run_dir / "test" / "eval_metrics.jsonl")

    if summary is None and not eval_rows and not train_rows:
        return None
    summary = summary or {}
    phase = _detect_phase(summary, eval_rows)
    cfg = summary["args"] if (phase == "phase2" and isinstance(summary.get("args"), dict)) else summary
    run_meta = summary.get("_run", {}) if isinstance(summary.get("_run"), dict) else {}

    # Date from _run.started_at or file mtime
    date_str = run_meta.get("started_at", "")
    if not date_str:
        ref_file = run_dir / "summary.json"
        if not ref_file.is_file():
            ref_file = run_dir
        date_str = datetime.fromtimestamp(ref_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    else:
        date_str = date_str[:16]

    steps_done = len(train_rows)
    if train_rows and "step" in train_rows[-1]:
        steps_done = int(train_rows[-1]["step"])
    elif eval_rows and "step" in eval_rows[-1]:
        steps_done = int(eval_rows[-1]["step"])

    status = run_meta.get("status")
    if not status:
        status = "completed" if eval_rows else ("no_eval" if steps_done > 0 else "empty")

    duration_s = _estimate_duration_s(run_meta, train_rows, eval_rows, test_rows)

    info: Dict[str, Any] = {
        "run_id": run_dir.name,
        "run_dir": run_dir,
        "phase": phase,
        "date": date_str,
        "status": status,
        "duration_s": duration_s,
        "duration_str": format_duration(duration_s),
        "git_commit": run_meta.get("git_commit", ""),
        "git_dirty": run_meta.get("git_dirty"),
        "cfg": cfg,
        "summary": summary,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "test_rows": test_rows,
        "steps_done": steps_done,
        "model": _short_model(str(cfg.get("model", ""))),
        "author": _extract_author(cfg),
    }

    if phase == "phase1":
        best_row = max(eval_rows, key=_phase1_selection_key) if eval_rows else None
        info["best_eval"] = best_row
        info["test_eval"] = test_rows[-1] if test_rows else None
        info["gold_ceiling_val"] = _load_json(run_dir / "gold_ceiling_metrics.json")
        info["gold_ceiling_test"] = _load_json(run_dir / "test" / "gold_ceiling_metrics.json")
    else:
        best_row = (
            max(eval_rows, key=lambda r: _safe_float(r.get("val_r_mean")) or -1e9)
            if eval_rows
            else None
        )
        info["best_eval"] = best_row
        info["closed_loop"] = _load_json(run_dir / "closed_loop_eval.json")

    return info


def _plot_phase1_chart(eval_rows: List[Dict[str, Any]], out_path: Path, run_id: str) -> bool:
    if not eval_rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    steps = [int(r["step"]) for r in eval_rows]
    wr = [float(r.get("winrate_a", 0.0)) for r in eval_rows]
    wr_tie = [_winrate_inc_ties(r) for r in eval_rows]
    has_nll = any("gold_nll_delta" in r for r in eval_rows)

    nrows = 2 if has_nll else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(8.5, 4.2 * nrows), sharex=True)
    if nrows == 1:
        axes = [axes]

    ax0 = axes[0]
    ax0.plot(steps, wr, marker="o", linewidth=2, label="Win Rate (excl. ties)")
    ax0.plot(steps, wr_tie, marker="s", linewidth=2, linestyle="--", label="Win Rate (incl. ties)")
    ax0.axhline(50.0, color="gray", linestyle=":", linewidth=1)
    for x, y in zip(steps, wr):
        ax0.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax0.set_ylabel("Win Rate (%)")
    ax0.set_title(f"{run_id} — Evaluation Metrics")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best")

    if has_nll:
        ax1 = axes[1]
        nll_steps = [int(r["step"]) for r in eval_rows if "gold_nll_delta" in r]
        nll_deltas = [float(r["gold_nll_delta"]) for r in eval_rows if "gold_nll_delta" in r]
        ax1.plot(nll_steps, nll_deltas, marker="^", color="#2ca02c", linewidth=2, label="gold_nll Δ (higher = better)")
        ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1)
        ax1.set_ylabel("gold_nll Δ")
        ax1.set_xlabel("Training Step")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best")
    else:
        ax0.set_xlabel("Training Step")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _plot_phase2_chart(eval_rows: List[Dict[str, Any]], out_path: Path, run_id: str) -> bool:
    if not eval_rows:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    steps = [int(r["step"]) for r in eval_rows]
    r_mean = [float(r.get("val_r_mean", 0.0)) for r in eval_rows]
    pos_rate = [float(r.get("val_pos_rate", 0.0)) for r in eval_rows]

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
    ax0.plot(steps, r_mean, marker="o", linewidth=2, color="#1f77b4", label="val_r_mean")
    ax0.axhline(0.0, color="gray", linestyle=":", linewidth=1)
    ax0.set_ylabel("val_r_mean")
    ax0.set_title(f"{run_id} — Phase 2 Simulator Eval")
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="best")

    ax1.plot(steps, pos_rate, marker="s", linewidth=2, color="#ff7f0e", label="val_pos_rate (%)")
    ax1.set_ylabel("Positive Rate (%)")
    ax1.set_xlabel("Training Step")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def generate_run_report(run_dir: str | Path) -> Optional[Path]:
    """Generate ``report.md`` and ``eval_metrics.png`` inside ``run_dir``."""
    run_path = Path(run_dir)
    info = _parse_run(run_path)
    if info is None:
        return None

    chart_path = run_path / "eval_metrics.png"
    has_chart = False
    if info["eval_rows"]:
        if info["phase"] == "phase1":
            has_chart = _plot_phase1_chart(info["eval_rows"], chart_path, info["run_id"])
        else:
            has_chart = _plot_phase2_chart(info["eval_rows"], chart_path, info["run_id"])

    cfg = info["cfg"]
    lines: List[str] = [
        f"# Experiment Report: `{info['run_id']}`",
        "",
        f"- **Phase**: `{info['phase']}`",
        f"- **Date**: {info['date']}",
        f"- **Status**: `{info['status']}`",
        f"- **Duration**: {info['duration_str']}",
        f"- **Steps Completed**: {info['steps_done']}",
    ]
    if info["git_commit"]:
        dirty_tag = " (dirty)" if info["git_dirty"] else ""
        lines.append(f"- **Git Commit**: `{info['git_commit']}`{dirty_tag}")

    # Key Results
    lines.extend(["", "## 1. Key Results", ""])
    if info["phase"] == "phase1":
        best = info["best_eval"]
        if best:
            wr_s = _fmt_float(best.get("winrate_a"), ".1f")
            se_s = _fmt_float(best.get("se"), ".1f")
            wr_tie = _winrate_inc_ties(best)
            nll_s = f"{best['gold_nll_delta']:+.4f}" if "gold_nll_delta" in best else "-"
            lines.append(
                f"- **Best Dev (Step {best['step']})**: "
                f"`winrate_a = {wr_s}% ± {se_s}%` | "
                f"`wr_inc_tie = {wr_tie:.1f}%` | "
                f"`W/L/T = {best['wins_a']}/{best['wins_b']}/{best['ties']}` | "
                f"`gold_nll Δ = {nll_s}`"
            )
        else:
            lines.append("- *No evaluation metrics recorded yet.*")

        test_ev = info.get("test_eval")
        if test_ev:
            twr_s = _fmt_float(test_ev.get("winrate_a"), ".1f")
            tse_s = _fmt_float(test_ev.get("se"), ".1f")
            twr_tie = _winrate_inc_ties(test_ev)
            tnll_s = f"{test_ev['gold_nll_delta']:+.4f}" if "gold_nll_delta" in test_ev else "-"
            lines.append(
                f"- **Held-out Test (Step {test_ev['step']})**: "
                f"`winrate_a = {twr_s}% ± {tse_s}%` | "
                f"`wr_inc_tie = {twr_tie:.1f}%` | "
                f"`W/L/T = {test_ev['wins_a']}/{test_ev['wins_b']}/{test_ev['ties']}` | "
                f"`gold_nll Δ = {tnll_s}`"
            )

        for label, gc in (
            ("Gold Ceiling (Val)", info.get("gold_ceiling_val")),
            ("Gold Ceiling (Test)", info.get("gold_ceiling_test")),
        ):
            if gc:
                lines.append(
                    f"- **{label}**: "
                    f"`winrate_a = {_fmt_float(gc.get('winrate_a'), '.1f')}% ± {_fmt_float(gc.get('se'), '.1f')}%` | "
                    f"`wr_inc_tie = {_winrate_inc_ties(gc):.1f}%` | "
                    f"`W/L/T = {gc.get('wins_a', '-')}/{gc.get('wins_b', '-')}/{gc.get('ties', '-')}`"
                )
    else:
        best = info["best_eval"]
        if best:
            lines.append(
                f"- **Best Val (Step {best['step']})**: "
                f"`val_r_mean = {best['val_r_mean']:+.5f}` | "
                f"`val_pos_rate = {best['val_pos_rate']:.1f}%` | "
                f"`avg_critique_chars = {best.get('avg_critique_chars', '-')}`"
            )
        else:
            lines.append("- *No evaluation metrics recorded yet.*")

        closed_loop = info.get("closed_loop")
        if closed_loop and isinstance(closed_loop.get("matches"), list):
            for match in closed_loop["matches"]:
                lines.append(
                    f"- **Closed-Loop ({match.get('name', 'Match')})**: "
                    f"`winrate_a = {_fmt_float(match.get('winrate_a'), '.2f')}%` | "
                    f"`wr_inc_tie = {_fmt_float(match.get('winrate_a_including_ties'), '.2f')}%` | "
                    f"`W/L/T = {match.get('wins_a', '-')}/{match.get('wins_b', '-')}/{match.get('ties', '-')}`"
                )

    if has_chart:
        lines.extend(["", "![Eval Metrics](./eval_metrics.png)"])

    # Parameters Table
    lines.extend(["", "## 2. Parameters", "", "| Parameter | Value |", "| :--- | :--- |"])
    if info["phase"] == "phase1":
        param_keys = [
            "model", "judge_model", "judge_api_provider", "judge_author_context_tokens",
            "loss_mode", "jsd_beta", "teacher_mode", "teacher_exemplar_tokens",
            "use_author_rule", "lr", "scheduler_type", "max_decay_steps", "min_lr_ratio",
            "warmup_steps", "batch_size", "train_n", "eval_n", "eval_every", "temperature",
            "max_input_tokens", "max_new_tokens", "seed", "lora_r", "context_n", "train_jsonl",
        ]
    else:
        param_keys = [
            "model", "update_mode", "phase1_adapter", "init_adapter", "kl_ref_adapter",
            "use_author_rule", "train_source", "lr", "warmup_steps", "jsd_beta", "kl_coef",
            "min_best_reward", "num_candidates", "batch_size", "train_n", "eval_n",
            "eval_every", "student_temp", "contrast_temp", "eval_temp", "max_new_tokens", "seed",
        ]
    for k in param_keys:
        if k in cfg and cfg[k] not in ("", None):
            lines.append(f"| `{k}` | `{cfg[k]}` |")

    # Eval Metrics Table
    if info["eval_rows"]:
        lines.extend(["", "## 3. Evaluation Curve", ""])
        if info["phase"] == "phase1":
            best_step = info["best_eval"]["step"] if info["best_eval"] else None
            lines.append("| Step | Interactions | Win Rate (%) | WR incl. Ties (%) | W / L / T | gold_nll Δ | Avg Tokens |")
            lines.append("| :-: | :-: | :-: | :-: | :-: | :-: | :-: |")
            for r in info["eval_rows"]:
                step = r["step"]
                wr_s = _fmt_float(r.get("winrate_a"), ".1f")
                wr_tie = _winrate_inc_ties(r)
                nll_d = f"{r['gold_nll_delta']:+.4f}" if "gold_nll_delta" in r else "-"
                tok = f"{r['current_avg_tokens']:.1f}" if "current_avg_tokens" in r else "-"
                wlt = f"{r['wins_a']}/{r['wins_b']}/{r['ties']}"
                if step == best_step:
                    lines.append(
                        f"| **{step}** | **{r.get('interactions_seen', '-')}** | "
                        f"**{wr_s}** | **{wr_tie:.1f}** | **{wlt}** | **{nll_d}** | **{tok}** |"
                    )
                else:
                    lines.append(
                        f"| {step} | {r.get('interactions_seen', '-')} | "
                        f"{wr_s} | {wr_tie:.1f} | {wlt} | {nll_d} | {tok} |"
                    )
        else:
            best_step = info["best_eval"]["step"] if info["best_eval"] else None
            lines.append("| Step | val_r_mean | val_pos_rate (%) | pos_count / n | avg_critique_chars | eval_time_s |")
            lines.append("| :-: | :-: | :-: | :-: | :-: | :-: |")
            for r in info["eval_rows"]:
                step = r["step"]
                b = "**" if step == best_step else ""
                lines.append(
                    f"| {b}{step}{b} | {b}{r['val_r_mean']:+.5f}{b} | "
                    f"{b}{r['val_pos_rate']:.1f}{b} | {r.get('val_pos_count', '-')}/{r.get('n', '-')} | "
                    f"{r.get('avg_critique_chars', '-')} | {r.get('eval_time_s', '-')} |"
                )

    report_path = run_path / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def generate_master_summary(eval_root: str | Path) -> Tuple[Path, Path]:
    """Scan all runs under ``eval_root`` and write ``SUMMARY.md`` and ``summary.csv``."""
    root = Path(eval_root)
    runs: List[Dict[str, Any]] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name.startswith("_"):
            continue
        parsed = _parse_run(child)
        if parsed is not None:
            runs.append(parsed)

    # Newest first
    runs.sort(key=lambda r: r["date"], reverse=True)

    p1_runs = [r for r in runs if r["phase"] == "phase1" and r["eval_rows"]]
    p2_runs = [r for r in runs if r["phase"] == "phase2" and r["eval_rows"]]
    incomplete_runs = [r for r in runs if not r["eval_rows"]]

    md_lines: List[str] = [
        "# Experiments Master Summary",
        "",
        f"*Auto-generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} — "
        f"Phase 1: {len(p1_runs)} runs | Phase 2: {len(p2_runs)} runs | No-eval/Incomplete: {len(incomplete_runs)} runs*",
        "",
        "---",
        "",
        "## Phase 1 Runs (Style-Aligned Story Continuation)",
        "",
    ]

    if p1_runs:
        md_lines.append(
            "| Run ID | Date | Duration | Model | Author | Loss | Teacher | LR | Sched / Steps | Warmup | Seed | Batch | Best Step | Best WR (%) | Best WR+Tie (%) | gold_nll Δ | Test WR (%) |"
        )
        md_lines.append(
            "| :--- | :--- | :-: | :--- | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"
        )
        for r in p1_runs:
            cfg = r["cfg"]
            best = r["best_eval"]
            test_ev = r.get("test_eval")
            sched = f"{cfg.get('scheduler_type', '-')}/{cfg.get('max_decay_steps', '-')}"
            wr_s = f"**{_fmt_float(best.get('winrate_a'), '.1f')}**" if best else "-"
            wrt_s = f"{_winrate_inc_ties(best):.1f}" if best else "-"
            nll_s = f"{best['gold_nll_delta']:+.4f}" if (best and "gold_nll_delta" in best) else "-"
            test_s = _fmt_float(test_ev.get("winrate_a"), ".1f") if test_ev else "-"
            link = f"[`{r['run_id']}`](./{r['run_id']}/report.md)"
            md_lines.append(
                f"| {link} | {r['date']} | {r['duration_str']} | {r['model']} | {r['author']} | "
                f"{cfg.get('loss_mode', '-')} | {cfg.get('teacher_mode', '-')} | {cfg.get('lr', '-')} | "
                f"{sched} | {cfg.get('warmup_steps', '-')} | {cfg.get('seed', '-')} | "
                f"{cfg.get('batch_size', '-')} | {best['step'] if best else '-'} | "
                f"{wr_s} | {wrt_s} | {nll_s} | {test_s} |"
            )
    else:
        md_lines.append("*No Phase 1 runs with evaluation metrics found.*")

    md_lines.extend(["", "## Phase 2 Runs (User Simulator)", ""])
    if p2_runs:
        md_lines.append(
            "| Run ID | Date | Duration | Mode | LR | Batch | Cand | Steps | Best Step | Best val_r_mean | Best pos_rate (%) |"
        )
        md_lines.append(
            "| :--- | :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"
        )
        for r in p2_runs:
            cfg = r["cfg"]
            best = r["best_eval"]
            link = f"[`{r['run_id']}`](./{r['run_id']}/report.md)"
            md_lines.append(
                f"| {link} | {r['date']} | {r['duration_str']} | {cfg.get('update_mode', '-')} | "
                f"{cfg.get('lr', '-')} | {cfg.get('batch_size', '-')} | {cfg.get('num_candidates', '-')} | "
                f"{r['steps_done']} | {best['step'] if best else '-'} | "
                f"{best['val_r_mean']:+.5f} | {best['val_pos_rate']:.1f} |"
            )
    else:
        md_lines.append("*No Phase 2 runs with evaluation metrics found.*")

    if incomplete_runs:
        md_lines.extend([
            "",
            "<details>",
            f"<summary>No-eval / Incomplete / Debug Runs ({len(incomplete_runs)})</summary>",
            "",
            "| Run ID | Phase | Date | Duration | Steps | Status |",
            "| :--- | :-: | :--- | :-: | :-: | :-: |",
        ])
        for r in incomplete_runs:
            link = f"[`{r['run_id']}`](./{r['run_id']}/report.md)"
            md_lines.append(
                f"| {link} | {r['phase']} | {r['date']} | {r['duration_str']} | {r['steps_done']} | {r['status']} |"
            )
        md_lines.extend(["", "</details>"])

    summary_md = root / "SUMMARY.md"
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Write Excel/Sheets-friendly CSV
    csv_path = root / "summary.csv"
    fieldnames = [
        "run_id", "phase", "date", "status", "duration", "duration_s", "git_commit",
        "model", "author", "context_n", "loss_or_mode", "teacher_mode", "lr",
        "decay_steps", "scheduler", "min_lr", "warmup", "seed", "batch", "eval_n",
        "eval_every", "steps_done", "best_step", "best_wr", "best_wr_inc_tie",
        "best_gold_nll_delta", "test_wr", "test_wr_inc_tie", "best_val_r_mean",
        "best_val_pos_rate", "wr_series", "wr_inc_tie_series", "report_path",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in runs:
            cfg = r["cfg"]
            best = r["best_eval"]
            test_ev = r.get("test_eval") if r["phase"] == "phase1" else None
            wr_series = (
                " | ".join(f"s{x['step']}:{_fmt_float(x.get('winrate_a'), '.1f')}" for x in r["eval_rows"])
                if r["phase"] == "phase1"
                else ""
            )
            wrt_series = (
                " | ".join(f"s{x['step']}:{_winrate_inc_ties(x):.1f}" for x in r["eval_rows"])
                if r["phase"] == "phase1"
                else ""
            )
            writer.writerow({
                "run_id": r["run_id"],
                "phase": r["phase"],
                "date": r["date"],
                "status": r["status"],
                "duration": r["duration_str"],
                "duration_s": r["duration_s"] if r["duration_s"] is not None else "",
                "git_commit": r["git_commit"],
                "model": r["model"],
                "author": r["author"],
                "context_n": cfg.get("context_n", ""),
                "loss_or_mode": cfg.get("loss_mode", cfg.get("update_mode", "")),
                "teacher_mode": cfg.get("teacher_mode", ""),
                "lr": cfg.get("lr", ""),
                "decay_steps": cfg.get("max_decay_steps", ""),
                "scheduler": cfg.get("scheduler_type", ""),
                "min_lr": cfg.get("min_lr_ratio", ""),
                "warmup": cfg.get("warmup_steps", ""),
                "seed": cfg.get("seed", ""),
                "batch": cfg.get("batch_size", ""),
                "eval_n": cfg.get("eval_n", ""),
                "eval_every": cfg.get("eval_every", ""),
                "steps_done": r["steps_done"],
                "best_step": best["step"] if best else "",
                "best_wr": (
                    round(_safe_float(best.get("winrate_a")), 2)
                    if (best and r["phase"] == "phase1" and _safe_float(best.get("winrate_a")) is not None)
                    else ""
                ),
                "best_wr_inc_tie": round(_winrate_inc_ties(best), 2) if (best and r["phase"] == "phase1") else "",
                "best_gold_nll_delta": round(float(best["gold_nll_delta"]), 5) if (best and "gold_nll_delta" in best) else "",
                "test_wr": (
                    round(_safe_float(test_ev.get("winrate_a")), 2)
                    if (test_ev and _safe_float(test_ev.get("winrate_a")) is not None)
                    else ""
                ),
                "test_wr_inc_tie": round(_winrate_inc_ties(test_ev), 2) if test_ev else "",
                "best_val_r_mean": round(float(best["val_r_mean"]), 5) if (best and r["phase"] == "phase2") else "",
                "best_val_pos_rate": round(float(best["val_pos_rate"]), 2) if (best and r["phase"] == "phase2") else "",
                "wr_series": wr_series,
                "wr_inc_tie_series": wrt_series,
                "report_path": f"eval/{r['run_id']}/report.md",
            })

    return summary_md, csv_path
