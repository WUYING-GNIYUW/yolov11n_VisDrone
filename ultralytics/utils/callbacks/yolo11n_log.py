# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Write YOLO11n training parameters and periodic metrics to the repository log directory."""

import subprocess
from datetime import datetime
from pathlib import Path
from pprint import pformat

from ultralytics.utils import RANK

LOG_DIR = Path("/root/home/2112406148/ultralytics/my_logs")


def _is_yolo11n(trainer):
    """Return whether the requested or constructed model is YOLO11n."""
    model_arg = str(getattr(trainer.args, "model", "")).lower()
    model = trainer.model
    while hasattr(model, "module"):
        model = model.module
    model_yaml = getattr(model, "yaml", {}) or {}
    yaml_file = str(model_yaml.get("yaml_file", "")).lower()
    is_yolo11 = "yolo11" in model_arg or "yolo11" in yaml_file
    return is_yolo11 and ("yolo11n" in model_arg or model_yaml.get("scale") == "n")


def _append(trainer, text):
    """Append a text block to the active run log on rank zero only."""
    if RANK not in {-1, 0} or not getattr(trainer, "_yolo11n_log_path", None):
        return
    with trainer._yolo11n_log_path.open("a", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")


def on_train_start(trainer):
    """Create the branch-and-date log and record the resolved training configuration."""
    if RANK not in {-1, 0} or not _is_yolo11n(trainer):
        return

    repo_root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    branch = result.stdout.strip() if result.returncode == 0 else "detached"
    branch = branch.replace("/", "_").replace("\\", "_") or "detached"
    date = datetime.now().strftime("%Y%m%d")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    trainer._yolo11n_log_path = LOG_DIR / f"{branch}_{date}.txt"
    optimizer_groups = [{k: v for k, v in group.items() if k != "params"} for group in trainer.optimizer.param_groups]
    with trainer._yolo11n_log_path.open("a", encoding="utf-8") as f:
        f.write(
            f"\n{'=' * 80}\n"
            f"YOLO11n training started: {datetime.now().astimezone().isoformat()}\n"
            f"Branch: {branch}\n"
            f"Run directory: {trainer.save_dir}\n"
            "Complete training arguments (resolved at train start):\n"
            f"{pformat(vars(trainer.args), sort_dicts=True, width=120)}\n"
            "Resolved optimizer parameter groups:\n"
            f"{pformat(optimizer_groups, width=120)}\n"
        )
    trainer._yolo11n_last_logged_epoch = 0
    trainer._yolo11n_best_epoch = getattr(getattr(trainer, "stopper", None), "best_epoch", None) or None


def on_model_save(trainer):
    """Record the epoch whenever the trainer writes the current best checkpoint."""
    if getattr(trainer, "_yolo11n_log_path", None) and trainer.fitness == trainer.best_fitness:
        trainer._yolo11n_best_epoch = trainer.epoch + 1


def on_fit_epoch_end(trainer):
    """Append all train, validation, and learning-rate metrics every ten epochs."""
    epoch = trainer.epoch + 1
    if (
        not getattr(trainer, "_yolo11n_log_path", None)
        or epoch > trainer.epochs
        or epoch % 10
        or epoch <= trainer._yolo11n_last_logged_epoch
    ):
        return

    train_metrics = trainer.label_loss_items(trainer.tloss) if trainer.tloss is not None else {}
    metrics = {"train": train_metrics, "validation": trainer.metrics or {}, "learning_rate": trainer.lr}
    _append(
        trainer,
        f"\nEpoch {epoch} metrics:\n{pformat(metrics, width=120)}",
    )
    trainer._yolo11n_last_logged_epoch = epoch


def on_train_end(trainer):
    """Write the best-checkpoint epoch and final checkpoint paths."""
    if getattr(trainer, "_yolo11n_log_path", None):
        _append(
            trainer,
            "\nTraining finished.\n"
            f"Best weights: {trainer.best}\n"
            f"Best weights epoch: {trainer._yolo11n_best_epoch or 'not recorded'}\n"
            f"Last weights: {trainer.last}\n",
        )


callbacks = {
    "on_train_start": on_train_start,
    "on_fit_epoch_end": on_fit_epoch_end,
    "on_model_save": on_model_save,
    "on_train_end": on_train_end,
}
