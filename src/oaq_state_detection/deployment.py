"""Safe promotion of a trained checkpoint with a last-known-good fallback."""

from __future__ import annotations

from pathlib import Path
import shutil


def promote_checkpoint(
    candidate: str | Path,
    models_dir: str | Path = "models",
    *,
    validate_model: bool = True,
) -> dict[str, str | None]:
    candidate = Path(candidate)
    models_dir = Path(models_dir)
    if not candidate.is_file() or candidate.stat().st_size == 0:
        raise FileNotFoundError(f"Candidate checkpoint is missing or empty: {candidate}")

    best = models_dir / "best.pt"
    fallback = models_dir / "last_known_good.pt"
    if candidate.resolve() in {best.resolve(), fallback.resolve()}:
        raise ValueError("Candidate must be outside the managed best/fallback paths")

    if validate_model:
        from ultralytics import YOLO

        YOLO(str(candidate))

    models_dir.mkdir(parents=True, exist_ok=True)
    previous_best = None
    if best.is_file():
        previous_best = str(best)
        fallback_temporary = fallback.with_suffix(".pt.tmp")
        shutil.copy2(best, fallback_temporary)
        fallback_temporary.replace(fallback)

    best_temporary = best.with_suffix(".pt.tmp")
    shutil.copy2(candidate, best_temporary)
    best_temporary.replace(best)
    return {
        "best": str(best),
        "last_known_good": str(fallback) if fallback.is_file() else None,
        "previous_best": previous_best,
    }
