import logging
import sys
import warnings
from pathlib import Path

from glanced_io.core import dist

log = logging.getLogger("glanced_io")


def configure(output_dir: Path) -> None:
    """Rank 0 logs everything. The other ranks log only warnings."""
    leader = dist.rank() == 0
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if leader:
        handlers.append(logging.FileHandler(output_dir / "runtime.log"))
    logging.basicConfig(
        level=logging.INFO if leader else logging.WARNING,
        format=f"[%(levelname).1s][%(asctime)s][{dist.rank()}] %(message)s",
        handlers=handlers,
        force=True,
    )
    for name in ("lightning.fabric", "lightning.pytorch"):
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module="lightning")
