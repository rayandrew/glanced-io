from torch import nn

from glanced_io.models.sfno import SFNO
from glanced_io.models.stormer import Stormer

MODELS: dict[str, type[nn.Module]] = {"sfno": SFNO, "stormer": Stormer}


def create_model(name: str, image_size: tuple[int, int], channels: int, **options) -> nn.Module:
    return MODELS[name](tuple(image_size), channels, **options)
