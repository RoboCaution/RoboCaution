"""Flat, non-colliding printed details on a body. They follow their owner, including visibility."""
from ..core.layout import Body

INK = (0.012, 0.021, 0.034)
STEEL = (0.22, 0.29, 0.34)
WHITE = (0.88, 0.90, 0.91)
BLUE = (0.012, 0.085, 0.65)
GREEN = (0.008, 0.48, 0.10)
ORANGE = (0.94, 0.16, 0.006)


def stripe(body: Body, name, size, pos, tint):
    body.meta.setdefault("details", []).append(dict(name=name, pos=pos, size=size, color=tint))


def disc(body: Body, name, radius, height, pos, tint):
    body.meta.setdefault("details", []).append(dict(name=name, pos=pos, radius=radius, height=height, color=tint))
