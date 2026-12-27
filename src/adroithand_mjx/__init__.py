"""Gymnasium-Robotics' Adroit Hand tasks, unchanged, stepped in JAX by MJX:
make("<id>") builds one, such as make("AdroitHandDoor-v2"); TASKS lists them."""

from importlib.metadata import version

from adroithand_mjx.base import AdroitTask, State
from adroithand_mjx.tasks import TASKS, Door, Hammer, Pen, Relocate, make

__version__ = version("adroithand-mjx")

__all__ = ["TASKS", "AdroitTask", "Door", "Hammer", "Pen", "Relocate", "State", "make"]
