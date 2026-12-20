"""Make the package (also when it is not installed), the oracles' kinematics and the test helpers importable."""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "oracles")]
