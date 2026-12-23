"""The tests pin numbers of the built-in motor, so an installed nominal one is ignored."""
import os

os.environ["LANDSIM_BUILTIN_MOTOR"] = "1"
