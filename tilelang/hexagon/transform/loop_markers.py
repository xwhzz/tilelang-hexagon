"""Loop annotations that mark a nest for the codegen without constraining it.

``hexagon.outline`` (codegen OutlineLoop) prints a compute nest as a function
of its own. Loop transforms treat a loop that carries only such markers like an
unannotated one, and keep the markers on the loops they rebuild.
"""

OUTLINE = "hexagon.outline"
CODEGEN_MARKERS = (OUTLINE,)


def constraints(loop):
    """The annotations of `loop` other than codegen markers."""
    return [key for key in loop.annotations if key not in CODEGEN_MARKERS]
