"""with nogc(): no garbage collection (in any thread) while a CUDA graph is being recorded. Old graphs that sit in reference cycles are destroyed by
the collector, and destroying a graph during a recording invalidates the recording (found by serve/soak.py after 3 minutes of mixed requests)."""
import gc


class nogc:
    def __enter__(self): self.on = gc.isenabled(); gc.disable()
    def __exit__(self, *a):
        if self.on: gc.enable()
