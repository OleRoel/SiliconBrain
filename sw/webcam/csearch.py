# SPDX-FileCopyrightText: 2026 Ole Roel
# SPDX-License-Identifier: Apache-2.0 WITH AdditionRef-siliconbrain-output-exception
"""The digit search in C (sw/src/search.c, libsearch.so from `make search-c`) for Python: the
same results as hw_model.search, in the same form (digit, cx, cy, size, margin, B).

    import csearch
    s = csearch.CSearch()                     # sw/build/libsearch.so
    dets = s.search(q, margin=384, threshold=96)   # q: [240, 320] quads
    s.stats                                   # windows, run, threads, ms_levels/windows/merge
"""
import ctypes as C
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parents[1] / "build/libsearch.so"
LEVEL_B = (24, 16, 8, 4, 2)
MAX_DETS, MAX_WINDOWS = 48, 4300


class Det(C.Structure):
    _fields_ = [(n, C.c_int) for n in ("digit", "level", "cx", "cy", "size", "margin")]


class Params(C.Structure):
    _fields_ = [(n, C.c_int) for n in ("margin", "threshold", "threads")]


class Stats(C.Structure):
    _fields_ = [("windows", C.c_int), ("run", C.c_int), ("threads", C.c_int),
                ("ms_levels", C.c_double), ("ms_windows", C.c_double), ("ms_merge", C.c_double)]


class CSearch:
    def __init__(self, lib=LIB):
        if not Path(lib).exists():
            raise FileNotFoundError(f"{lib}: build it with 'make search-c' in SiliconBrain")
        self.lib = C.CDLL(str(lib))
        self.lib.search_run.restype = C.c_int
        self.lib.search_run.argtypes = [C.POINTER(C.c_uint16), C.POINTER(Params), C.POINTER(Det),
                                        C.POINTER(Stats), C.POINTER(C.c_int32)]
        self.lib.search_level.restype = C.POINTER(C.c_int32)
        self.lib.search_level.argtypes = [C.c_int, C.POINTER(C.c_int), C.POINTER(C.c_int)]
        self.lib.search_net_hash.restype = C.c_uint32
        self.net_hash = self.lib.search_net_hash()
        self.parallel = bool(self.lib.search_parallel())
        self.dets = (Det * MAX_DETS)()
        self.trace_buf = (C.c_int32 * (2 * MAX_WINDOWS))()
        self.stats = Stats()

    def search(self, q, margin=384, threshold=96, threads=0, trace=None):
        """q [240, 320] -> [(digit, cx, cy, size, margin, B)] in slot order, as hw_model.search.
        trace (list): gets (argmax, margin) of every window through the network."""
        q16 = np.ascontiguousarray(q, dtype=np.uint16)
        p = Params(margin, threshold, threads)
        n = self.lib.search_run(q16.ctypes.data_as(C.POINTER(C.c_uint16)), C.byref(p), self.dets,
                                C.byref(self.stats), self.trace_buf if trace is not None else None)
        if trace is not None:
            t = np.ctypeslib.as_array(self.trace_buf)[: 2 * self.stats.run].reshape(-1, 2)
            trace += [tuple(r) for r in t.tolist()]
        return [(d.digit, d.cx, d.cy, d.size, d.margin, LEVEL_B[d.level]) for d in self.dets[:n]]

    def level(self, li):
        nx, ny = C.c_int(), C.c_int()
        p = self.lib.search_level(li, C.byref(nx), C.byref(ny))
        return np.ctypeslib.as_array(p, shape=(ny.value, nx.value)).copy()
