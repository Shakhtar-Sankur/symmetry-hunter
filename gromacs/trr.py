import struct, numpy as np
def read_trr_forces(path):
    """Last frame of a GROMACS .trr: returns (box 3x3, x, f) in file precision (double for gmx_d)."""
    b = open(path, 'rb').read(); p = 0; out = None
    def I():
        nonlocal p; v = struct.unpack('>i', b[p:p+4])[0]; p += 4; return v
    while p < len(b):
        assert I() == 1993
        I(); n = I(); p += (n + 3) // 4 * 4                      # version string
        ir, e, box, vir, pres, top, sym, xs, vs, fs, nat, step, nre = (I() for _ in range(13))
        rs = box // 9 if box else (xs // (3 * nat) if xs else fs // (3 * nat))
        fmt = '>d' if rs == 8 else '>f'
        p += 2 * rs                                                 # t, lambda
        def R(n_):
            nonlocal p; a = np.frombuffer(b[p:p + n_ * rs], dtype=fmt).astype(float); p += n_ * rs; return a
        B = R(9).reshape(3, 3) if box else None
        if vir: R(9)
        if pres: R(9)
        X = R(3 * nat).reshape(nat, 3) if xs else None
        if vs: R(3 * nat)
        F = R(3 * nat).reshape(nat, 3) if fs else None
        out = (B, X, F)
    return out
