# pyscf.pbc: FFTDF.get_ao_eri(compact=True) at the Gamma point fails with
# "TypeError: buffer is too small for requested array" when the block size that
# fft_ao2mo._contract_compact derives from max_memory is smaller than nao
# (the number of AO pairs in the last row of the lower triangle).
import numpy as np
import pyscf
from pyscf import lib
from pyscf.pbc import gto, df, tools
from pyscf.pbc.df.fft_ao2mo import _contract_compact

cell = gto.Cell()
cell.a = np.eye(3) * 3.5
cell.atom = 'C 0 0 0; C 1.75 1.75 1.75'
cell.basis = 'gth-dzvp'
cell.pseudo = 'gth-pade'
cell.verbose = 0
cell.build()

mydf = df.FFTDF(cell)
nao, ngrids = cell.nao, int(np.prod(mydf.mesh))
npair = nao * (nao + 1) // 2
print('pyscf', pyscf.__version__, '| nao', nao, '| mesh', [int(m) for m in mydf.mesh])

def budget(blksize):
    """max_memory (MB) for which _contract_compact computes exactly this blksize."""
    return ((blksize - 1) * 2 * ngrids + npair ** 2) * 8 / 1e6 + 1e-9

# 1) the internal routine with an explicit memory budget
ao = np.asarray(mydf._numint.eval_ao(cell, cell.gen_uniform_grids(mydf.mesh))[0].T, order='C')
coulG = tools.get_coulG(cell, mesh=mydf.mesh)
for blk in (nao + 1, nao, nao - 1):
    try:
        _contract_compact(mydf, (ao, ao), coulG, max_memory=budget(blk)); res = 'ok'
    except TypeError as e:
        res = f'TypeError: {e}'
    print(f'_contract_compact, blksize {blk}: {res}')

# 2) the public API: get_eri subtracts the memory already in use from mydf.max_memory
for blk in (nao + 1, nao - 1):
    mydf.max_memory = lib.current_memory()[0] + budget(blk)
    try:
        mydf.get_ao_eri(compact=True); res = 'ok'
    except TypeError as e:
        res = f'TypeError: {e}'
    print(f'get_ao_eri, blksize about {blk}: {res}')
