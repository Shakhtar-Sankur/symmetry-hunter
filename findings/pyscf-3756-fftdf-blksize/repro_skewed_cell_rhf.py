# Same crystal, two equivalent descriptions of its lattice. With default settings the RHF
# run on the second description fails inside fft_ao2mo._contract_compact with
# "TypeError: buffer is too small for requested array" (FFT mesh about 10 million points,
# default max_memory 4000 MB, cell.precision = 1e-10, nao = 26).  Takes a few minutes and several GB of memory.
import numpy as np
import pyscf
from pyscf.pbc import gto, scf

A = np.array([[4.1289346961, 0.0,          0.0],
              [0.9411052336, 4.8253238954, 0.0],
              [0.6448903180, 0.9454006147, 3.4671504479]])
M = np.array([[1, 0, 3], [0, 1, -1], [0, 0, 1]])          # unimodular: same lattice
atoms = [['Ne', (4.6952465353, 5.1696929160, 1.5933399786)],
         ['C',  (3.3619126709, 1.4737879959, 0.3575562393)]]

def rhf(a):
    cell = gto.Cell(a=a, atom=atoms, basis='gth-dzvp', pseudo='gth-pade', unit='A', verbose=0, precision=1e-10)
    cell.build()
    mf = scf.RHF(cell)
    try:
        return f'mesh {list(cell.mesh)}: E = {mf.kernel():.10f}'
    except TypeError as e:
        return f'mesh {list(cell.mesh)}: TypeError: {e}'

print('pyscf', pyscf.__version__)
print('lattice A    ', rhf(A))
print('lattice M @ A', rhf(M @ A))
