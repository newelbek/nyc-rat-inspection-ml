"""Execute coursework.ipynb top to bottom, saving outputs even if a cell fails."""
import nbformat, sys, time
from nbclient import NotebookClient
from pathlib import Path
P=Path(__file__).parent/"coursework.ipynb"; nb=nbformat.read(P,4); t0=time.time()
c=NotebookClient(nb,timeout=None,kernel_name="python3",resources={"metadata":{"path":str(P.parent)}})
def done(cell,cell_index,**k):
    if cell.cell_type=="code": print(f"{time.time()-t0:7.0f}s cell {cell_index} {cell.source.splitlines()[0][:70]}",flush=True)
c.on_cell_executed=done
try: c.execute(); print("ALL CELLS OK")
except Exception as e: print("FAILED", str(e)[-2500:]); sys.exit(1)
finally: nbformat.write(nb,P)
