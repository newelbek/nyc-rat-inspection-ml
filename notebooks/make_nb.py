"""nb_source.py -> coursework.ipynb"""
import nbformat as nbf, re
from pathlib import Path
H=Path(__file__).parent; nb=nbf.v4.new_notebook(); cells=[]
for part in re.split(r"^#%%", (H/"nb_source.py").read_text(), flags=re.M)[1:]:
    head,_,body=part.partition("\n"); body=body.strip("\n")
    cells.append(nbf.v4.new_markdown_cell(body) if head.strip()=="md" else nbf.v4.new_code_cell(body))
nb.cells=cells; nb.metadata["kernelspec"]={"display_name":"Python 3","language":"python","name":"python3"}
nbf.write(nb,H/"coursework.ipynb"); print(len(cells),"cells")
