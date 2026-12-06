"""Execute and save each cell immediately, preserving training outputs."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root=Path(__file__).resolve().parent
path=root/'Milestone2_YOLO_Quick_Demo.ipynb'
nb=nbformat.read(path,as_version=4)
client=NotebookClient(nb,timeout=7200,kernel_name='python3',resources={'metadata':{'path':str(root)}})
if __name__=='__main__':
    with client.setup_kernel():
        for i,cell in enumerate(nb.cells):
            print(f'Cell {i}: {cell.cell_type}',flush=True)
            try:
                if cell.cell_type=='code': client.execute_cell(cell,i)
            finally:
                nbformat.write(nb,path)
    print('Notebook execution complete',flush=True)
