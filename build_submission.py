"""Package current mixed-layout results, excluding earlier runs and environments."""
from pathlib import Path
import json,hashlib,zipfile
ROOT=Path(__file__).resolve().parent

def main():
    record=json.loads((ROOT/'trained_run.json').read_text())
    assert record['revision']=='mixed_layout_v1'
    assert record['manifest_sha256']==hashlib.sha256((ROOT/'dataset/manifest.json').read_bytes()).hexdigest()
    run=ROOT/record['run']
    paths=[]
    for p in ROOT.iterdir():
        if p.is_file() and (p.suffix in {'.py','.ipynb','.json','.csv','.md','.txt'} or p.name in {
            'yolov8n.pt','ground_truth_examples.jpg','prediction_examples.jpg','submission_100.zip'}):paths.append(p)
    folders=[ROOT/'dataset',ROOT/'predictions',ROOT/'output/pdf',run]
    folders.extend(p for p in (ROOT/'runs').iterdir() if p.is_dir() and (p.name.startswith('mixed_evaluate_') or p.name.startswith('mixed_test_')))
    for folder in folders:
        paths.extend(p for p in folder.rglob('*') if p.is_file() and p.suffix!='.cache' and p.name!='last.pt')
    dest=ROOT/'Milestone2_Submission.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(paths)):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert (run/'weights/best.pt').relative_to(ROOT).as_posix() in z.namelist()
        assert not any('/lecture_yolov8n/' in s or s.startswith('archive/') for s in z.namelist())
        print(f'Checked {len(z.namelist())} files, {dest.stat().st_size/1e6:.1f} MB')
    with zipfile.ZipFile(ROOT/'submission_100.zip') as z:
        assert sum(p.endswith('.jpg') for p in z.namelist())==100
        assert sum('/labels/' in p and p.endswith('.txt') for p in z.namelist())==100

if __name__=='__main__':main()
