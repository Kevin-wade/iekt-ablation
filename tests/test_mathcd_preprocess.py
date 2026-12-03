"""Full-data audit. Run: python tests/test_mathcd_preprocess.py /path/to/MathCD.

Uses temporary outputs/config; never modifies an existing experiment or dataset.
"""
import contextlib
import csv
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pykt.preprocess.mathcd_preprocess import RAW_FILES, read_data_from_csv
from pykt.preprocess.split_datasets_que import main
from pykt.datasets.que_data_loader import KTQueDataset
from pykt.datasets.init_dataset import prepare_iekt_batch
from pykt.models.init_model import init_model


def audit(source):
    report = {}
    torch.set_num_threads(1)
    for subset, filename in RAW_FILES.items():
        name = 'mathcd_' + subset.lower()
        src = source / subset
        mapping = json.loads((src/'mapping/id_mapping.json').read_text())
        with (src/'mapping/q_matrix.csv').open(encoding='utf-8-sig') as f:
            q2c = {int(r['exercise_id']): json.loads(r['kc_ids']) for r in csv.DictReader(f)}
        raw = pd.read_csv(src/'raw'/filename)
        expected = {}
        for uid, group in raw.groupby('student_id'):
            rows = group.sort_values('interaction_order')
            expected[str(mapping['students'][uid])] = [
                (str(mapping['exercises'][r.exercise_id]), set(map(str,q2c[mapping['exercises'][r.exercise_id]])), int(r.correct))
                for r in rows.itertuples()]
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out=Path(tmp); config=out/'config.json';config.write_text('{}')
            read_data_from_csv(src,out/'data.txt')
            main(str(out),str(out/'data.txt'),name,str(config),3,200,5)
            cfg=json.loads(config.read_text())[name]
            ids=json.loads((out/'keyid2idx.json').read_text())
            inverse={k:{str(v):str(a) for a,v in ids[k].items()} for k in ['uid','questions','concepts']}
            seen=set();fold_users={i:set() for i in range(5)};total=0;retained=0;dropped=0
            for split,file in [('train','train_valid_quelevel.csv'),('test','test_quelevel.csv')]:
                original=pd.read_csv(out/file,dtype=str)
                for row in original.itertuples():
                    uid=inverse['uid'][row.uid]
                    assert uid not in seen;seen.add(uid)
                    seq=[(inverse['questions'][q],{inverse['concepts'][c] for c in cs.split('_')},int(r)) for q,cs,r in zip(row.questions.split(','),row.concepts.split(','),row.responses.split(','))]
                    assert seq==expected[uid], (subset,uid,'raw sequence mismatch')
                    total+=len(seq)
                    if split=='train':fold_users[int(row.fold)].add(uid)
                    else:assert row.fold=='-1'
                sequences=pd.read_csv(out/('train_valid_sequences_quelevel.csv' if split=='train' else 'test_sequences_quelevel.csv'),dtype=str)
                assert list(sequences.columns)==['fold','uid','questions','concepts','responses','timestamps','selectmasks']
                by_uid={}
                for row in sequences.itertuples():
                    arrays=[getattr(row,k).split(',') for k in ['questions','concepts','responses','timestamps','selectmasks']]
                    assert all(len(x)==200 for x in arrays)
                    qs,cs,rs,ts,masks=arrays
                    for q,c,r,t,m in zip(*arrays):
                        if m=='-1':assert (q,c,r,t)==('-1','-1','-1','-1')
                        else:
                            assert m=='1' and r in ['0','1']
                            by_uid.setdefault(inverse['uid'][row.uid],[]).append((inverse['questions'][q],{inverse['concepts'][a] for a in c.split('_')},int(r)))
                            retained+=1
                for row in original.itertuples():
                    uid=inverse['uid'][row.uid];seq=expected[uid];n=len(seq)%200
                    omitted=n if n in (1,2) else 0
                    assert by_uid.get(uid,[])==seq[:len(seq)-omitted]
                    dropped+=omitted
            assert seen==set(expected) and total==len(raw) and retained+dropped==total
            assert all(fold_users.values()) and sum(map(len,fold_users.values()))==len(set.union(*fold_users.values()))
            # Real pyKT loader, all five validation folds plus held-out test.
            for folds in [{i} for i in range(5)]+[{-1}]:
                file='test_sequences_quelevel.csv' if folds=={-1} else 'train_valid_sequences_quelevel.csv'
                ds=KTQueDataset(str(out/file),cfg['input_type'],folds,cfg['num_c'],cfg['max_concepts'])
                batch=prepare_iekt_batch(next(iter(DataLoader(ds,batch_size=2))),'cpu')
                if folds=={0}:
                    model=init_model('iekt',{'emb_size':4},cfg,'qid',device='cpu')
                    _,loss=model.train_one_step(batch);assert torch.isfinite(loss);loss.backward()
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}
            main(str(out),str(out/'data.txt'),name,str(config),3,200,5)
            assert hashes=={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.csv')}
        report[subset]=dict(raw_interactions=total,students=len(seen),retained_sequence_interactions=retained,short_tail_dropped=dropped,fold_students={str(k):len(v) for k,v in fold_users.items()},csv_sha256=hashes,status='PASS')
        print(subset,'PASS',total,'interactions; raw alignment, schema, splits, padding, loaders, IEKT backward, deterministic CSVs',flush=True)
    return report

if __name__=='__main__':
    result=audit(Path(sys.argv[1]))
    if len(sys.argv)>2:Path(sys.argv[2]).write_text(json.dumps(result,indent=2)+'\n')
