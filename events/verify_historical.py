from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from hashlib import sha256
import csv, io, json, sys
import numpy as np
from sklearn.metrics import f1_score,confusion_matrix

def verify(path,original=None):
    with ZipFile(path) as z:
        def read(name):
            raw=z.read(str(name))
            if original is not None and (original/name).read_bytes()!=raw:
                raise ValueError('Copy mismatch: '+str(name))
            return raw
        def table(name):
            return list(csv.DictReader(io.StringIO(read(name).decode('utf-8-sig'))))
        folds=table('folds.csv')
        for entry in table('scores.csv'):
            p=entry['protocol']
            parts=[r for r in folds if r['protocol']==p]
            vals={42:[],43:[],44:[]}
            for row in parts:
                evidence=PurePosixPath(row['evidence'])
                root=evidence.parent
                for file,col in [(evidence,'sha256'),(root/'best.pth','weights_sha256')]:
                    if sha256(read(file)).hexdigest()!=row[col]:raise ValueError(str(file))
                with np.load(io.BytesIO(read(root/'predictions.npz')),allow_pickle=False) as data:
                    y=data['y']
                    if p.startswith('C'):
                        pred=(data['alarm_prob']>=.5)*data['type_pred']
                        score=f1_score(y,pred,labels=range(7),average='macro')
                        if p=='C2':
                            np.testing.assert_array_equal(confusion_matrix(y,pred,labels=range(7)),json.loads(read(evidence))['counts'])
                    else:
                        pred=data['prob']>=.5
                        score=f1_score(y,pred,average='macro' if p=='B2' else 'binary')
                        np.testing.assert_array_equal(confusion_matrix(y,pred),json.loads(read(root/'confusion.json')))
                np.testing.assert_allclose(score,float(row['score']),rtol=0,atol=1e-10)
                vals[int(row['seed'])].append(score)
            means=[np.mean(v) for v in vals.values()]
            np.testing.assert_allclose(means+[np.mean(means),np.std(means,ddof=1)],[float(entry[k]) for k in ('seed42','seed43','seed44','mean','sample_sd')],atol=1e-10,rtol=0)
            print(p,len(parts)*2,'hashes OK, folds:',list(map(len,vals.values())),np.mean(means),np.std(means,ddof=1))
if __name__=='__main__':
    verify(sys.argv[1], Path(sys.argv[2]) if len(sys.argv)>2 else None)
