"""Small NumPy metric helpers; match scikit-learn zero_division=0."""
import numpy as np

def confusion_matrix(y,p,labels):
    y,p=np.asarray(y),np.asarray(p)
    return np.array([[np.sum((y==a)&(p==b)) for b in labels] for a in labels],dtype=int)

def accuracy_score(y,p):
    return float(np.mean(np.asarray(y)==np.asarray(p)))

def precision_score(y,p,zero_division=0):
    tp=np.sum((y==1)&(p==1))
    return float(tp/max(1,np.sum(p==1)))

def recall_score(y,p,zero_division=0):
    tp=np.sum((y==1)&(p==1))
    return float(tp/max(1,np.sum(y==1)))

def f1_score(y,p,average="binary",labels=None,zero_division=0):
    if average=="binary":
        labels=[1]
    elif labels is None:
        labels=np.union1d(y,p)
    scores=[]
    for c in labels:
        tp=np.sum((y==c)&(p==c))
        scores.append(float(2*tp/max(1,np.sum(y==c)+np.sum(p==c))))
    return float(np.mean(scores))

