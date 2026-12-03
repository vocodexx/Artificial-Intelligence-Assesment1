"""Run development and held-out evaluation as separate explicit commands."""
import argparse, hashlib, json, platform, time, statistics
from pathlib import Path
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from src.validation import VALID_VALUES, LABELS
from src.hierarchical_rules import hierarchical_classify, hierarchical_decision, CONFIGURATIONS
from src.weighted_rules import weighted_classify, weighted_decision, WEIGHT_CONFIGS
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
DATA = ROOT / 'data' / 'car.data'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split():
    df = pd.read_csv(DATA, header=None, names=[*VALID_VALUES, 'class'], dtype=str)
    assert not df.isna().any().any()
    assert not df.duplicated(subset=list(VALID_VALUES)).any()
    for a, allowed in VALID_VALUES.items():
        assert set(df[a]) <= allowed
    assert set(df['class']) == set(LABELS)
    return train_test_split(df, test_size=.30, random_state=42, stratify=df['class'])


def inputs(frame):
    return frame[list(VALID_VALUES)].to_dict('records')


def metrics(y, pred):
    p,r,f,_ = precision_recall_fscore_support(y,pred,labels=LABELS,average='macro',zero_division=0)
    return dict(accuracy=accuracy_score(y,pred),macro_precision=p,macro_recall=r,macro_f1=f)


def fingerprint():
    return {str(p.relative_to(ROOT)):digest(p) for p in [DATA, *sorted((ROOT/'src').glob('*.py'))]}


def development():
    dev, reserved = load_split()
    OUT.mkdir(exist_ok=True)
    rows=[]
    cars=inputs(dev); y=dev['class']
    for family, function, configs in [('hierarchical',hierarchical_classify,CONFIGURATIONS),('weighted',weighted_classify,WEIGHT_CONFIGS)]:
        for c in configs:
            pred=[function(car,c) for car in cars]
            rows.append(dict(family=family,configuration=c,**metrics(y,pred)))
    pd.DataFrame(rows).to_csv(OUT/'development_metrics.csv',index=False)
    selected={}
    for family in ['hierarchical','weighted']:
        candidates=[r for r in rows if r['family']==family]
        best=max(candidates,key=lambda r:(r['macro_f1'],r['accuracy']))
        selected[family]=best['configuration']
    # Save indices and exact source hashes before any test scoring.
    pd.DataFrame({'row_index':dev.index}).to_csv(OUT/'development_indices.csv',index=False)
    pd.DataFrame({'row_index':reserved.index}).to_csv(OUT/'test_indices.csv',index=False)
    manifest=dict(selected=selected,selection='highest development macro-F1, then accuracy, then first predefined candidate',seed=42,test_size=.30,hashes=fingerprint(),split_hashes={name:digest(OUT/name) for name in ['development_indices.csv','test_indices.csv']},python=platform.python_version(),pandas=pd.__version__,scikit_learn=sklearn.__version__)
    (OUT/'frozen_config.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(rows).to_string(index=False));print('FROZEN:',selected)


def benchmark(function,c,cars):
    # Warm up, then time only prediction (no file I/O or metric calculation).
    for car in cars: function(car,c)
    samples=[]
    for _ in range(30):
        start=time.perf_counter_ns()
        [function(car,c) for car in cars]
        samples.append((time.perf_counter_ns()-start)/1e6)
    return dict(median_ms=statistics.median(samples),min_ms=min(samples),max_ms=max(samples),repetitions=len(samples))


def test():
    frozen=json.loads((OUT/'frozen_config.json').read_text())
    if frozen['hashes'] != fingerprint(): raise RuntimeError('Source or data changed since freeze')
    for name, h in frozen['split_hashes'].items():
        if digest(OUT/name)!=h: raise RuntimeError('Split indices changed')
    _, test_frame=load_split()
    assert list(test_frame.index)==pd.read_csv(OUT/'test_indices.csv')['row_index'].tolist()
    cars=inputs(test_frame); y=test_frame['class']; results=[]; timings=[]
    predictions=test_frame.copy().rename(columns={'class':'actual'}); predictions.index.name='row_index'
    for family, f, decision in [('hierarchical',hierarchical_classify,hierarchical_decision),('weighted',weighted_classify,weighted_decision)]:
        c=frozen['selected'][family]; pred=[f(car,c) for car in cars]
        results.append(dict(family=family,configuration=c,**metrics(y,pred)))
        report=pd.DataFrame(classification_report(y,pred,labels=LABELS,output_dict=True,zero_division=0)).T
        report.loc[LABELS,['precision','recall','f1-score','support']].to_csv(OUT/f'{family}_per_class.csv',index_label='class')
        cm=pd.DataFrame(confusion_matrix(y,pred,labels=LABELS),index=LABELS,columns=LABELS)
        cm.to_csv(OUT/f'{family}_confusion.csv',index_label='actual')
        predictions[family]=pred
        explanation=[decision(car,c) for car in cars]
        if family=='hierarchical': predictions['matched_rule']=[x[1] for x in explanation]
        else:
            predictions['weighted_score']=pd.array([x[1] for x in explanation],dtype='Int64')
            predictions['weighted_reason']=[x[2] for x in explanation]
        timings.append(dict(family=family,configuration=c,**benchmark(f,c,cars)))
    # Majority chosen from development frequencies, never the test labels.
    dev,_=load_split(); majority=dev['class'].mode().iloc[0]
    results.append(dict(family='majority_baseline',configuration=majority,**metrics(y,[majority]*len(y))))
    pd.DataFrame(results).to_csv(OUT/'test_metrics.csv',index=False)
    pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False)
    predictions.to_csv(OUT/'test_predictions.csv')
    print(pd.DataFrame(results).to_string(index=False));print(pd.DataFrame(timings).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['development','test']);args=parser.parse_args()
    if args.phase=='development': development()
    else: test()
