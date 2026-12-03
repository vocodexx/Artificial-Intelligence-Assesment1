"""Audit and visualise frozen Stage 4 outputs without changing the original project.
Run: python generate_analysis.py --project /path/to/stage4_reference
"""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

LABELS = ['unacc','acc','good','vgood']
FAMILIES = ['hierarchical','weighted']
DISPLAY = {'hierarchical':'Hierarchical H3','weighted':'Weighted W2','majority_baseline':'Majority baseline'}
METRICS = ['accuracy','macro_precision','macro_recall','macro_f1']
COLS = ['buying','maint','doors','persons','lug_boot','safety']

def save(fig, name, out):
    for ext in ('png','svg'):
        fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.12,facecolor='white')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args(); project=args.project.resolve(); out=args.output.resolve()
    figures=out/'figures'; tables=out/'tables'; figures.mkdir(parents=True,exist_ok=True); tables.mkdir(parents=True,exist_ok=True)
    res=project/'results'; frozen=json.loads((res/'frozen_config.json').read_text())
    digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for name,value in frozen['hashes'].items():
        if digest(project/name)!=value: raise ValueError(f'Frozen source or data mismatch: {name}')
    for name,value in frozen['split_hashes'].items():
        if digest(res/name)!=value: raise ValueError(f'Frozen split mismatch: {name}')
    sys.path.insert(0,str(project))
    from src.evaluation import load_split, inputs, metrics
    from src.hierarchical_rules import hierarchical_classify, hierarchical_decision
    from src.weighted_rules import weighted_classify, weighted_decision
    dev,test=load_split(); p=pd.read_csv(res/'test_predictions.csv',dtype={c:str for c in COLS})
    assert len(p)==519 and list(test.index)==p.row_index.tolist()
    assert list(dev.index)==pd.read_csv(res/'development_indices.csv').row_index.tolist()
    assert test['class'].tolist()==p.actual.tolist()
    assert test[COLS].reset_index(drop=True).equals(p[COLS])
    saved=pd.read_csv(res/'test_metrics.csv'); development=pd.read_csv(res/'development_metrics.csv')
    for row in development.itertuples(index=False):
        fn=hierarchical_classify if row.family=='hierarchical' else weighted_classify
        observed=metrics(dev['class'],[fn(c,row.configuration) for c in inputs(dev)])
        assert np.allclose([observed[k] for k in METRICS],[getattr(row,k) for k in METRICS])
    per=[]; matrices={}; computed=[]
    for family,fn in zip(FAMILIES,[hierarchical_classify,weighted_classify]):
        config=frozen['selected'][family]; assert [fn(c,config) for c in inputs(test)]==p[family].tolist()
        if family=='hierarchical': assert [hierarchical_decision(c,config)[1] for c in inputs(test)]==p.matched_rule.tolist()
        else:
            decisions=[weighted_decision(c,config) for c in inputs(test)]
            assert pd.Series([x[1] for x in decisions],dtype=float).equals(p.weighted_score.astype(float))
            assert [x[2] for x in decisions]==p.weighted_reason.tolist()
        cm=confusion_matrix(p.actual,p[family],labels=LABELS); matrices[family]=cm
        assert np.array_equal(cm,pd.read_csv(res/f'{family}_confusion.csv',index_col=0).to_numpy())
        pr,rc,f1,sup=precision_recall_fscore_support(p.actual,p[family],labels=LABELS,zero_division=0)
        pc=pd.DataFrame({'family':family,'class':LABELS,'precision':pr,'recall':rc,'f1-score':f1,'support':sup})
        assert np.allclose(pc.iloc[:,2:].to_numpy(dtype=float),pd.read_csv(res/f'{family}_per_class.csv').iloc[:,1:].to_numpy(dtype=float))
        per.append(pc); computed.append(dict(family=family,configuration=config,**metrics(p.actual,p[family]),correct=int((p.actual==p[family]).sum())))
    majority=dev['class'].mode().iloc[0]; computed.append(dict(family='majority_baseline',configuration=majority,**metrics(p.actual,[majority]*len(p)),correct=int((p.actual==majority).sum())))
    overall=pd.DataFrame(computed); assert np.allclose(overall[METRICS],saved[METRICS]); overall['incorrect']=len(p)-overall.correct
    overall.to_csv(tables/'test_performance.csv',index=False); pc=pd.concat(per,ignore_index=True);pc.to_csv(tables/'per_class.csv',index=False)
    development.to_csv(tables/'development_sensitivity.csv',index=False)
    for family,cm in matrices.items(): pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(tables/f'{family}_confusion.csv',index_label='actual')
    full=pd.concat([dev,test]); counts=full['class'].value_counts().reindex(LABELS); counts.rename('frequency').to_frame().assign(percentage=100*counts/len(full)).to_csv(tables/'class_distribution.csv',index_label='class')
    gate=p.safety.eq('low')|p.persons.eq('2'); h=p.hierarchical.eq(p.actual); w=p.weighted.eq(p.actual)
    paired=pd.DataFrame({'outcome':['both correct','hierarchical only correct','weighted only correct','both incorrect'],'count':[sum(h&w),sum(h&~w),sum(~h&w),sum(~h&~w)]});paired.to_csv(tables/'paired_correctness.csv',index=False)
    subsets=[]
    for group,mask in [('all',pd.Series(True,index=p.index)),('shared override',gate),('no override',~gate)]:
        for family in FAMILIES:
            y=p.actual[mask]; pred=p[family][mask]; m=metrics(y,pred)
            if group=='shared override': m={k:v for k,v in m.items() if k=='accuracy'} # only one actual class
            subsets.append(dict(subset=group,family=family,n=int(mask.sum()),correct=int(y.eq(pred).sum()),**m))
    pd.DataFrame(subsets).to_csv(tables/'override_analysis.csv',index=False)
    rules=p.assign(correct=h).groupby('matched_rule').correct.agg(['count','sum']);rules.columns=['triggered','correct'];rules['incorrect']=rules.triggered-rules.correct;rules.to_csv(tables/'hierarchical_rule_errors.csv')
    p.loc[~h|~w].to_csv(tables/'all_misclassified_cases.csv',index=False)
    p.set_index('row_index').loc[[1214,68,748,1726]].reset_index().to_csv(tables/'selected_cases.csv',index=False)
    p.groupby('actual').weighted_score.agg(['count','min','median','max']).reindex(LABELS).to_csv(tables/'weighted_score_summary.csv')
    # Consistent chart typography and labelled axes; fractions converted to percentages only for display.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','legend.frameon':False,'figure.dpi':150})
    fig,ax=plt.subplots(figsize=(6.5,3.8),layout='constrained'); bars=ax.bar(LABELS,counts);ax.bar_label(bars,labels=[f'{v:,}\n({100*v/len(full):.1f}%)' for v in counts],padding=4,fontsize=10); ax.set(ylim=(0,1500),ylabel='Number of records',xlabel='Reference classification',title='Class distribution (n = 1,728)');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);save(fig,'01_class_distribution',figures)
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained');x=np.arange(4);width=.24
    for j,row in overall.iterrows():
        b=ax.bar(x+(j-1)*width,row[METRICS].astype(float)*100,width,label=DISPLAY[row.family]);ax.bar_label(b,fmt='%.1f',fontsize=8,padding=2)
    ax.set(xticks=x,xticklabels=['Accuracy','Macro-precision','Macro-recall','Macro-F1'],ylabel='Performance (%)',ylim=(0,110),title='Held-out classification performance (n = 519)');ax.set_yticks(range(0,101,20));ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,fontsize=9);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);save(fig,'02_test_performance',figures)
    for family,cm in matrices.items():
        fig,ax=plt.subplots(figsize=(5.4,4.6),layout='constrained'); norm=cm/cm.sum(axis=1,keepdims=True)*100; im=ax.imshow(norm,cmap='Blues',vmin=0,vmax=100);fig.colorbar(im,ax=ax,label='Within-class percentage (%)',shrink=.86);ax.set(xticks=range(4),yticks=range(4),xticklabels=LABELS,yticklabels=LABELS,xlabel='Predicted classification',ylabel='Reference classification',title=f'{DISPLAY[family]} — held-out test set');
        for i in range(4):
            for j in range(4): ax.text(j,i,f'{cm[i,j]}\n{norm[i,j]:.1f}%',ha='center',va='center',color='white' if norm[i,j]>60 else 'black',fontsize=10)
        ax.tick_params(length=0);save(fig,f'03_{family}_confusion',figures)
    fig,ax=plt.subplots(figsize=(6.8,4.2),layout='constrained');x=np.arange(4)
    for i,family in enumerate(FAMILIES):
        v=pc[pc.family==family]['f1-score']*100;b=ax.bar(x+(i-.5)*.34,v,.34,label=DISPLAY[family]);ax.bar_label(b,fmt='%.1f',padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=LABELS,ylim=(0,110),ylabel='F1-score (%)',xlabel='Reference classification',title='Per-class test performance');ax.set_yticks(range(0,101,20));ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);save(fig,'04_per_class_f1',figures)
    fig,ax=plt.subplots(figsize=(8.4,4.4),layout='constrained'); x=np.array([0,1,2,3,4.6,5.6,6.6,7.6]);width=.34
    for i,key in enumerate(['accuracy','macro_f1']):
        b=ax.bar(x+(i-.5)*width,development[key]*100,width,label=['Accuracy','Macro-F1'][i]);ax.bar_label(b,fmt='%.1f',padding=2,fontsize=8)
    ax.set(xticks=x,xticklabels=['H0','H1','H2','H3*','W0','W1','W2*','W3'],ylim=(0,110),ylabel='Performance (%)',xlabel='Candidate configuration (* selected)',title='Development-set configuration comparison (n = 1,209)');ax.set_yticks(range(0,101,20));ax.axvline(3.8,color='0.7',linestyle='--',linewidth=1);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);save(fig,'05_development_sensitivity',figures)
    fig,ax=plt.subplots(figsize=(7.6,4.4),layout='constrained');rng=np.random.default_rng(42)
    for i,lab in enumerate(LABELS):
        vals=p.loc[p.actual.eq(lab)&~gate,'weighted_score'];ax.scatter(vals,i+rng.uniform(-.18,.18,len(vals)),s=21,alpha=.56,edgecolors='none',label=lab)
    for cut in [150,210,255]:ax.axvline(cut,ls='--',color='0.35',lw=1)
    for x,label in [(105,'unacc'),(180,'acc'),(232.5,'good'),(277.5,'vgood')]: ax.text(x,3.57,label,ha='center',va='bottom',fontsize=10)
    ax.set(xlim=(55,305),ylim=(-.45,3.85),yticks=range(4),yticklabels=[f'{l} (n={sum(p.actual.eq(l)&~gate)})' for l in LABELS],xlabel='Weighted suitability score (0–300)',ylabel='Reference classification',title='Score overlap among non-override test records (n = 231)');ax.grid(axis='x',alpha=.12);save(fig,'06_weighted_score_overlap',figures)
    print(f'Audit passed; wrote {len(list(figures.glob("*.png")))} PNGs, SVG equivalents and {len(list(tables.glob("*.csv")))} CSVs.')

if __name__=='__main__': main()
