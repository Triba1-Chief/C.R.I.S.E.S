"""Run after train_model.py with both CSV inputs in data/. No saved estimators loaded."""
import json, hashlib, sklearn
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from validate_regimes import MARKET, features, pairs, StandardScaler, GaussianMixture, RandomForestClassifier
root=Path(__file__).resolve().parents[1]/"data"
raw=pd.read_csv(root/'merged_cleaned_dataset.csv')
panel=features(raw)
df=pd.read_csv(root/'gmm_predictions.csv').sort_values(['country','date'])
df['date']=pd.to_datetime(df.date)
print('missing dates',df.date.isna().sum())
cols=['bond_dev','cds_dev','deficit_dev']
x=StandardScaler().fit(df[cols])
df['next']=df.groupby('country').regime.shift(-1)
df['gap']=df.groupby('country').date.shift(-1)
d=df.dropna(subset=['next'])
a=x.transform(d[cols])
b=d.next.to_numpy(int)
original=[]
for tr,te in TimeSeriesSplit(n_splits=5).split(a):
    m=RandomForestClassifier(random_state=42).fit(a[tr],b[tr])
    original.append([int((m.predict(a[te])==b[te]).sum()),len(te),d.iloc[tr].date.max(),d.iloc[te].date.min(),int((d.iloc[te].regime==b[te]).sum())])
print("legacy correct, n, train end, test start, persistence",original)
print("non-monthly",int((pd.to_datetime(d.gap).dt.to_period('M')!=pd.to_datetime(d.date).dt.to_period('M')+1).sum()),"of",len(d))
print("raw",len(raw),"complete",len(raw.dropna()),"eligible",len(panel),"countries",panel.country.nunique())
print("versions",pd.__version__,np.__version__,sklearn.__version__)
for f in sorted(root.glob('merged*csv')):
    print(f.name,hashlib.sha256(f.read_bytes()).hexdigest())
def metrics(y,p):
    c=p.argmax(1)
    report=classification_report(y,c,labels=range(4),output_dict=True,zero_division=0)
    confidence=p.max(1)
    bins=np.minimum((confidence*10).astype(int),9)
    ece=sum(abs(((y==c)[bins==i]-confidence[bins==i]).sum()) for i in range(10))/len(y)
    return dict(n=len(y),correct=int((y==c).sum()),balanced=report['macro avg']['recall'],macroF1=report['macro avg']['f1-score'],brier=float(((p-np.eye(4)[y])**2).sum(1).mean()),ece=float(ece),matrix=confusion_matrix(y,c,labels=range(4)).tolist(),classes=[report[str(i)] for i in range(4)])
data=pairs(panel)
output={}
for hold in [False,True]:
    countries=sorted(panel.country.unique())[::4] if hold else []
    for year in range(2014,2019):
        start=pd.Period(str(year)+'-01','M')
        hist=panel.loc[(panel.month<start)&~panel.country.isin(countries),MARKET].to_numpy()
        train=data[(data.month+1<start)&~data.country.isin(countries)]
        test=data[(data.month+1>=start)&(data.month+1<start+12)]
        if hold:test=test[test.country.isin(countries)]
        assert train.month.max()+1<start and (not hold or set(train.country).isdisjoint(test.country))
        scale=StandardScaler().fit(hist)
        mix=GaussianMixture(n_components=4,random_state=42,reg_covar=1e-4).fit(scale.transform(hist))
        def xy(z):
            return scale.transform(z[MARKET].to_numpy()),mix.predict(scale.transform(z[[c+'_next' for c in MARKET]].to_numpy()))
        X,Y=xy(train)
        A,B=xy(test)
        ps={'majority':np.eye(4)[np.full(len(B),np.bincount(Y).argmax())],'persist':np.eye(4)[mix.predict(A)],'prior':np.tile(np.bincount(Y,minlength=4)/len(Y),(len(B),1))}
        for name,model in [('forest',RandomForestClassifier(n_estimators=100,random_state=42)),('logit',LogisticRegression(max_iter=1000))]:
            model.fit(X,Y)
            ps[name]=model.predict_proba(A)@np.eye(4)[model.classes_]
        output[str(year)+('-transfer' if hold else '')]=dict(countries=sorted(test.country.unique()),train=len(train),centres=mix.means_.tolist(),scores={k:metrics(B,p) for k,p in ps.items()})
    for key in ps:
        rows=[v['scores'][key] for k,v in output.items() if ('transfer' in k)==hold]
        print('transfer' if hold else 'time',key,sum(i['correct'] for i in rows),sum(i['n'] for i in rows),*[round(np.mean([i[k] for i in rows]),4) for k in ['balanced','macroF1','brier','ece']])
Path('fold-metrics.json').write_text(json.dumps(output,indent=2,default=str)+'\n',encoding='utf8')
