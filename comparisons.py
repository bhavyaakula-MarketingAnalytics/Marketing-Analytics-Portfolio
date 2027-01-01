from pathlib import Path
import numpy as np,pandas as pd
d=pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "hillstrom.csv")
for m in ['visit','conversion','spend']:
    a,b=d[d.segment=='Mens E-Mail'][m],d[d.segment=='Womens E-Mail'][m]
    diff=a.mean()-b.mean();h=1.96*np.sqrt(a.var()/len(a)+b.var()/len(b));print('mens-womens',m,round(diff,4),round(diff-h,4),round(diff+h,4))
def lf(x): return x[x.segment=='Womens E-Mail'].visit.mean()-x[x.segment=='No E-Mail'].visit.mean()
w=d[d.womens==1];share=(d.womens==1).mean()
print('share',round(share,4),'lift in buyers',round(lf(w),4),'lift all',round(lf(d),4),'nonbuyers',round(lf(d[d.womens==0]),4),'kept',round(share*lf(w)/lf(d),4))
