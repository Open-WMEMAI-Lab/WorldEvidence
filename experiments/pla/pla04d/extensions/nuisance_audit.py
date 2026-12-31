import numpy as np,json
from factorial import getdata
from generate import ROOT,table
d={(int(i['seed']),str(i['cell'])):i for i in getdata()}
result={}
for a,b in [('00','10'),('01','11'),('00','01'),('10','11')]:
    stats={}
    for k in ['obs','px','pw','pp','x','w','peak']:
        dif=np.stack([abs(table(d[(s,a)])[k]-table(d[(s,b)])[k]) for s in range(452000,452024)])
        stats[k]=dict(max=float(dif.max()),mean=float(dif.mean()),unit='mixed m/N' if k=='obs' else ('m' if k in ['px','x'] else 'J' if k in ['pw','w'] else 'N'))
    result[a+'_'+b]=stats
(ROOT/'nuisance_audit.json').write_text(json.dumps(result,indent=2)+'\n')
