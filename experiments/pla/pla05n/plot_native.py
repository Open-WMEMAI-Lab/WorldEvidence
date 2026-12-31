import json,pathlib
import matplotlib.pyplot as plt
import numpy as np
R=pathlib.Path(__file__).resolve().parent
base=json.loads((R/'test_results.json').read_text());repair=json.loads((R/'gain_repair_results.json').read_text())
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","DejaVu Serif"],"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,"pdf.fonttype":42,"grid.color":"#dedede","grid.linewidth":.55})
fig,axs=plt.subplots(1,3,figsize=(7.0,2.5),layout='constrained')
v=base['results'];keys=['matched','swapped','repeated_query']; labels=['Matched','Crossed','Repeat']
colors=['#496a85','#9eb7c8','#ffffff']
for a,field,caption in [(axs[0],'correct_future_rate','(a) Future choice'),(axs[1],'correct_history_rate','(b) History choice')]:
 vals=[100*v[k][field] for k in keys]
 a.bar(np.arange(3),vals,color=colors,edgecolor='#3c4750',linewidth=.7)
 a.set_xticks(range(3),labels,fontsize=8);a.set_ylim(0,100);a.set_ylabel('Accuracy (%)');a.set_title(caption,weight='bold',fontsize=10);a.grid(axis='y');a.set_axisbelow(True)
 for i,y in enumerate(vals):a.text(i,y+1.3,f'{y:.1f}',ha='center',fontsize=8)
 if field=='correct_future_rate':a.axhline(50,color='#777777',ls='--',lw=.7)
a=axs[2];scores=repair['scores']['remaining192']; vals=[scores[m]['latent_response']['normalized_response_error'] for m in ('native','corrected')]
a.bar(np.arange(2),vals,color=['#ffffff','#496a85'],edgecolor='#3c4750',linewidth=.7);a.set_xticks(range(2),['Original','Gain repair'],fontsize=8);a.set_title('(c) Response calibration',fontsize=10,weight='bold');a.set_ylabel('Normalized response error');a.axhline(1,color='#888888',ls='--',lw=.7);a.set_ylim(0,max(1.2,max(vals)*1.2));a.grid(axis='y');a.set_axisbelow(True)
for i,y in enumerate(vals):a.text(i,y+.025,f'{y:.3f}',ha='center',fontsize=8)
fig.savefig(R/'native_results.pdf');fig.savefig(R/'native_results.png',dpi=600)
