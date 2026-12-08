import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
with (ROOT/'results/training_log.csv').open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
epochs=[int(r['epoch']) for r in rows];train=[float(r['train_loss']) for r in rows];val=[float(r['val_loss']) for r in rows]
best=min(range(len(rows)),key=lambda i:val[i])
fig,ax=plt.subplots(figsize=(7,4))
ax.plot(epochs,train,'o-',color='#233B50',label='Training loss',markersize=3)
ax.plot(epochs,val,'s-',color='#b76a20',label='Validation loss',markersize=3)
ax.axvline(epochs[best],ls='--',lw=1,color='#777777',label=f'Best validation: epoch {epochs[best]}')
ax.scatter([epochs[-1]],[train[-1]],marker='x',s=45,color='black',label=f'Logged run ends: epoch {epochs[-1]}',zorder=5)
ax.set(xlabel='Epoch',ylabel='Loss reported by the group',title='Training and validation loss')
ax.set_xticks([1,5,10,15,20]);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',color='#dddddd',lw=.5);ax.legend(frameon=False);fig.tight_layout();fig.savefig(ROOT/'results/training_loss.png',dpi=180);plt.close(fig)
print('Saved results/training_loss.png from the supplied log; training was not rerun.')
