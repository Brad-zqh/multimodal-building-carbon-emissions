"""Synthetic illustration only; it is not a published study result."""
from pathlib import Path
import argparse,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mf_gtnnwr.figures import annotated_heatmap,interval_rows,plot_concentration
parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,default=Path('outputs'));args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'})
rng=np.random.default_rng(26);fig,axes=plt.subplots(1,3,figsize=(10,3.0),layout='constrained')
values=rng.normal(size=(6,4));values[1,2]=np.nan
im=annotated_heatmap(axes[0],values,[f'Feature {i+1}'for i in range(6)],[f'Y{i+1}'for i in range(4)]);bar=fig.colorbar(im,ax=axes[0],fraction=.035,pad=.025,label='Illustrative score',ticks=[im.norm.vmin,0,im.norm.vmax]);bar.ax.set_yticklabels([f'{im.norm.vmin:.2g}','0',f'{im.norm.vmax:.2g}'])
interval_rows(axes[1],[-2,-.5,.6,1.7],[-3,-1.5,-.6,.3],[-.5,.5,1.6,3],['Source A','Source B','Source C','Source D']);axes[1].set_xlabel('Illustrative contrast')
plot_concentration(axes[2],{'A':rng.lognormal(size=400),'B':rng.lognormal(sigma=1.5,size=400)})
for i,(a,title) in enumerate(zip(axes,['Annotated heatmap','External row labels','Concentration'])):a.set_title(f'{chr(97+i)}  {title}',loc='left',fontweight='bold',fontsize=9)
fig.suptitle('Synthetic demonstration · no study observations',fontsize=10)
for extension in['pdf','svg','png']:fig.savefig(args.out/f'synthetic_demo.{extension}',dpi=220)
print(args.out.resolve())
