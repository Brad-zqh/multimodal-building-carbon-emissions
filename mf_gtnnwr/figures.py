"""Reusable plotting primitives; no estimation, smoothing or hidden imputation."""
import numpy as np
from matplotlib import colors
from .colours import BALANCED_CMAP, QuantileNorm

def concentration(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or len(values)==0 or not np.isfinite(values).all() or (values<0).any() or values.sum()<=0:
        raise ValueError('Expected a finite nonnegative vector with positive total.')
    ordered=np.sort(values)
    return np.arange(len(values)+1)/len(values), np.r_[0,ordered.cumsum()/ordered.sum()]

def upper_share(values,fraction):
    values=np.asarray(values,dtype=float);concentration(values)
    if not 0<fraction<=1:raise ValueError('fraction must be in(0,1].')
    n=int(np.ceil(len(values)*fraction))
    return n,float(np.sort(values)[-n:].sum()/values.sum())

def annotated_heatmap(ax,values,row_labels,column_labels,*,norm=None):
    values=np.asarray(values,dtype=float)
    if values.shape!=(len(row_labels),len(column_labels)):raise ValueError('Label dimensions do not match values.')
    finite=np.isfinite(values)
    if not finite.any():raise ValueError('No finite cells.')
    norm=norm if norm is not None else QuantileNorm(values[finite])
    artist=ax.pcolormesh(np.arange(values.shape[1]+1)-.5,np.arange(values.shape[0]+1)-.5,
                        np.ma.masked_invalid(values),cmap=BALANCED_CMAP,norm=norm,
                        edgecolors='white',linewidth=.35,rasterized=False)
    for index in np.ndindex(values.shape):
        v=values[index];rgba=np.asarray(BALANCED_CMAP(norm(v))[:3]) if np.isfinite(v) else np.ones(3)
        linear=np.where(rgba<=.04045,rgba/12.92,((rgba+.055)/1.055)**2.4)
        colour='white' if linear@np.array([.2126,.7152,.0722])<.20 else 'black'
        ax.text(index[1],index[0],f'{v:.2g}' if np.isfinite(v) else 'N/E',ha='center',va='center',color=colour,fontsize=7)
    ax.set(xticks=np.arange(values.shape[1]),xticklabels=column_labels,
           yticks=np.arange(values.shape[0]),yticklabels=row_labels,
           xlim=(-.5,values.shape[1]-.5),ylim=(values.shape[0]-.5,-.5))
    ax.tick_params(length=0,pad=2)
    return artist

def interval_rows(ax,estimate,lower,upper,labels):
    estimate,lower,upper=map(lambda x:np.asarray(x,dtype=float),(estimate,lower,upper))
    if not(estimate.shape==lower.shape==upper.shape==(len(labels),)):raise ValueError('Interval arrays must share one dimension.')
    if not(np.isfinite([estimate,lower,upper]).all() and (lower<=upper).all()):raise ValueError('Invalid intervals.')
    norm=colors.Normalize(min(estimate.min(),-.01),max(estimate.max(),.01))
    for i,(value,lo,hi) in enumerate(zip(estimate,lower,upper)):
        c=BALANCED_CMAP(norm(value));ax.plot([lo,hi],[i,i],c=c,lw=2);ax.scatter(value,i,c=[c],s=22,marker='D',ec='white',lw=.4,zorder=4)
    ax.set(yticks=np.arange(len(labels)),yticklabels=labels,ylim=(len(labels)-.5,-.5))
    ax.tick_params(axis='y',length=0,pad=3);ax.axvline(0,c='#849187',ls=':',lw=.6)

def plot_concentration(ax,series):
    for index,(label,values) in enumerate(series.items()):
        xx,yy=concentration(values);c=BALANCED_CMAP(index/max(1,len(series)-1))
        ax.plot(xx*100,yy*100,c=c,lw=1.5,label=str(label))
    ax.plot([0,100],[0,100],c='#96A199',ls=':',lw=.7)
    ax.set(xlim=(0,100),ylim=(0,100),xlabel='Properties (%)',ylabel='Emissions (%)')
    ax.legend(frameon=False,fontsize=8,loc='upper left')
