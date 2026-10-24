import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
# (label, local 5-fold OOF/CV, public LB, family, kind) — values from CLAUDE.md submissions table / LEADERBOARD
D = [
 ('V0 baseline', .8421, .894, 'baseline', 'solo'),
 ('DINOv2-S x5', .8486, .915, 'dino-cls', 'solo'),
 ('DINOv2-B x5', .8534, .921, 'dino-cls', 'solo'),
 ('markhor (3D lift)', .8346, .899, 'other', 'solo'),
 ('mangabey (ROI tokens)', .8384, .919, 'other', 'solo'),
 ('window-MIL', .8617, .938, 'wmil', 'solo'),
 ('window-MIL +TTA', .8677, .942, 'wmil', 'tta'),
 ('binturong', .8658, .939, 'wmil', 'solo'),
 ('phascogale', .8699, .941, 'wmil', 'solo'),
 ('bharal', .8688, .939, 'anchored', 'solo'),
 ('bharal-EMA', .8746, .941, 'anchored', 'solo'),
 ('zorse', .8768, .943, 'anchored', 'solo'),
 ('dorcopsis', .8794, .943, 'anchored', 'solo'),
 ('huemul', .8814, .944, 'anchored', 'solo'),
 ('INDRI', .8820, .945, 'anchored', 'solo'),
 ('INDRI k16', .8820, .947, 'anchored', 'tta'),
 ('loris (CoAtNet)', .8777, .947, 'coatnet', 'solo'),
 ('LORIS k16', .8807, .949, 'coatnet', 'tta'),
 ('5-system blend', .8584, .903, 'blend', 'blend'),
 ('bharal+wmil', .8789, .945, 'blend', 'blend'),
 ('3-way same-family', .8834, .946, 'blend', 'blend'),
 ('ZORSE-BLEND', .8817, .947, 'blend', 'blend'),
 ('ZORSE-TRI', .8844, .947, 'blend', 'blend'),
 ('DORCOPSIS-TRI', .8855, .947, 'blend', 'blend'),
 ('INDRI-TRI', .8864, .948, 'blend', 'blend'),
 ('LORIS-TRI', .8848, .949, 'blend', 'blend'),
 ('antechinus blend', .8932, .912, 'blend', 'blend'),
]
COL = {'baseline':'#9aa0a6','dino-cls':'#7cb7ff','other':'#c58af9','wmil':'#ffb74d','anchored':'#34a853','coatnet':'#ea4335','blend':'#fbbc04'}
NAME = {'baseline':'Baseline CNN','dino-cls':'DINOv2 CLS','other':'3D / ROI tokens','wmil':'Window-MIL','anchored':'DINOv2 anchored queries (→ INDRI)','coatnet':'CoAtNet (LORIS)','blend':'Blends'}
MK = {'solo':'o','tta':'D','blend':'*'}

import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
bg='#0f1419'; pane='#151b23'
fig=plt.figure(figsize=(17,9.2),dpi=150); fig.patch.set_facecolor(bg)
gs=fig.add_gridspec(1,2,width_ratios=[1,1.55],wspace=0.13)
axA=fig.add_subplot(gs[0]); axB=fig.add_subplot(gs[1])
def style(ax):
    ax.set_facecolor(pane); ax.grid(color='#26303c',lw=.8); ax.tick_params(colors='#c9d1d9')
    for s_ in ax.spines.values(): s_.set_color('#3a4350')
def diag(ax,x0,x1,lab_x=None,offs=((0.055,':'),(0.0625,'--'),(0.070,':'))):
    xs=np.linspace(x0,x1,50)
    for off,ls in offs:
        ax.plot(xs,xs-off,ls,color='#6b7685',lw=1.1,zorder=1)
        if lab_x is not None:
            ax.text(lab_x,lab_x-off+0.0003,('LB−CV +%.3f'%off) if off!=0.0625 else 'LB−CV +0.063 (typical)',color='#8b949e',fontsize=8.5,ha='left',va='bottom')
def lines(ax,ytxt):
    ax.axvspan(.954,.97,color='#fbbc04',alpha=.07,zorder=0)
    ax.axvline(.954,color='#fbbc04',lw=1.3,alpha=.8); ax.axvline(.956,color='#e8eaed',lw=1,ls='--',alpha=.55)
for ax in (axA,axB): style(ax)
# --- A: overview
for lab,cv,lb,fam,kind in D:
    axA.scatter(lb,cv,s=(170 if kind=='blend' else 70),c=COL[fam],marker=MK[kind],edgecolors='white',linewidths=.6,zorder=3)
diag(axA,.88,.97); lines(axA,.836)
axA.text(.9535,.8335,'medal line\n0.954',color='#fbbc04',fontsize=8.5,ha='right',va='bottom')
for lab,dx,dy in [('V0 baseline',6,-3),('DINOv2-S x5',6,-3),('DINOv2-B x5',6,-3),('markhor (3D lift)',6,-3),('mangabey (ROI tokens)',6,-3),('5-system blend',8,-3),('antechinus blend',8,-12)]:
    r=[d for d in D if d[0]==lab][0]; axA.annotate(lab,(r[2],r[1]),xytext=(dx,dy),textcoords='offset points',color='#ffd666' if r[4]=='blend' else '#e6edf3',fontsize=8.4)
axA.annotate('trained on report text:\nCV high, LB low',(.912,.8932),xytext=(.896,.8865),color='#ff8a80',fontsize=8.4,arrowprops=dict(arrowstyle='->',color='#ff8a80',lw=1))
axA.add_patch(plt.Rectangle((.9365,.8595),.0145,.029,fill=False,ec='#e6edf3',lw=1,ls='--',zorder=4))
axA.text(.9365,.8892,'zoom →',color='#e6edf3',fontsize=8.5,va='bottom')
axA.set_xlim(.889,.962); axA.set_ylim(.832,.897)
axA.set_title('All 5-fold systems submitted',color='#e6edf3',fontsize=12.5,loc='left',pad=8)
axA.set_xlabel('Public LB',color='#e6edf3',fontsize=11.5); axA.set_ylabel('Local CV (5-fold OOF macro AUC)',color='#e6edf3',fontsize=11.5)
# --- B: frontier zoom
Z=[d for d in D if d[2]>=.936 and d[1]>=.8595]
for lab,cv,lb,fam,kind in Z:
    axB.scatter(lb,cv,s=(360 if kind=='blend' else 150),c=COL[fam],marker=MK[kind],edgecolors='white',linewidths=.9,zorder=3)
diag(axB,.93,.97,.9369); lines(axB,.86)
axB.text(.9538,.8885,'silver/bronze line\n711 teams tied at 0.954',color='#fbbc04',fontsize=9,ha='right',va='top')
axB.text(.9563,.8835,'best public\nnotebook\n0.956',color='#e8eaed',fontsize=9,ha='left',va='top',alpha=.85)
LB={'window-MIL':(-62,-4),'window-MIL +TTA':(10,-4),'binturong':(-64,-4),'bharal':(-44,6),'phascogale':(10,-4),'bharal-EMA':(12,-4),
    'zorse':(-44,-4),'dorcopsis':(-68,-4),'huemul':(-56,8),'INDRI':(-16,14),'INDRI k16':(12,-4),'loris (CoAtNet)':(10,-14),'LORIS k16':(12,-4),
    'bharal+wmil':(14,-4),'3-way same-family':(-128,-4),'ZORSE-BLEND':(150,-40),'ZORSE-TRI':(150,-12),'DORCOPSIS-TRI':(-104,2),'INDRI-TRI':(-74,10),'LORIS-TRI':(12,2)}
for lab,cv,lb,fam,kind in Z:
    dx,dy=LB.get(lab,(8,4)); axB.annotate(lab,(lb,cv),xytext=(dx,dy),textcoords='offset points',
        color='#ffd666' if kind=='blend' else '#e6edf3',fontsize=9.6,
        arrowprops=(dict(arrowstyle='-',color='#ffd666',lw=.7,alpha=.7) if lab in ('ZORSE-TRI','ZORSE-BLEND') else None),fontweight=('bold' if lab in ('INDRI','INDRI k16','LORIS k16','LORIS-TRI','INDRI-TRI') else 'normal'))
axB.annotate('',xy=(.9468,.8820),xytext=(.9452,.8820),arrowprops=dict(arrowstyle='->',color='#34a853',lw=1.8))
axB.annotate('',xy=(.9488,.8805),xytext=(.9472,.8779),arrowprops=dict(arrowstyle='->',color='#ea4335',lw=1.8))
axB.text(.9375,.8603,'arrows: same weights, read with 16 eval windows instead of 6 (+0.002 LB each)',color='#8b949e',fontsize=8.8)
axB.set_xlim(.9365,.9590); axB.set_ylim(.8595,.8885)
axB.set_title('The frontier — what moves the LB',color='#e6edf3',fontsize=12.5,loc='left',pad=8)
axB.set_xlabel('Public LB  (macro AUC, radiologist labels)',color='#e6edf3',fontsize=11.5)
h=[Line2D([0],[0],marker='o',color='none',markerfacecolor=COL[k],markeredgecolor='white',markersize=9,label=NAME[k]) for k in COL]
h+=[Line2D([0],[0],marker='D',color='none',markerfacecolor='#8b949e',markeredgecolor='white',markersize=8,label='16 eval windows / TTA'),
    Line2D([0],[0],marker='*',color='none',markerfacecolor='#8b949e',markeredgecolor='white',markersize=14,label='blend')]
axB.legend(handles=h,loc='lower right',frameon=True,fontsize=8.6,facecolor=bg,edgecolor='#3a4350',labelcolor='#e6edf3')
fig.suptitle('Kakapo — local CV vs public LB',color='white',fontsize=19,fontweight='bold',x=.05,ha='left',y=.985)
fig.text(.05,.928,'Every system lies near a diagonal of constant offset, LB ≈ CV + 0.06…0.07 (dashed). Gaining CV only pays if the offset holds; '
         'the CoAtNet family (red) transfers ~+0.006 more than DINOv2 per CV point.',color='#8b949e',fontsize=10.5)
fig.text(.05,.012,'Source: CLAUDE.md submissions table, 2026-10-12. CV = 5-fold report-hash OOF (rank-pooled). k16 points use the k6 OOF except LORIS k16 (k16 OOF 0.8807). Single-fold probes omitted.',
         color='#6e7681',fontsize=8.3)
fig.subplots_adjust(left=.05,right=.985,top=.88,bottom=.09)
out='docs/figs/cv_vs_lb_2026-10-12.png'; fig.savefig(out,facecolor=bg); print(out)
