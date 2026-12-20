"""Fixed diagnostic slices and ensemble comparisons, no calibration fit."""
from .score import *
from tools.phase8_multistream.common import OLD,alert
from scipy.ndimage import distance_transform_edt
def getp(name):
 if name.startswith('hist'):path=OLD/'replay'/f'phase4_unet_focal_fp32_seed{name[-2:]}.npy'
 elif name in ('density','direct'):
  path=OLD/('confirm_P2_density_bce3_constant_42' if name=='density' else 'ablate_P1_direct_bce3_constant_42')/'pred.npy'
 elif name.endswith(('_terminal','_best')):path=U/(name+'.npy')
 else:path=U/name/'val_pred.npy'
 p=np.load(path,mmap_mode='r')
 assert p.dtype=='f4'
 return p
def regions(x,y):
 prev=x[:,11];new=(prev==0)&(y!=-1)
 d=np.stack([distance_transform_edt(v!=1) if (v==1).any() else np.full((64,64),np.inf) for v in prev]).astype('f4')
 center=np.zeros((64,64),bool);center[16:48,16:48]=True
 close=d<=np.float32(np.sqrt(2))
 far=(d>5)&np.isfinite(d)
 return dict(all=y!=-1,new=new,previous=prev==1,unknown=prev==-1,center=new&center,outside=new&~center,
  adjacent=new&close,middle=new&~close&(d<=5),far=new&far,outside_far=new&~center&far,no_source=new&np.isinf(d),small=(y==1).sum((1,2))[:,None,None]<=19)
def spatial():
 x,y=get('val')
 output=[]
 for subset,ix in [('all',slice(None)),('assessment',np.sort(np.random.default_rng(2026).permutation(len(y))[:len(y)//3]))]:
  vx,vy=x[ix],y[ix];scope=regions(vx,vy)
  for name in ['F0_42_best','F1_42_best','F0_42_terminal','F2_42','F3_42','Ubase_42','Utransfer_42','hist42']:
   p=getp(name)[ix]
   for b in [.005,.01,.02]:
    a=allocation(p,vy!=-1,b)
    for k,m in scope.items():
     v=m&(vy!=-1);pos=(vy==1)&v;n=int(pos.sum())
     hits=float(a[pos].sum(dtype='f8'));alarms=float(a[v].sum(dtype='f8'))
     ap=rank(p,vy,v)['ap'] if b==.01 and n else None
     output.append(dict(subset=subset,name=name,region=k,budget=b,ap=ap,n=n,alerts=alarms,hits=hits,
           recall=hits/n if n else None,precision=hits/alarms if alarms else None))
 table(R/'spatial.csv',output,True)
sets={'historical':['hist42','hist43','hist44'],'trio':['hist42','density','direct'],'paired':['hist42','density'],'both_A1':['F0_42_best','F1_42_best'],'historical_F1':['hist42','hist43','hist44','F1_42_best']}
def ensembles():
 x,y=get('val');v=y!=-1;out=[];pairs={}
 for k,names in sets.items():
  a=[getp(n) for n in names]
  p=(np.mean(a[:3],0)+a[3])*.5 if len(a)==4 else np.mean(a,0)
  z=measure(p,x,y)
  if k=='trio':assert abs(z['ap']-.3293420969616597)<1e-8
  out.append(dict(group=k,passes=len(a),**z))
  for i,j in itertools.combinations(range(len(a)),2):
   pair=names[i],names[j]
   if pair in pairs:continue
   u,w=a[i],a[j];left,right=alert(u,y),alert(w,y);pos=y==1
   pairs[pair]=dict(left=pair[0],right=pair[1],correlation=np.corrcoef(u[v],w[v])[0,1],alerts_disagree=int((left!=right).sum()),only_left=int((left&~right&pos).sum()),only_right=int((right&~left&pos).sum()),both=int((left&right&pos).sum()))
 table(R/'ensemble.csv',out,True);table(R/'complementarity.csv',list(pairs.values()),True)
def network(name):
 if name.startswith('F0'):net=model();path=original(42)/('best.pt' if 'best' in name else 'last.pt')
 elif name.startswith('F1'):net=model();path=archive(True)/'best.pt'
 elif name.startswith('hist'):net=UNET().cuda();path=ROOT/'runs'/f'phase4_unet_focal_fp32_seed{name[-2:]}'/'best.pt'
 elif name in ('density','direct'):
  if name=='density':
   from tools.phase7_feature_ablation.models import build
   net=build(name).cuda()
  else:
   from tools.phase7_feature_ablation.direct import Direct
   net=Direct().cuda()
  path=OLD/('confirm_P2_density_bce3_constant_42' if name=='density' else 'ablate_P1_direct_bce3_constant_42')/'last.pt'
 else:
  net=UNET().cuda() if name.startswith('U') else model()
  path=U/name/'terminal.pt'
 state=checkpoint(path)
 if path.name=='last.pt':state=state['model'] if 'model' in state else state['net']
 net.load_state_dict(state)
 return net.eval(),path
def environment():
 x,y=get('val')
 inp=torch.tensor(data.normalize(x,data.load_stats(N)),device=device)
 out=[];grad=[]
 for name in ['F0_42_best','F1_42_best','F0_42_terminal','F2_42','F3_42','Ubase_42','Utransfer_42']:
  net,_=network(name)
  ref=getp(name)
  for group,idx in dict(intact=[],weather=list(range(1,7)),terrain=[0,9],vegetation_drought=[7,8,10],environment=list(range(11)),previous=[11]).items():
   q=inp.clone();q[:,idx]=0
   p=predict(net,q)
   shift=np.abs(ref-p)
   if not idx:assert shift.max()<1e-5
   out.append(dict(name=name,intervention=group,mae=float(shift[y!=-1].mean()),ap=rank(p,y)['ap'],new_ap=rank(p,y,x[:,11]==0)['ap']))
  a,b=get('train')
  for source,start in [('ndws',0),('firecomp',14979)]:
   for i in range(start,start+128,32):
    q=torch.tensor(data.normalize(a[i:i+32],data.load_stats(N)),device=device,requires_grad=True)
    t=torch.tensor(b[i:i+32,None],device=device)
    net.zero_grad();z=net(q);v=t!=-1
    loss=tr.masked_focal(z,(t==1).float(),v)/v.sum()
    loss.backward()
    grad.append(dict(name=name,source=source,start=i,loss=float(loss.detach()),env_grad=float(q.grad[:,:11].norm()),fire_grad=float(q.grad[:,11].norm()),weight_grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),float('inf')))))
 table(R/'neutralization.csv',out,True);table(R/'source_probes.csv',grad,True)
if __name__=='__main__':
 for f in (ensembles,environment,spatial):f();print(f.__name__,flush=True)
