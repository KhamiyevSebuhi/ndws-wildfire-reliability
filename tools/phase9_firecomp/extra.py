from .diagnostics import *
from . import benchmark
def main():
 x,y=get('val')
 inp=torch.tensor(data.normalize(x,data.load_stats(N)),device=device)
 out=[];pairs=[]
 for k in ['Ubase','Utransfer']:
  names=[f'{k}_{s}' for s in (42,43,44)]
  for name in names:
   net,_=network(name)
   for group,idx in dict(intact=[],weather=list(range(1,7)),terrain=[0,9],vegetation_drought=[7,8,10],environment=list(range(11)),previous=[11]).items():
    q=inp.clone();q[:,idx]=0
    p=predict(net,q)
    if not idx:assert np.array_equal(p,getp(name))
    out.append(dict(name=name,intervention=group,ap=rank(p,y)['ap'],new_ap=rank(p,y,x[:,11]==0)['ap']))
  for left,right in itertools.combinations(names,2):
   u,w=getp(left),getp(right);i,j=alert(u,y),alert(w,y);pos=y==1
   pairs.append(dict(left=left,right=right,correlation=np.corrcoef(u[y!=-1],w[y!=-1])[0,1],alerts_disagree=int((i!=j).sum()),only_left=int((i&~j&pos).sum()),only_right=int((j&~i&pos).sum())))
 table(R/'u_environment.csv',out);table(R/'u_pairs.csv',pairs)
if __name__=='__main__':main()
