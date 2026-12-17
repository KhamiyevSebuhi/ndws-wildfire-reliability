"""One uninterrupted epoch 20 from the launcher's preserved epoch 19 state."""
from .score import *
def main():
 start=time.monotonic()
 h=checkpoint(U/'e19.pt');c=h['config']
 net=model();opt=tr.build_optimizer(net,c)
 net.load_state_dict(h['model']);p,y=val(net)
 e19=tr.compute_metrics(p,y)['auc_pr'];assert abs(e19-h['history'][-1]['val']['auc_pr'])<1e-9
 expected=read(archive(True)/'metrics.json')['history'][19]
 assert mat(batches(c,20)[:683])==read(U/'F2_42/config.json')['sampler']
 restore(net,opt,h)
 def capture(opt,args,kwargs):
  steps=int(next(iter(opt.state.values()))['step'])
  if steps==14040:atomic(U/'duplicate_fork.pt',lambda f:torch.save(net.state_dict(),f))
 opt.register_step_post_hook(capture)
 live('recheck',time.monotonic()-start)
 loss=tr.train_epoch(net,loaders(c,20)['train'],opt,device,False,tr.masked_focal)
 p,y=val(net);e20=tr.compute_metrics(p,y)['auc_pr']
 net.load_state_dict(checkpoint(U/'duplicate_fork.pt'))
 q,_=val(net);z=measure(q,get('val')[0],y);ref=np.load(U/'F2_42/val_pred.npy')
 delta=np.abs(q-ref)
 result=dict(epoch19=e19,epoch20=e20,expected20=expected['val']['auc_pr'],loss=loss,expected_loss=expected['train_loss'],fork_ap=z['ap'],fork_new=z['new_ap'],mean_abs=delta.mean(),max_abs=delta.max(),determinism=torch.are_deterministic_algorithms_enabled())
 save(R/'fork_check.json',result);live('recheck',time.monotonic()-start);print(result,flush=True)
if __name__=='__main__':main()
