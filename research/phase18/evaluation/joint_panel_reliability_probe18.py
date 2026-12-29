from joint_panel_diagnose18 import *
from joint_panel_reliability18 import tune as compete
def run(args):
 predictions={}
 for lo in range(0,len(args[0]),1024):
  ix=slice(lo,lo+1024)
  small=[v[ix]for v in (args[0],args[1])]
  small.append(args[2]);small+=[{k:v[ix]for k,v in z.items()}for z in args[3:5]]
  small+= [args[5][ix],args[6][ix]]
  choices=compete(*small)
  for k,v in choices.items():predictions.setdefault(k,[]).append(v)
 return {k:np.concatenate(v)for k,v in predictions.items()}
def pilot():
 args,ix,original=inputs0()
 forecast=run(args)
 evidence,y=labels(True)
 panels=[pack_panel(k,scope,evidence,y,ix)for k,scope in [('offaxis','identity'),('offaxis','no_leader'),('supported_late','identity')]]
 for k,q in {**{k:original[k]for k in ('early_dual','sure_dual_agree','historical')},**forecast}.items():
  a,b,c=[accuracy(d,q).measures for d in panels]
  print('%16s'%k,'%.5f'%a['map10'],a['A'],a['W'],a['targets'],'%.5f'%b['map10'],'%.5f'%c['map10'],c['A'],c['W'],c['targets'],flush=True)
if __name__=='__main__':pilot()
