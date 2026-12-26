from joint_panel_diagnose18 import *
from joint_panel_decision18 import *
def pilot():
 a,index,original=inputs0()
 card=jsonread(D/'first_study/local.json')
 assert sha(D/'first_study/local.npz')==card['header']
 item=read(D/'first_study/local.npz')
 params=(*a[:4],item['original'],item['solo'],*a[5:])
 new=forecast(*params)
 forecasts={**{k:original[k]for k in ('early_dual','sure_dual_agree','historical')},**new}
 evidence,y=labels(True)
 panels=[pack_panel(k,scope,evidence,y,index)for k,scope in [('offaxis','identity'),('offaxis','no_leader'),('supported_late','identity')]]
 for k,q in forecasts.items():
  a,b,c=[accuracy(d,q).measures for d in panels]
  print('%16s'%k,'%.5f'%a['map10'],a['A'],a['W'],a['targets'],'%.5f'%b['map10'],'%.5f'%c['map10'],c['A'],c['W'],c['targets'],flush=True)
if __name__=='__main__':pilot()
