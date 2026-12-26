from joint_panel_diagnose18 import *
def partition(sure,early,known,d,b,peers,sim):
 v=d['joint_gate'];strength=v[:,3]
 new=~known[early[:,0]]
 c0=~known[sure[:,0]]
 edu=(early==d['joint'][:,0,None]).argmax(1)
 inlist=(early==d['joint'][:,0,None]).any(1)
 rank=np.where(inlist,edu,12)
 return {'state':new.astype(int)+c0.astype(int)*2,
         'direct_slot':known[early].sum(1),'direct_credit':np.digitize(strength,[-3.2,-2.8,-2.1,-1.3,-.8,0.,.6]),
         'direct_position':rank,'sim':np.digitize(sim.max(1),[.34,.44,.56,.65,.72,.8,.9]),
         'direct_margin':np.digitize(v[:,1],[.2,.55,.9,1.3,1.8,2.8,4.8])}
def check():
 a,ix,all_orders=inputs0()
 rows=partition(*a)
 meta,y=labels(True)
 subjects=[pack_panel(k,'identity',meta,y,ix)for k in DEV]
 m=[]
 for d in subjects:
  parts=[]
  for v in a[:2]:
   x=accuracy(d,v).ap
   z=np.zeros(len(ix));z[d.eligible[d.valid]]=x/len(x)
   parts.append(z)
  m.append(parts[1]-parts[0])
 for tag,record in rows.items():
  print(tag)
  for z in np.unique(record):
   i=record==z
   print(z,int(i.sum()),*[round(1000*diff[i].sum(),2)for diff in m])
if __name__=='__main__':check()
