"""Scalar reference for the exact expected-AP optimization in ap_subset22.cpp.

Ordered IDs 0..9 are incumbent entries. Later IDs are additional options.
The solver accepts a fixed set of positions and a cost per slot and target.
For easier auditing, this implementation uses only the standard library.
"""
import itertools,math,random

def utility(order,mass,links,cost):
    return sum((mass[j]+sum(links[i][j]for i in order[:k]))/(k+1.)-cost[k][j]
        for k,j in enumerate(order))

def issue(mass,links,fixed,cost):
    """Return a ten-item order and its improvement over the original list."""
    n=len(mass)
    if not (10<=n<=14 and len(fixed)==len(cost)==10 and fixed[0]):
        raise ValueError('Expected ten positions with a protected first position, and at most four extra candidates')
    if len(links)!=n or any(len(v)!=n for v in [*cost,*links]):
        raise ValueError('Input dimensions do not match')
    if any(not math.isfinite(v)for row in [mass,*links,*cost]for v in row):
        raise ValueError('Inputs must be finite')
    if any(abs(links[i][j]-links[j][i])>1.e-7 for i,j in itertools.combinations(range(n),2)):
        raise ValueError('Co-active mass must be symmetric')
    incumbent=list(range(10))
    movable=[i for i in incumbent if not fixed[i]]
    frozen=[i for i in incumbent if fixed[i]]
    eligible=movable+list(range(10,n))
    if not movable:return incumbent,0.
    baseline=utility(incumbent,mass,links,cost)
    # For each selected subset, retain the highest-utility assignment.
    # Fixed-position pair terms are counted here at the later position.
    state={0:(0.,0,())}
    for position in movable:
        nxt={}
        for subset,(prior,changes,order)in sorted(state.items()):
            for i,j in enumerate(eligible):
                flag=1<<i
                if subset&flag:continue
                new=subset|flag
                contribution=(mass[j]+sum(links[j][k]for k in order))/(position+1.)
                contribution+=sum(links[j][k]/(max(position,k)+1.)for k in frozen)
                value=prior+contribution-cost[position][j]
                count=changes+(position!=j)
                if new in nxt:
                    x,m,p=nxt[new]
                    if value<x-1.e-13:continue
                    if abs(value-x)<=1.e-13 and (count>m or(count==m and j>p[-1])):continue
                nxt[new]=value,count,order+(j,)
        state=nxt
    best=-math.inf;changes=11
    for key,(value,count,path)in sorted(state.items()):
        if value>best+1.e-13 or (abs(value-best)<=1.e-13 and count<changes):
            best=value;changes=count;solution=path
    result=incumbent[:]
    for slot,chosen in zip(movable,solution):result[slot]=chosen
    return result,utility(result,mass,links,cost)-baseline

def validate():
    rng=random.Random(3052)
    tests=0
    for n in (10,12,14):
        for unlocked in range(6):
            slots=sorted(rng.sample(range(1,10),unlocked))
            fixed=[k not in slots for k in range(10)]
            for response in [False,True]:
                y=[rng.random()<.37 for k in range(n)]
                den=max(1,sum(y))
                a=[v/den if response else rng.uniform(-.3,.9)for v in y]
                b=[[0.]*n for _ in range(n)]
                for i,j in itertools.combinations(range(n),2):b[i][j]=b[j][i]=y[i]*y[j]/den if response else rng.random()
                fee=[[0. if response else rng.random()for i in range(n)]for k in range(10)]
                answer,gain=issue(a,b,fixed,fee)
                old=list(range(10))
                assert len(set(answer))==10 and all(answer[i]==i for i in old if fixed[i])
                best=-math.inf
                for combination in itertools.permutations(slots+list(range(10,n)),unlocked):
                    rank=old[:]
                    for i,j in zip(slots,combination):rank[i]=j
                    score=utility(rank,a,b,fee)
                    if response:
                        flags=[y[j]for j in rank]
                        expected=sum(sum(flags[:j+1])/(j+1.)for j in old if flags[j])/den
                        assert abs(score-expected)<1.e-12
                    best=max(best,score)
                    tests+=1
                assert abs(gain-best+utility(old,a,b,fee))<1.e-10
                assert abs(utility(answer,a,b,fee)-best)<1.e-10
    return tests
if __name__=='__main__':print('Verified assignments',validate())
