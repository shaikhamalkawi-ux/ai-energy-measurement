"""R06: continuous common clock shift and stable gain, piecewise-affine cells.
Exact rational verification of LP bounds via protected R05 helpers.
Unknown per-read jitter, time-varying gain and unknown kernel shape are not modeled.
"""
from fractions import Fraction as F
from itertools import product
from heapq import heappush, heappop
from gain_span_r05 import q,dot,valid,upper,proposal

def val(a,t): return a[0]+a[1]*t
def neg(a): return [-v for v in a]
def row(n,coeff):
    a=[F(0)]*n
    for i,v in coeff.items(): a[i]=q(v)
    return a
def add(A,b,a,z=0): A.append(a); b.append(q(z))
class ShiftModel:
    def __init__(self,bands,target,spans,shift,gl=1,gh=1):
        self.bands=[tuple(map(q,b)) for b in bands]
        self.target=tuple(map(q,target))
        self.spans=[tuple(map(q,s)) for s in spans]
        self.shift=tuple(map(q,shift));self.gl=q(gl);self.gh=q(gh)
        l,u=self.shift;s,e=self.target
        assert l<=u and s<e and 0<self.gl<=self.gh
        assert all(a<b and 0<=p<=P for a,b,p,P in self.bands)
        assert all(self.bands[i][1]==self.bands[i+1][0] for i in range(len(self.bands)-1))
        start,end=self.bands[0][0],self.bands[-1][1]
        assert start<=s<e<=end and all(a<b and d>=0 and start<=a+l and b+u<=end for a,b,d in self.spans)
        self.fixed=sorted(set([s,e]+[v for a,b,p,P in self.bands for v in [a,b]]))
        self.moving=sorted(set(v for a,b,d in self.spans for v in [a,b]))
        cuts=sorted(set([l,u]+[t-v for t in self.fixed for v in self.moving if l<t-v<u]))
        self.regions=list(zip(cuts,cuts[1:])) or [(l,u)]
        self.cells=[self.make_region(L,U) for L,U in self.regions]
        self.A=sum((max(F(0),min(e,b)-max(s,a))*p for a,b,p,P in self.bands),F(0))
        self.B=sum((max(F(0),min(e,b)-max(s,a))*P for a,b,p,P in self.bands),F(0))
    def record(self): return dict(bands=self.bands,target=self.target,spans=self.spans,shift=self.shift,gl=self.gl,gh=self.gh)
    @property
    def ratio(self): return self.gh/self.gl
    def make_region(self,L,U):
        m=(L+U)/2
        nodes=sorted(set([(a,F(0)) for a in self.fixed]+[(a,F(1)) for a in self.moving]),key=lambda x:(val(x,m),x))
        pos={v:i for i,v in enumerate(nodes)}
        c=[];ms=[];cell=[]
        for i,(v,w) in enumerate(zip(nodes,nodes[1:])):
            d=(w[0]-v[0],w[1]-v[1]); assert min(val(d,L),val(d,U))>=0
            mid=(val(v,m)+val(w,m))/2
            p,P=next((p,P) for a,b,p,P in self.bands if a<=mid<=b)
            cell.append((d[0],d[1],p,P))
        s,e=self.target
        c=[F(pos[(s,F(0))]<=i<pos[(e,F(0))]) for i in range(len(cell))]
        for a,b,d in self.spans: ms.append([F(pos[(a,F(1))]<=i<pos[(b,F(1))]) for i in range(len(cell))])
        return (L,U,cell,c,ms)
    def posterior_poly(self,i,y):
        L,U,cs,c,ms=self.cells[i]; n=len(cs); N=n+2;A=[];b=[];box=[]
        for j,(a,t,p,P) in enumerate(cs):
            box.append((p*min(a+t*L,a+t*U),P*max(a+t*L,a+t*U)))
            add(A,b,row(N,{j:1,n:-P*t}),P*a)
            add(A,b,row(N,{j:-1,n:p*t}),-p*a)
        box += [(L,U),(1/self.gh,1/self.gl)]
        for m,(_,_,d),yy in zip(ms,self.spans,map(q,y)):
            add(A,b,m+[F(0),-(yy+d)])
            add(A,b,neg(m)+[F(0),yy-d])
        return A,b,box,c+[F(0),F(0)]
    def pair_poly(self,i,j,Lr,Ur):
        L,U,cs,c,ms=self.cells[i]; V,W,ds,d,ns=self.cells[j]
        n,k=len(cs),len(ds); off=n+1; wid=off+k; rid=wid+1; N=rid+1;A=[];b=[];box=[]
        for aidx,(a,t,p,P) in enumerate(cs):
            box.append((p*min(a+t*L,a+t*U),P*max(a+t*L,a+t*U)))
            add(A,b,row(N,{aidx:1,n:-P*t}),P*a)
            add(A,b,row(N,{aidx:-1,n:p*t}),-p*a)
        box.append((L,U))
        for idx,(a,t,p,P) in enumerate(ds):
            box.append((Lr*p*min(a+t*V,a+t*W),Ur*P*max(a+t*V,a+t*W)))
            add(A,b,row(N,{off+idx:1,rid:-P*a,wid:-P*t}))
            add(A,b,row(N,{off+idx:-1,rid:p*a,wid:p*t}))
        pr=[r*t for r,t in product([Lr,Ur],[V,W])]
        box.extend([(min(pr),max(pr)),(Lr,Ur)])
        add(A,b,row(N,{wid:1,rid:-W})); add(A,b,row(N,{wid:-1,rid:V}))
        for m,mm,(_,_,err) in zip(ms,ns,self.spans):
            a=m+[F(0)]+neg(mm)+[F(0),F(0)]
            add(A,b,a,2*err/self.gl);add(A,b,neg(a),2*err/self.gl)
        X=c+[F(0)]*(k+3); Z=[F(0)]*(n+1)+d+[F(0),F(0)]
        return A,b,box,X,Z
    def pair_value(self,i,j,w):
        A,b,box,X,Z=self.pair_poly(i,j,F(1),self.ratio)
        assert valid(w,A,b,box)
        return abs(dot(X,w)-dot(Z,w)/w[-1])
    def pair_objectives(self,i,j,L,U):
        A,b,box,X,Z=self.pair_poly(i,j,L,U)
        return A,b,box,[ [x-z/U for x,z in zip(X,Z)], [z/L-x for x,z in zip(X,Z)] ]

def pack_solution(sol):
    return {"dual":sol["lambda"],"witness":sol["witness"]}

def verify_posterior(m,y,cert):
    assert len(y)==len(m.spans) and len(cert)==len(m.regions)
    outer=[]; witnesses=[]
    for i,rec in enumerate(cert):
        A,b,box,c=m.posterior_poly(i,y)
        if "empty" in rec:
            assert upper([F(0)]*len(c),A,b,box,list(map(q,rec["empty"])))<0;continue
        bounds=[]
        for cc,key in [(c,"max"),(neg(c),"negmin")]:
            rr=rec[key];ub=upper(cc,A,b,box,list(map(q,rr["dual"])))
            if rr["witness"] is not None:
                w=list(map(q,rr["witness"]));assert valid(w,A,b,box)
                witnesses.append(dot(c,w));assert dot(cc,w)<=ub
            bounds.append(ub)
        lo,hi=max(m.A,-bounds[1]),min(m.B,bounds[0])
        assert lo<=hi
        outer.append((lo,hi))
    if not outer:return {"status":"inconsistent"}
    L=min(x[0] for x in outer);U=max(x[1] for x in outer)
    return dict(status="bounded" if witnesses else "outer_only",lower=L,upper=U,
        min_witness=min(witnesses) if witnesses else None,max_witness=max(witnesses) if witnesses else None,
        exact=bool(witnesses and min(witnesses)==L and max(witnesses)==U))

def posterior(m,y):
    cert=[]
    for i in range(len(m.regions)):
        A,b,box,c=m.posterior_poly(i,y);r=proposal(c,A,b,box)
        if r["status"]=="empty":cert.append({"empty":r["lambda"]});continue
        s=proposal(neg(c),A,b,box)
        if s["status"]=="empty":cert.append({"empty":s["lambda"]});continue
        cert.append({"max":pack_solution(r),"negmin":pack_solution(s)})
    return verify_posterior(m,y,cert),cert

def bound_pair(m,i,j,L,U):
    A,b,box,objs=m.pair_objectives(i,j,L,U)
    rec={"L":L,"U":U};duals=[];best=None;lb=F(0);ubs=[]
    for c in objs:
        s=proposal(c,A,b,box)
        if s["status"]=="empty":return {**rec,"empty":s["lambda"]},None,F(-1),F(0)
        duals.append(s["lambda"]);ubs.append(upper(c,A,b,box,s["lambda"]))
        if s["witness"] is not None:
            w=s["witness"];v=m.pair_value(i,j,w)
            if best is None or v>lb:best=w;lb=v
    ub=min(m.B-m.A,max(ubs))
    # For a nonempty set max of the two bounds is nonnegative.
    assert ub>=0 and lb<=ub
    return {**rec,"dual":duals},best,ub,lb

def verify_width(m,cert):
    R=m.ratio; seen=set();ub=F(0);lb=F(0)
    w=cert["witness"]
    if w is not None:lb=m.pair_value(w["i"],w["j"],list(map(q,w["values"])))
    for pair in cert["pairs"]:
        i,j=pair["i"],pair["j"];assert (i,j) not in seen;seen.add((i,j));cur=F(1)
        for cell in pair["cells"]:
            L,U=q(cell["L"]),q(cell["U"]);assert L==cur and L<=U<=R;cur=U
            A,b,box,objs=m.pair_objectives(i,j,L,U)
            if "empty" in cell:
                assert upper([F(0)]*len(box),A,b,box,list(map(q,cell["empty"])))<0
            else:
                assert len(cell["dual"])==2
                u=min(m.B-m.A,max(upper(c,A,b,box,list(map(q,d))) for c,d in zip(objs,cell["dual"])))
                assert u>=0;ub=max(ub,u)
        assert cur==R
    assert seen==set(product(range(len(m.regions)),repeat=2)) and lb<=ub
    return dict(width_lower=lb,width_upper=ub,radius_lower=lb/2,radius_upper=ub/2,gap=ub-lb,
                within_tolerance=ub-lb<=q(cert["tolerance"]),region_pairs=len(seen),
                leaves=sum(len(p["cells"]) for p in cert["pairs"]))

def width(m,tol=F(1,1000),max_splits=300):
    leaves={};heap=[];best=None;lb=F(0);seq=0
    def add_leaf(i,j,L,U):
        nonlocal best,lb,seq
        cell,w,ub,l=bound_pair(m,i,j,L,U)
        if w is not None and (best is None or l>lb):best=dict(i=i,j=j,values=w);lb=l
        seq+=1;leaves[seq]=(i,j,cell)
        if ub>=0:heappush(heap,(-ub,seq))
    for i,j in product(range(len(m.regions)),repeat=2):add_leaf(i,j,F(1),m.ratio)
    splits=0
    while heap and -heap[0][0]-lb>tol and splits<max_splits:
        ne,idx=heappop(heap);i,j,cell=leaves[idx];L,U=cell["L"],cell["U"]
        if L==U:break
        del leaves[idx];M=(L+U)/2;add_leaf(i,j,L,M);add_leaf(i,j,M,U);splits+=1
    groups={}
    for i,j,c in leaves.values():groups.setdefault((i,j),[]).append(c)
    cert={"tolerance":tol,"witness":best,"pairs":[{"i":i,"j":j,"cells":sorted(cs,key=lambda x:(x["L"],x["U"]))} for (i,j),cs in sorted(groups.items())]}
    return verify_width(m,cert),cert
