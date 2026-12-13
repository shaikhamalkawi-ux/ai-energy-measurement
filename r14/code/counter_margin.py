"""Exact feasibility and sharp margin certificate under declared two-window contracts.
R14: three freely varying bounded original counter-read errors, or independent span errors.
No calibration is inferred. Fractions accept decimal strings and rational strings.
"""
from fractions import Fraction as F
def q(x): return x if isinstance(x,F) else F(str(x))

def _check(y,h,M,delta,glo,ghi,b,margin):
    y=tuple(map(q,y)); b=tuple(map(q,b))
    h,M,d,gl,gu,m=map(q,(h,M,delta,glo,ghi,margin))
    if len(y)!=2 or len(b) not in (2,3) or min(b)<0 or h<=0 or M<0 or not 0<=d<=h or not 0<gl<=gu or m<0:
        raise ValueError("Invalid model")
    return y,h,M,d,gl,gu,b,m

def original_errors(eta,b):
    """Recover a common epsilon_1, or None. Three closed intervals must intersect."""
    a,c=eta; b0,b1,b2=b
    l=max(-b1,a-b0,-c-b2)
    u=min(b1,a+b0,-c+b2)
    if l>u:return None
    return (l-a,l,l+c)

def verify_witness(w,y,h,M,delta,glo,ghi,b,expected):
    y,h,M,d,gl,gu,b,_=_check(y,h,M,delta,glo,ghi,b,0)
    g,tau=w["gain"],w["shift"];cells=w["cells"];err=w["errors"]
    if not gl<=g<=gu or abs(tau)>d:return False
    if any(not (-d<=a<c<=2*h+d and 0<=e<=M*(c-a)) for a,c,e in cells):return False
    if any(c>a for (_,c,_),(a,_,_) in zip(cells,cells[1:])):return False
    if len(err)!=len(b) or any(abs(x)>v for x,v in zip(err,b)):return False
    eta=err if len(b)==2 else (err[1]-err[0],err[2]-err[1])
    def integ(a,c):
        return sum((max(F(0),min(c,v)-max(a,u))*E/(v-u) for u,v,E in cells),F(0))
    return (all(y[j]==g*integ(j*h+tau,(j+1)*h+tau)+eta[j] for j in range(2))
            and integ(h,2*h)-integ(0,h)==expected)

def certify(y,h,M,delta,glo,ghi,b,margin=0):
    """b length 2: independent span errors; length 3: original counter errors.
    Return exact feasibility, sharp strict-margin status, and a compatible least-magnitude world.
    For any feasible readings, nearest achievable absolute contrast is attained and equals
    max(0,(abs(y_B-y_A)-sum(e))/g_u - 2*M*delta).
    """
    y,h,M,d,gl,gu,b,m=_check(y,h,M,delta,glo,ghi,b,margin)
    H=M*h; R=gu*H
    corr=len(b)==3
    e=(b[0]+b[1],b[1]+b[2]) if corr else b
    B=b[0]+b[2] if corr else sum(e)
    z=y[1]-y[0];E=sum(e);Y=sum(y)
    L=[max(F(0),a-c) for a,c in zip(y,e)]
    U=[min(R,a+c) for a,c in zip(y,e)]
    if any(l>u for l,u in zip(L,U)) or max(sum(L),Y-B)>min(sum(U),Y+B):
        return {"status":"inconsistent","feasible":False}
    threshold=E+gu*(2*M*d+m)
    # At maximum gain choose translated raw energies closest to equality.
    if abs(z)<=E:
        l=max(*L,(Y-B)/2);u=min(*U,(Y+B)/2)
        if l>u:raise ArithmeticError("Diagonal existence theorem violated")
        x=(l,u)[0]; raw=(x,x)
        cells=[(F(0),h,x/gu),(h,2*h,x/gu)];tau=F(0);D=F(0)
    else:
        flip=z<0
        i,j=(1,0) if flip else (0,1)
        x=y[i]+e[i];v=y[j]-e[j]
        if not 0<=x<v<=R:raise ArithmeticError("Endpoint capacity failure")
        s,t=x/gu,v/gu
        C=min(M*d,(t-s)/2)
        tau=C/M if M else F(0)
        edges=[F(0),tau,h,h+tau,2*h,2*h+tau]
        cells=[(a,c,vv) for a,c,vv in zip(edges,edges[1:],[C,s,F(0),t-C,C]) if a<c]
        D=t-s-2*C
        raw=(x,v)
        if flip:
            cells=[(2*h-c,2*h-a,ee) for a,c,ee in reversed(cells)]
            tau=-tau;D=-D;raw=(v,x)
    eta=tuple(y[i]-raw[i] for i in range(2))
    err=original_errors(eta,b) if corr else eta
    if err is None:raise ArithmeticError("Endpoint error witness failure")
    w=dict(gain=gu,shift=tau,cells=cells,errors=err)
    distance=max(F(0),(abs(z)-E)/gu-2*M*d)
    assert abs(D)==distance
    assert verify_witness(w,y,h,M,d,gl,gu,b,D)
    status="positive" if z>threshold else "negative" if z<-threshold else "unresolved"
    return dict(feasible=True,status=status,threshold=threshold,guaranteed_abs_margin=distance,
                witness_contrast=D,witness=w,
                critical_shift=(abs(z)-E-gu*m)/(2*gu*M) if M>0 and abs(z)>E+gu*m else None)
