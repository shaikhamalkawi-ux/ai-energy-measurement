"""Exact strict-sign decision and constructive tie witness for the R10 contract.
All arithmetic uses rational numbers. No sensor calibration or physical validity
is inferred. An unresolved decision means an exact zero contrast is feasible;
it need not mean both strict signs are feasible.
"""
from fractions import Fraction as F

def q(x):
    return x if isinstance(x,F) else F(str(x))

def sign_certificate(y,h,M,delta,glo,ghi,errors=(0,0)):
    """Return inconsistent/positive/negative/unresolved under the declared model.
    y: two integrated readings; h: common span length; 0 <= delta <= h;
    0 <= P <= M everywhere; one shared gain in [glo,ghi] and shift in [-delta,delta];
    independent bounded additive reading errors. Strict threshold uses ghi.
    A tie witness (segments of constant power specified by cell energies) is
    returned for every feasible unresolved case. No optimization is required.
    """
    y=tuple(map(q,y)); e=tuple(map(q,errors))
    h,M,d,gl,gu=map(q,(h,M,delta,glo,ghi))
    if len(y)!=2 or len(e)!=2 or h<=0 or M<0 or not 0<=d<=h or not 0<gl<=gu or min(e)<0:
        raise ValueError("Invalid R10 model")
    H=M*h
    if any(a+b<0 or a-b>gu*H for a,b in zip(y,e)):
        return {"status":"inconsistent"}
    z=y[1]-y[0]; E=sum(e); T=E+2*gu*M*d
    out={"status":"positive" if z>T else "negative" if z<-T else "unresolved",
         "raw_difference":z,"strict_threshold":T}
    if M>0 and abs(z)>E:
        out["critical_shift_s"]=(abs(z)-E)/(2*gu*M)
    else:
        out["critical_shift_s"]=None
    if out["status"]!="unresolved":
        return out
    L=[max(F(0),(a-b)/gu) for a,b in zip(y,e)]
    U=[min(H,(a+b)/gu) for a,b in zip(y,e)]
    if max(L)<=min(U):
        w=max(L)
        out["tie_witness"]={"gain":gu,"shift":F(0),"cells":[(F(0),h,w),(h,2*h,w)]}
        return out
    # Orient readings so second translated total exceeds first.
    reflected=U[1]<L[0]
    i,j=(1,0) if reflected else (0,1)
    s,t=U[i],L[j]; C=(t-s)/2
    if not (M>0 and 0<C<=M*d and C<=H-s and C<=t):
        raise ArithmeticError("Invalid tie construction")
    tau=C/M
    edges=[F(0),tau,h,h+tau,2*h,2*h+tau]
    energies=[C,s,F(0),t-C,C]
    cells=[(a,b,Ei) for a,b,Ei in zip(edges,edges[1:],energies) if a<b]
    if reflected:
        cells=[(2*h-b,2*h-a,Ei) for a,b,Ei in reversed(cells)]
        tau=-tau
    out["tie_witness"]={"gain":gu,"shift":tau,"cells":cells}
    return out

def verify_tie(w,y,h,M,delta,glo,ghi,errors):
    """Independent integration of the piecewise-constant witness, zero elsewhere."""
    h,M,d,gl,gu=map(q,(h,M,delta,glo,ghi));g,tau=w["gain"],w["shift"]
    cells=w["cells"]
    if not (gl<=g<=gu and abs(tau)<=d): return False
    if not all(-d<=a<b<=2*h+d and 0<=E<=M*(b-a) for a,b,E in cells):return False
    if any(b>c for (_,b,_),(c,_,_) in zip(cells,cells[1:])):return False
    def integrate(a,b):
        return sum((max(F(0),min(b,v)-max(a,u))*E/(v-u)
                    for u,v,E in cells),F(0))
    return (integrate(0,h)==integrate(h,2*h) and
            all(abs(q(yy)-g*integrate(j*h+tau,(j+1)*h+tau))<=q(err)
                for j,(yy,err) in enumerate(zip(y,errors))))
