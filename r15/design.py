"""Fixed-target exact minimax instantaneous-sampling design (perfect point reads).
Lipschitz metric s(t)=integral L. Piecewise-constant L, finite catalogue.
"""
import numpy as np

def costs(t,breaks,rates,M=np.inf):
    t=np.asarray(t,float); breaks=np.asarray(breaks,float);rates=np.asarray(rates,float)
    if len(t)<2 or np.any(np.diff(t)<=0) or len(breaks)!=len(rates)+1 or np.any(np.diff(breaks)<=0) or np.any(rates<=0) or t[0]<breaks[0] or t[-1]>breaks[-1] or M<0: raise ValueError('Invalid design')
    S=np.r_[0.,np.cumsum(np.diff(breaks)*rates)]; sm=np.interp(t,breaks,S)
    # Integral of s(t) from breaks[0] to t.
    F=np.r_[0.,np.cumsum(np.diff(breaks)*(S[:-1]+S[1:])/2)]
    def ant(x):
        j=np.clip(np.searchsorted(breaks,x,side='right')-1,0,len(rates)-1);d=x-breaks[j];return F[j]+S[j]*d+rates[j]*d*d/2
    a=t[:,None];z=t[None,:];sa=sm[:,None];sz=sm[None,:]
    half=np.maximum(0.,(sz-sa)/2);k=np.minimum(half,M/2)
    l=np.interp(sa+k,S,breaks);r=np.interp(sz-k,S,breaks)
    C=ant(l)-ant(a)-sa*(l-a)+sz*(z-r)-ant(z)+ant(r)+k*(r-l)
    C=np.maximum(C,0.);C[np.tril_indices(len(t))]=np.inf;return C

def optimal(C,k):
    n=len(C)
    if not 2<=k<=n:raise ValueError('Read budget')
    dp=np.full((k,n),np.inf);pred=np.full((k,n),-1,int);dp[0,0]=0.
    for j in range(1,k):
        D=dp[j-1,:,None]+C;pred[j]=np.argmin(D,axis=0);dp[j]=D[pred[j],np.arange(n)]
    idx=[n-1]
    for j in range(k-1,0,-1):idx.append(int(pred[j,idx[-1]]))
    return np.array(idx[::-1]),float(dp[-1,-1])

def uniform(t,k):
    # Closest distinct legal indices with endpoints and room for remaining reads.
    ix=[0]; n=len(t)
    for v,j in zip(np.linspace(t[0],t[-1],k)[1:-1],range(1,k-1)):
        a=ix[-1]+1;z=n-(k-j)+1;ix.append(a+int(np.argmin(abs(t[a:z]-v))))
    return np.r_[ix,n-1]

def adaptive(t,p,k):
    # Retrospective noncausal sequential refinement: observed endpoints only.
    ix=[0,len(t)-1]
    while len(ix)<k:
        opts=[(abs(p[z]-p[a])*(t[z]-t[a]),t[z]-t[a],a,z) for a,z in zip(ix[:-1],ix[1:]) if z>a+1]
        _,_,a,z=max(opts);i=a+1+int(np.argmin(abs(t[a+1:z]-(t[a]+t[z])/2)));ix=sorted(ix+[i])
    return np.array(ix)

def radius(C,idx):return float(C[idx[:-1],idx[1:]].sum())
