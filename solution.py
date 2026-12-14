import numpy as np, pandas as pd
KN=np.array([0,.15,.3,.5,.75,1,1.5,2,2.5,3,3.5]); NK=len(KN)

TH=np.array([-7.7671832486627190e+00, -8.9594256362172386e-01,  1.0802883385171342e+00, -3.6476948911587231e-01,
  6.8209298589220435e-01,  1.0491235202831231e-01, -1.7262097233176010e-02, -2.0627180192850647e-01,
  7.2195400485451242e-02,  5.5139658229591756e-02, -1.7600757475603956e+01,  4.7657964802390360e+00,
  5.6631032034790971e+00,  5.8079779452834996e+00,  2.0611513372046182e+00,  2.2203503785262839e+00,
  1.0976344995486720e+00,  1.2510284155094284e+00,  6.4489844036832800e-01,  2.2247889735538900e-01,
  1.6454210069034506e+01, -1.0949012516535616e+01, -3.9079434540977993e+00, -1.6191875401079248e+00,
 -2.6920995706005253e+00, -1.1885654566956152e+00, -9.1416427822803048e-01, -6.0234865062921117e-01,
 -4.7834084115314190e-01,  5.6616840604117473e-02,  8.6814317850959455e+00, -3.9580628716692945e+00,
 -4.1942680960823262e+00, -3.9989507019358390e+00, -1.8856991767794098e+00, -1.5486095507494020e+00,
 -8.3615190622754876e-01, -9.9575765823837370e-01, -8.0085677001628996e-01,  1.9739455186160249e-01,
  4.7527358848707391e-01, -1.3806493485010429e+00,  2.4696354807302439e+00,  1.8581196420132489e+00,
  1.1132531556424925e+00,  8.8014820501468483e-01,  8.5257509149652033e-01,  1.5003890871768569e-01,
  4.6695695205380400e-01,  5.9251959438579867e-02, -4.4614720539923232e+00, -1.0993222093430526e+00,
  4.1475321341060534e+00,  1.1870900004003262e+00,  1.8359237580317589e+00,  1.2112544586224097e+00,
  5.6531359231165301e-01,  7.8142626305963647e-01,  3.5741355101601768e-01,  1.2455835609754055e-01,
 -2.5726938962476165e+01,  5.9348297745519529e+00,  2.6445598457501971e+00,  3.8280760423496218e+00,
  1.9048380667132236e+00,  1.5186731968540743e+00,  1.1361464432255104e+00,  5.8453981029977842e-01,
  4.4181497612595938e-01,  2.5820405727579040e-02, -8.3353990181936100e-01, -2.0006124591110939e+00,
 -5.1259450391372967e+00, -1.3773444533842052e+00, -1.0568423883029192e+00, -6.4604998706769845e-01,
 -5.1260267860147757e-01, -3.8481927559097540e-01, -3.7308957786700964e-01, -1.4041568721380611e-02,
  1.5009615297922549e+01,  1.4862956951876665e+01,  1.2674167558990186e+01,  7.5618989327371784e+00,
  4.4691357736672277e+00,  3.4601572852553653e+00,  2.2172501334634287e+00,  1.5891334975363363e+00,
  8.5379569321578286e-01,  9.0315450342518783e-02,  2.4618158917691098e-02])
F=np.zeros((9,NK)); F[:,:NK-1]=TH[:9*(NK-1)].reshape(9,NK-1)*1e-3; GAMMA=TH[-1]

def load_pad(fn,T,NP=14):
    df=pd.read_csv(fn).sort_values(['sim_id','step','particle_id'])
    ids=df.sim_id.unique(); idx={s:i for i,s in enumerate(ids)}
    P=np.zeros((len(ids),T,NP,2)); ty=np.full((len(ids),NP),-1)
    si=df.sim_id.map(idx).values
    P[si,df.step.values,df.particle_id.values,0]=df.x.values
    P[si,df.step.values,df.particle_id.values,1]=df.y.values
    ty[si,df.particle_id.values]=df.type.map({'A':0,'B':1,'C':2}).values
    return ids,P,ty

def acc(x,v,ty):
    mask=ty>=0; n=x.shape[1]
    D=x[:,None]-x[:,:,None]; r=np.sqrt((D**2).sum(-1)+1e-6)
    idx=np.clip(np.searchsorted(KN,r,side='right')-1,0,NK-2)
    w=np.clip((r-KN[idx])/(KN[idx+1]-KN[idx]),0,1)
    tc=np.where(mask,ty,0); pt=tc[:,:,None]*3+tc[:,None,:]
    f=(1-w)*F[pt,idx]+w*F[pt,idx+1]; f=np.where(r>=KN[-1],0,f)
    pm=mask[:,:,None]&mask[:,None,:]&(~np.eye(n,dtype=bool))[None]
    return (np.where(pm,f,0)[...,None]*D/r[...,None]).sum(2)-GAMMA*v

def reflect(x,v):
    lo=x<0; x=np.where(lo,-x,x); v=np.where(lo,-v,v)
    hi=x>10; x=np.where(hi,20-x,x); v=np.where(hi,-v,v); return x,v

def roll(x,v,ty,steps):
    out=[]
    for _ in range(steps):
        v=v+acc(x,v,ty); x=x+v; x,v=reflect(x,v); out.append(x)
    return np.stack(out,1)

def est(P,t0,L):
    tt=np.arange(-L+1,1); Wp=np.linalg.pinv(np.vander(tt,3,increasing=True))
    c=np.einsum('kl,blnd->bknd',Wp,P[:,t0-L+1:t0+1]); return c[:,0],c[:,1]

ids,P,ty=load_pad('test.csv',30)
Rs=[]
for L in (8,10,12):
    x,v=est(P,29,L); Rs.append(roll(x.copy(),v.copy(),ty,81))
R=np.clip(np.mean(Rs,0),0,10)
sub=pd.read_csv('sample_submission.csv'); idmap={s:i for i,s in enumerate(ids)}
p=sub.id.str.extract(r'^(te\d+)_p(\d+)_s(\d+)_([xy])$')
si=p[0].map(idmap).values; pi=p[1].astype(int).values; st=p[2].astype(int).values; c=(p[3]=='y').astype(int).values
sub['value']=R[si,st-30,pi,c]
sub.to_csv('submission.csv',index=False); print('saved',sub.shape)
