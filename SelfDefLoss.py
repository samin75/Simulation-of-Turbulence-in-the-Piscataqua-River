import torch
import torch.nn as nn
import torch.nn.functional as func
#from physics import Cal_Div

def Jacobian(coord):
    K=coord.shape[1]
    J=coord.shape[2]
    I=coord.shape[3]
    Xc=coord[2,]
    Yc=coord[0,]
    Zc=coord[1,]
    
    dxdi=torch.zeros((K-2,J-2,I-2))
    dxdi[:,:,:]=(Xc[1:-1,1:-1,2:]-Xc[1:-1,1:-1,0:-2])/2

    dxdk=torch.zeros((K-2,J-2,I-2))
    dxdk[:,:,:]=(Xc[2:,1:-1,1:-1]-Xc[0:-2,1:-1,1:-1])/2

    dxdj=torch.zeros((K-2,J-2,I-2))
    dxdj[:,:,:]=(Xc[1:-1,2:,1:-1]-Xc[1:-1,0:-2,1:-1])/2

    dydi=torch.zeros((K-2,J-2,I-2))
    dydi[:,:,:]=(Yc[1:-1,1:-1,2:]-Yc[1:-1,1:-1,0:-2])/2

    dydk=torch.zeros((K-2,J-2,I-2))
    dydk[:,:,:]=(Yc[2:,1:-1,1:-1]-Yc[0:-2,1:-1,1:-1])/2

    dydj=torch.zeros((K-2,J-2,I-2))
    dydj[:,:,:]=(Yc[1:-1,2:,1:-1]-Yc[1:-1,0:-2,1:-1])/2

    dzdi=torch.zeros((K-2,J-2,I-2))
    dzdi[:,:,:]=(Zc[1:-1,1:-1,2:]-Zc[1:-1,1:-1,0:-2])/2

    dzdk=torch.zeros((K-2,J-2,I-2))
    dzdk[:,:,:]=(Zc[2:,1:-1,1:-1]-Zc[0:-2,1:-1,1:-1])/2

    dzdj=torch.zeros((K-2,J-2,I-2))
    dzdj[:,:,:]=(Zc[1:-1,2:,1:-1]-Zc[1:-1,0:-2,1:-1])/2

    didx=torch.zeros((K-2,J-2,I-2))
    didy=torch.zeros((K-2,J-2,I-2))
    didz=torch.zeros((K-2,J-2,I-2))
    djdx=torch.zeros((K-2,J-2,I-2))
    djdy=torch.zeros((K-2,J-2,I-2))
    djdz=torch.zeros((K-2,J-2,I-2))
    dkdx=torch.zeros((K-2,J-2,I-2))
    dkdy=torch.zeros((K-2,J-2,I-2))
    dkdz=torch.zeros((K-2,J-2,I-2))
    for k in range(K-2):
        for j in range(J-2):
            for i in range(I-2):
                a=torch.tensor([[dxdk[k,j,i], dxdi[k,j,i], dxdj[k,j,i]],
                   [dydk[k,j,i], dydi[k,j,i], dydj[k,j,i]],
                   [dzdk[k,j,i], dzdi[k,j,i], dzdj[k,j,i]]])
                a=torch.inverse(a)
                dkdx[k,j,i]=a[0,0]
                dkdy[k,j,i]=a[0,1]
                dkdz[k,j,i]=a[0,2]
                didx[k,j,i]=a[1,0]
                didy[k,j,i]=a[1,1]
                didz[k,j,i]=a[1,2]
                djdx[k,j,i]=a[2,0]
                djdy[k,j,i]=a[2,1]
                djdz[k,j,i]=a[2,2]
    Jac = torch.zeros(9, K-2, J-2, I-2)
    Jac[0,] = dkdx
    Jac[1,] = dkdy
    Jac[2,] = dkdz
    Jac[3,] = didx
    Jac[4,] = didy
    Jac[5,] = didz
    Jac[6,] = djdx
    Jac[7,] = djdy
    Jac[8,] = djdz
    return Jac

class PhysicsLoss(nn.Module):
    def _init_(self):
        super(PhysicsLoss, self)._init_()
        return
        
    def Div_Cal(self, Vel, Jacobian):
        B=Vel.shape[0]
        K=Vel.shape[2]
        J=Vel.shape[3]
        I=Vel.shape[4]
        U=Vel[:,2,]
        V=Vel[:,0,]
        W=Vel[:,1,]
        P=Vel[:,3,]
        dkdx=Jacobian[0,]
        dkdy=Jacobian[1,]
        dkdz=Jacobian[2,]
        didx=Jacobian[3,]
        didy=Jacobian[4,]
        didz=Jacobian[5,]
        djdx=Jacobian[6,]
        djdy=Jacobian[7,]
        djdz=Jacobian[8,]
        #print(K,J,I)
        #print(U.shape)
        #print(dkdx.shape)
        
        dudi=torch.zeros((B, K-2,J-2,I-2))
        dudi=(U[:,1:-1,1:-1,2:]-U[:,1:-1,1:-1,0:-2])/2

        dudk=torch.zeros((B, K-2,J-2,I-2))
        dudk=(U[:,2:,1:-1,1:-1]-U[:,0:-2,1:-1,1:-1])/2

        dudj=torch.zeros((B, K-2,J-2,I-2))
        dudj=(U[:,1:-1,2:,1:-1]-U[:,1:-1,0:-2,1:-1])/2

        dvdi=torch.zeros((B, K-2,J-2,I-2))
        dvdi=(V[:,1:-1,1:-1,2:]-V[:,1:-1,1:-1,0:-2])/2

        dvdk=torch.zeros((B, K-2,J-2,I-2))
        dvdk=(V[:,2:,1:-1,1:-1]-V[:,0:-2,1:-1,1:-1])/2

        dvdj=torch.zeros((B, K-2,J-2,I-2))
        dvdj=(V[:,1:-1,2:,1:-1]-V[:,1:-1,0:-2,1:-1])/2

        dwdi=torch.zeros((B, K-2,J-2,I-2))
        dwdi=(W[:,1:-1,1:-1,2:]-W[:,1:-1,1:-1,0:-2])/2

        dwdk=torch.zeros((B, K-2,J-2,I-2))
        dwdk=(W[:,2:,1:-1,1:-1]-W[:,0:-2,1:-1,1:-1])/2

        dwdj=torch.zeros((B, K-2,J-2,I-2))
        dwdj=(W[:,1:-1,2:,1:-1]-W[:,1:-1,0:-2,1:-1])/2

        dpdi=torch.zeros((B, K-2,J-2,I-2))
        dpdi=(P[:,1:-1,1:-1,2:]-P[:,1:-1,1:-1,0:-2])/2

        dpdk=torch.zeros((B, K-2,J-2,I-2))
        dpdk=(P[:,2:,1:-1,1:-1]-P[:,0:-2,1:-1,1:-1])/2

        dpdj=torch.zeros((B, K-2,J-2,I-2))
        dpdj=(P[:,1:-1,2:,1:-1]-P[:,1:-1,0:-2,1:-1])/2

        dudx=torch.zeros((B, K-2,J-2,I-2))
        dudx=torch.multiply(dudk, dkdx)+torch.multiply(dudi, didx)+torch.multiply(dudj, djdx)

        dudy=torch.zeros((B, K-2,J-2,I-2))
        dudy=torch.multiply(dudk, dkdy)+torch.multiply(dudi, didy)+torch.multiply(dudj, djdy)

        dudz=torch.zeros((B, K-2,J-2,I-2))
        dudz=torch.multiply(dudk, dkdz)+torch.multiply(dudi, didz)+torch.multiply(dudj, djdz)

        dvdx=torch.zeros((B, K-2,J-2,I-2))
        dvdx=torch.multiply(dvdk, dkdx)+torch.multiply(dvdi, didx)+torch.multiply(dvdj, djdx)

        dvdy=torch.zeros((B, K-2,J-2,I-2))
        dvdy=torch.multiply(dvdk, dkdy)+torch.multiply(dvdi, didy)+torch.multiply(dvdj, djdy)

        dvdz=torch.zeros((B, K-2,J-2,I-2))
        dvdz=torch.multiply(dvdk, dkdz)+torch.multiply(dvdi, didz)+torch.multiply(dvdj, djdz)

        dwdx=torch.zeros((B, K-2,J-2,I-2))
        dwdx=torch.multiply(dwdk, dkdx)+torch.multiply(dwdi, didx)+torch.multiply(dwdj, djdx)

        dwdy=torch.zeros((B, K-2,J-2,I-2))
        dwdy=torch.multiply(dwdk, dkdy)+torch.multiply(dwdi, didy)+torch.multiply(dwdj, djdy)

        dwdz=torch.zeros((B, K-2,J-2,I-2))
        dwdz=torch.multiply(dwdk, dkdz)+torch.multiply(dwdi, didz)+torch.multiply(dwdj, djdz)

        dpdx=torch.zeros((B, K-2,J-2,I-2))
        dpdx=torch.multiply(dpdk, dkdx)+torch.multiply(dpdi, didx)+torch.multiply(dpdj, djdx)

        dpdy=torch.zeros((B, K-2,J-2,I-2))
        dpdy=torch.multiply(dpdk, dkdy)+torch.multiply(dpdi, didy)+torch.multiply(dpdj, djdy)

        dpdz=torch.zeros((B, K-2,J-2,I-2))
        dpdz=torch.multiply(dpdk, dkdz)+torch.multiply(dpdi, didz)+torch.multiply(dpdj, djdz)
        
        #print(dudx.shape, dkdx.shape)

        #dudxx=torch.multiply((dudx[:,2:,1:-1,1:-1]-dudx[:,0:-2,1:-1,1:-1])/2, dkdx[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudx[:,1:-1,1:-1,2:]-dudx[:,1:-1,1:-1,0:-2])/2, didx[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudx[:,1:-1,2:,1:-1]-dudx[:,1:-1,0:-2,1:-1])/2, djdx[1:-1,1:-1,1:-1])

        #dudyy=torch.multiply((dudy[:,2:,1:-1,1:-1]-dudy[:,0:-2,1:-1,1:-1])/2, dkdy[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudy[:,1:-1,1:-1,2:]-dudy[:,1:-1,1:-1,0:-2])/2, didy[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudy[:,1:-1,2:,1:-1]-dudy[:,1:-1,0:-2,1:-1])/2, djdy[1:-1,1:-1,1:-1])

        #dudzz=torch.multiply((dudz[:,2:,1:-1,1:-1]-dudz[:,0:-2,1:-1,1:-1])/2, dkdz[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudz[:,1:-1,1:-1,2:]-dudz[:,1:-1,1:-1,0:-2])/2, didz[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudz[:,1:-1,2:,1:-1]-dudz[:,1:-1,0:-2,1:-1])/2, djdz[1:-1,1:-1,1:-1])

        #dvdxx=torch.multiply((dvdx[:,2:,1:-1,1:-1]-dvdx[:,0:-2,1:-1,1:-1])/2, dkdx[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dvdx[:,1:-1,1:-1,2:]-dvdx[:,1:-1,1:-1,0:-2])/2, didx[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dvdx[:,1:-1,2:,1:-1]-dvdx[:,1:-1,0:-2,1:-1])/2, djdx[1:-1,1:-1,1:-1])

        #dvdyy=torch.multiply((dudy[:,2:,1:-1,1:-1]-dvdy[:,0:-2,1:-1,1:-1])/2, dkdy[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudy[:,1:-1,1:-1,2:]-dvdy[:,1:-1,1:-1,0:-2])/2, didy[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudy[:,1:-1,2:,1:-1]-dvdy[:,1:-1,0:-2,1:-1])/2, djdy[1:-1,1:-1,1:-1])

        #dvdzz=torch.multiply((dudz[:,2:,1:-1,1:-1]-dvdz[:,0:-2,1:-1,1:-1])/2, dkdz[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudz[:,1:-1,1:-1,2:]-dvdz[:,1:-1,1:-1,0:-2])/2, didz[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudz[:,1:-1,2:,1:-1]-dvdz[:,1:-1,0:-2,1:-1])/2, djdz[1:-1,1:-1,1:-1])

        #dwdxx=torch.multiply((dudx[:,2:,1:-1,1:-1]-dwdx[:,0:-2,1:-1,1:-1])/2, dkdx[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudx[:,1:-1,1:-1,2:]-dwdx[:,1:-1,1:-1,0:-2])/2, didx[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudx[:,1:-1,2:,1:-1]-dwdx[:,1:-1,0:-2,1:-1])/2, djdx[1:-1,1:-1,1:-1])

        #dwdyy=torch.multiply((dudy[:,2:,1:-1,1:-1]-dwdy[:,0:-2,1:-1,1:-1])/2, dkdy[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudy[:,1:-1,1:-1,2:]-dwdy[:,1:-1,1:-1,0:-2])/2, didy[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudy[:,1:-1,2:,1:-1]-dwdy[:,1:-1,0:-2,1:-1])/2, djdy[1:-1,1:-1,1:-1])

        #dwdzz=torch.multiply((dudz[:,2:,1:-1,1:-1]-dwdz[:,0:-2,1:-1,1:-1])/2, dkdz[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudz[:,1:-1,1:-1,2:]-dwdz[:,1:-1,1:-1,0:-2])/2, didz[1:-1,1:-1,1:-1])+\
        #      torch.multiply((dudz[:,1:-1,2:,1:-1]-dwdz[:,1:-1,0:-2,1:-1])/2, djdz[1:-1,1:-1,1:-1])
                
        Div=dudx+dvdy+dwdz
        
        Re=6739874
        Momu=torch.multiply(U[:,2:-2,2:-2,2:-2],dudx[:,1:-1,1:-1,1:-1])+torch.multiply(V[:,2:-2,2:-2,2:-2],dudy[:,1:-1,1:-1,1:-1])+\
             torch.multiply(W[:,2:-2,2:-2,2:-2],dudz[:,1:-1,1:-1,1:-1])+dpdx[:,1:-1,1:-1,1:-1]#-1/Re*(dudxx+dudyy+dudzz)
        Momv=torch.multiply(U[:,2:-2,2:-2,2:-2],dvdx[:,1:-1,1:-1,1:-1])+torch.multiply(V[:,2:-2,2:-2,2:-2],dvdy[:,1:-1,1:-1,1:-1])+\
             torch.multiply(W[:,2:-2,2:-2,2:-2],dvdz[:,1:-1,1:-1,1:-1])+dpdy[:,1:-1,1:-1,1:-1]#-1/Re*(dvdxx+dvdyy+dvdzz)
        Momw=torch.multiply(U[:,2:-2,2:-2,2:-2],dwdx[:,1:-1,1:-1,1:-1])+torch.multiply(V[:,2:-2,2:-2,2:-2],dwdy[:,1:-1,1:-1,1:-1])+\
             torch.multiply(W[:,2:-2,2:-2,2:-2],dwdz[:,1:-1,1:-1,1:-1])+dpdz[:,1:-1,1:-1,1:-1]#-1/Re*(dwdxx+dwdyy+dwdzz)
        
        return Div, Momu, Momv, Momw
        
    def forward(self, prediction, target, Jacobian):
        Div1, Momu1, Momv1, Momw1 = self.Div_Cal(prediction, Jacobian)
        Div2, Momu2, Momv2, Momw2 = self.Div_Cal(target, Jacobian)
              
        meandiv = func.mse_loss(Div1, Div2)
        meanmomu = func.mse_loss(Momu1, Momu2)
        meanmomv = func.mse_loss(Momv1, Momv2)
        meanmomw = func.mse_loss(Momw1, Momw2)
        mse = func.mse_loss(prediction, target)
        loss = mse + meandiv + meanmomu + meanmomv + meanmomw
        loss = loss
        return loss, mse, meandiv, meanmomu, meanmomv, meanmomw
