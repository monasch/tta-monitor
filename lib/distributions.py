import numpy as np
import mpmath
import torch
import torch.nn as nn
import pdb

realmin = torch.ones(1) * 1e-10


class vMFLogPartition(torch.autograd.Function):
    
    '''
    Evaluates log C_d(kappa) for vMF density
    Allows autograd wrt kappa
    '''
    
    besseli = np.vectorize(mpmath.besseli)
    log = np.vectorize(mpmath.log)
    nhlog2pi = -0.5 * np.log(2*np.pi)
    
    @staticmethod
    def forward(ctx, *args):
        
        '''
        Args:
            args[0] = d; scalar (> 0)
            args[1] = kappa; (> 0) torch tensor of any shape
            
        Returns:
            logC = log C_d(kappa); torch tensor of the same shape as kappa
        '''
        
        d = args[0]
        kappa = args[1]
        
        s = 0.5*d - 1
        
        # log I_s(kappa)
        mp_kappa = mpmath.mpf(1.0) * kappa.detach().cpu().numpy()
        mp_logI = vMFLogPartition.log( vMFLogPartition.besseli(s, mp_kappa) )
        logI = torch.from_numpy( np.array(mp_logI.tolist(), dtype=float) ).to(kappa)
        
        if (logI!=logI).sum().item() > 0:  # there is nan
            #pdb.set_trace()
            raise ValueError('NaN is detected from the output of log-besseli()')
        
        logC = d * vMFLogPartition.nhlog2pi + s * kappa.log() - logI
        
        # save for backard()
        ctx.s, ctx.mp_kappa, ctx.logI = s, mp_kappa, logI
        
        return logC
        
    @staticmethod
    def backward(ctx, *grad_output):
        
        s, mp_kappa, logI = ctx.s, ctx.mp_kappa, ctx.logI 
    
        # log I_{s+1}(kappa)
        mp_logI2 = vMFLogPartition.log( vMFLogPartition.besseli(s+1, mp_kappa) )
        logI2 = torch.from_numpy( np.array(mp_logI2.tolist(), dtype=float) ).to(logI)
        
        if (logI2!=logI2).sum().item() > 0:  # there is nan
            pdb.set_trace()
            #raise ValueError('NaN is detected from the output of log-besseli()')
        
        dlogC_dkappa = -(logI2 - logI).exp()
        
        return None, grad_output[0] * dlogC_dkappa
        

class vMF(nn.Module):
    
    '''
    vMF(x; mu, kappa)
    '''
    
    def __init__(self, x_dim, mu, kappa, reg=1e-6, device=torch.device('cpu')):
        
        super(vMF, self).__init__()
        
        self.device = device
        self.x_dim = x_dim
        self.realmin = torch.ones(1, device=self.device) * 1e-10
        self.mu_unnorm = nn.Parameter(mu).to(device)
        self.logkappa = nn.Parameter(torch.log(kappa+self.realmin)).to(self.device)
        
        self.reg = reg
        
        #with torch.no_grad():
        #    self.mu_unnorm.copy_(mu)
        #    self.logkappa.copy_(torch.log(kappa+utils.realmin))
    
    def get_params(self):
        
        mu = self.mu_unnorm / norm(self.mu_unnorm)
        kappa = self.logkappa.exp() + self.reg
        
        return mu, kappa
        
    def forward(self, x, compute_log_partition=False):
        
        '''
        Evaluate logliks, log p(x)
        
        Args:
            x = batch for x
            utc = whether to evaluate only up to constant or exactly 
                if True, no log-partition computed
                if False, exact loglik computed

        Returns:
            logliks = log p(x)
        '''
        mu, kappa = self.get_params()

        dotp = (mu.unsqueeze(0) * x).sum(1)
        
        if compute_log_partition:
            logC = vMFLogPartition.apply(self.x_dim, kappa)
            logliks = kappa * dotp + logC
        else: 
            logliks = kappa * dotp
        
        return logliks.to(self.device)
    
    def sample(self, N=1, rsf=10):
    
        '''
        Args:
            N = number of samples to generate
            rsf = multiplicative factor for extra backup samples in rejection sampling 
        
        Returns:
            samples; N samples generated
            
        Notes:
            no autodiff
        '''
        
        d = self.x_dim
        
        with torch.no_grad():
            
            mu, kappa = self.get_params()
        
            # Step-1: Sample uniform unit vectors in R^{d-1} 
            v = torch.randn(N, d-1).to(mu)
            v = v / norm(v, dim=1)
            
            # Step-2: Sample v0
            kmr = np.sqrt( 4*kappa.item()**2 + (d-1)**2 )
            bb = (kmr - 2*kappa) / (d-1)
            aa = (kmr + 2*kappa + d - 1) / 4
            dd = (4*aa*bb)/(1+bb) - (d-1)*np.log(d-1)
            beta = torch.distributions.Beta( torch.tensor(0.5*(d-1)), torch.tensor(0.5*(d-1)) )
            uniform = torch.distributions.Uniform(0.0, 1.0)
            v0 = torch.tensor([]).to(mu)
            while len(v0) < N:
                eps = beta.sample([1, rsf*(N-len(v0))]).squeeze().to(mu)
                uns = uniform.sample([1, rsf*(N-len(v0))]).squeeze().to(mu)
                w0 = (1 - (1+bb)*eps) / (1 - (1-bb)*eps)
                t0 = (2*aa*bb) / (1 - (1-bb)*eps)
                det = (d-1)*t0.log() - t0 + dd - uns.log()
                v0 = torch.cat([v0, torch.tensor(w0[det>=0]).to(mu)])
                if len(v0) > N:
                    v0 = v0[:N]
                    break
            v0 = v0.reshape([N,1])
            
            # Step-3: Form x = [v0; sqrt(1-v0^2)*v]
            samples = torch.cat([v0, (1-v0**2).sqrt()*v], 1)
    
            # Setup-4: Householder transformation
            e1mu = torch.zeros(d,1).to(mu);  e1mu[0,0] = 1.0
            e1mu = e1mu - mu if len(mu.shape)==2 else e1mu - mu.unsqueeze(1)
            e1mu = e1mu / norm(e1mu, dim=0)
            samples = samples - 2 * (samples @ e1mu) @ e1mu.t()
    
        return samples


def bessel_fraction_ad(kappa, d, steps=50):
    i = torch.arange(steps - 1, -1, -1, device=kappa.device, dtype=kappa.dtype)
    denominator_terms = (d + 2 * i) / kappa.unsqueeze(-1)

    result = torch.zeros_like(kappa)
    for idx in range(steps):
        denominator = denominator_terms[:, idx] + result
        result = 1.0 / denominator

    return result


def expectation_vmf_(mu, kappa, D, steps=50):
    assert mu.shape[-1] == D
    A_D = bessel_fraction_ad(kappa, D, steps=steps).unsqueeze(1)

    return A_D * mu


def expectation_vmf(mu, kappa, D, maxterms=50000):
    #if not mu.shape[-1] == D:
    #    pdb.set_trace()

    assert mu.shape[-1] == D

    besseli = np.vectorize(mpmath.besseli)
    log = np.vectorize(mpmath.log)
    exp = np.vectorize(mpmath.exp)
    #pdb.set_trace()

    mp_kappa = mpmath.mpf(1.0) * kappa.detach().cpu().numpy()
    mp_logI_1 = log(besseli(D/2, mp_kappa, maxterms=maxterms))
    mp_logI_2 = log(besseli(D/2 - 1, mp_kappa, maxterms=maxterms))
    mp_Ad = exp(mp_logI_1 - mp_logI_2)

    Ad = torch.from_numpy(np.array(mp_Ad.tolist(), dtype=float)).to(kappa)
    expected_value = Ad.unsqueeze(-1) * mu

    return expected_value


def get_kappa_from_r(r, D):
    return (r * D - r**3) / (1 - r**2)


def norm(input, p=2, dim=0, eps=1e-12):
    return input.norm(p, dim, keepdim=True).clamp(min=eps).expand_as(input)

def vmf_log_prob_batched(x, mu, kappa, compute_log_partition=False, eps=1e-10):
    N, T, D = x.shape
    T2, K, D2 = mu.shape
    assert T == T2 and D == D2

    x = x.unsqueeze(2)            # [N, T, 1, D]
    mu = mu.unsqueeze(0)          # [1, T, K, D]
    dotp = (x * mu).sum(dim=-1)   # [N, T, K]

    kappa = kappa.view(1, 1, K)
    loglik = kappa * dotp

    if compute_log_partition:
        logC = vMFLogPartition.apply(D, kappa.squeeze(0).squeeze(0))  # [K]
        logC = logC.view(1, 1, K)
        loglik = loglik + logC

    return loglik