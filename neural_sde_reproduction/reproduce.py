"""Reduced replication of Li et al. (2020), Secs. 7.1 and 7.2.

CPU float64, fixed grid. TorchSDE implements the numerical solvers and adjoint.
Run: python reproduce.py all
"""
import argparse
import csv
import json
import math
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchsde
from torch import nn

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
METHODS = ("backprop", "adjoint-stored", "adjoint-replay")
HERE = Path(__file__).resolve().parent


class FixedGridBrownian:
    """Random-access fixed-grid increments, not a virtual Brownian tree.

    Each step has its own generator. Stored and replay variants share bitwise
    increments at the same resolution. Fixed-grid requests only; no Levy areas.
    """
    levy_area_approximation = "none"
    dtype = torch.float64
    device = torch.device("cpu")

    def __init__(self, steps, shape, seed, stored=False, increments=None):
        self.steps = steps
        self.shape = torch.Size(shape)
        self.seed = seed
        self.data = increments
        if increments is None and stored:
            self.data = torch.stack([self._draw(i) for i in range(steps)])
        if self.data is not None:
            assert self.data.shape == (steps, *shape)

    def _draw(self, i):
        seed = (self.seed + i * 0x9E3779B97F4A7C15) % (2**63 - 1)
        return torch.randn(self.shape, generator=torch.Generator().manual_seed(seed)) / math.sqrt(self.steps)

    def __call__(self, ta, tb=None, return_U=False, return_A=False):
        if return_U or return_A:
            raise ValueError("This fixed-grid experiment does not compute Levy areas.")
        if tb is None:
            ta, tb = 0.0, ta
        a, b = float(ta)*self.steps, float(tb)*self.steps
        i, j = round(a), round(b)
        if abs(a-i) > 1e-6 or abs(b-j) > 1e-6 or not 0 <= i <= j <= self.steps:
            raise ValueError(f"Off-grid Brownian query: {a}, {b}")
        if i == j:
            return torch.zeros(self.shape)
        if self.data is not None:
            return self.data[i] if j == i+1 else self.data[i:j].sum(0)
        if j == i+1:
            return self._draw(i)
        return sum(self._draw(k) for k in range(i, j))


def solve(sde, y0, ts, steps, bm, method, use_adjoint, adjoint_params=None, logqp=False):
    kw = dict(bm=bm, dt=1/steps, method=method, logqp=logqp)
    if use_adjoint:
        kw["adjoint_method"] = method
        if adjoint_params is not None:
            kw["adjoint_params"] = adjoint_params
        return torchsde.sdeint_adjoint(sde, y0, ts, **kw)
    return torchsde.sdeint(sde, y0, ts, **kw)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class ArctanSDE(nn.Module):
    """Appendix 9.11 example 2, in Ito or equivalent Stratonovich form."""
    noise_type = "diagonal"

    def __init__(self, p, interpretation):
        super().__init__()
        self.p = nn.Parameter(p.clone())
        self.sde_type = interpretation

    def f(self, t, x):
        if self.sde_type == "stratonovich":
            return x * 0
        return -self.p.square() * x.sin() * x.cos().pow(3)

    def g(self, t, x):
        return self.p * x.cos().square()


def analytic_trial(steps, solver, adjoint, x0, p, increments):
    # All paths are shared across solvers. The mean across 10 coordinates is a
    # smooth scalar loss; gradients also include the initial condition.
    sde = ArctanSDE(p, "ito" if solver == "euler" else "stratonovich")
    x = x0.clone().requires_grad_()
    bm = FixedGridBrownian(steps, tuple(x.shape), 0, increments=increments)
    t0 = time.perf_counter()
    y = solve(sde, x, torch.tensor([0., 1.]), steps, bm, solver, adjoint)[-1]
    loss = y.square().mean()
    gx, gp = torch.autograd.grad(loss, (x, sde.p))
    elapsed = time.perf_counter()-t0
    return y.detach(), gx.detach(), gp.detach(), elapsed


def numerical(output, trials=8):
    # Avoid crossing the branch singularity of tan(x0): small fixed initial
    # states; parameter draws follow the appendix's sigmoid-Gaussian scheme.
    # Our loss, seed, CPU and runtime normalisation are documented explicitly.
    rows = []
    for trial in range(trials+1):  # one warm-up trial, excluded from CSV
        gen = torch.Generator().manual_seed(2020+trial)
        x0 = 0.3*torch.randn(1, 10, generator=gen)
        p = torch.randn(10, generator=gen).sigmoid()
        fine = torch.randn(1000, 1, 10, generator=gen)/math.sqrt(1000)
        coarse = fine.reshape(100,10,1,10).sum(1)
        w = fine.sum(0)
        xx, pp = x0.clone().requires_grad_(), p.clone().requires_grad_()
        exact = (xx.tan()+pp*w).atan()
        exact_g = torch.cat([v.flatten() for v in torch.autograd.grad(exact.square().mean(),(xx,pp))])
        configs = [("euler-backprop",1000,"euler",False,fine),
                   ("milstein-backprop",100,"milstein",False,coarse),
                   ("milstein-adjoint",100,"milstein",True,coarse)]
        random.Random(42+trial).shuffle(configs)
        for name, steps, solver, adj, inc in configs:
            y, gx, gp, seconds = analytic_trial(steps, solver, adj, x0, p, inc)
            grad = torch.cat([gx.flatten(),gp.flatten()])
            error = (grad-exact_g).square().mean().sqrt().item()
            rows.append(dict(trial=trial, method=name, steps=steps, seconds=seconds,
                             gradient_rmse=error, state_rmse=(y-exact.detach()).square().mean().sqrt().item()))
        print("numerical trial", trial, flush=True)
    rows = [r for r in rows if r["trial"]]
    write_csv(output/"numerical_trials.csv",rows)
    summary = []
    for m in ("euler-backprop","milstein-backprop","milstein-adjoint"):
        subset = [r for r in rows if r["method"] == m]
        summary.append(dict(method=m, steps=subset[0]["steps"], trials=len(subset),
                            median_seconds=statistics.median(r["seconds"] for r in subset),
                            median_gradient_rmse=statistics.median(r["gradient_rmse"] for r in subset),
                            median_state_rmse=statistics.median(r["state_rmse"] for r in subset)))
    write_csv(output/"numerical_summary.csv",summary)
    # Nested-grid convergence of the numerical adjoint, identical path.
    convergence = []
    for steps in (10, 20, 50, 100, 200, 500):
        for trial in range(3):
            gen = torch.Generator().manual_seed(8080+trial)
            x0 = 0.3*torch.randn(1,10,generator=gen)
            p = torch.randn(10,generator=gen).sigmoid()
            fine = torch.randn(1000,1,10,generator=gen)/math.sqrt(1000)
            inc = fine.reshape(steps,1000//steps,1,10).sum(1)
            xx, pp = x0.clone().requires_grad_(), p.clone().requires_grad_()
            y = (xx.tan()+pp*fine.sum(0)).atan()
            ref = torch.cat([v.flatten() for v in torch.autograd.grad(y.square().mean(),(xx,pp))])
            for name, adj in (("milstein-backprop", False),("milstein-adjoint",True)):
                _, gx, gp, sec = analytic_trial(steps,"milstein",adj,x0,p,inc)
                err = (torch.cat([gx.flatten(),gp.flatten()])-ref).square().mean().sqrt().item()
                convergence.append(dict(steps=steps,trial=trial,method=name,gradient_rmse=err))
    write_csv(output/"numerical_convergence.csv", convergence)
    print(json.dumps(summary,indent=2),flush=True)


def mlp(nin, nout, hidden):
    return nn.Sequential(nn.Linear(nin,hidden), nn.Softplus(), nn.Linear(hidden,nout))


class LatentDynamics(nn.Module):
    """Posterior/prior neural drifts with shared diagonal neural diffusion."""
    noise_type = "diagonal"
    sde_type = "stratonovich"

    def __init__(self, dim=4, hidden=32):
        super().__init__()
        self.prior = mlp(dim,dim,hidden)
        self.posterior = mlp(dim+1,dim,hidden)
        self.diffusions = nn.ModuleList([mlp(1,1,hidden) for _ in range(dim)])
        self.dim = dim

    def context_at(self,t):
        # Linear interpolation of backward GRU context; the observation time
        # nodes are fixed, so no differentiation with respect to time needed.
        pos = max(0.,min(self.ctx.shape[0]-1.,float(t)*(self.ctx.shape[0]-1)))
        i = min(int(pos),self.ctx.shape[0]-2)
        return self.ctx[i]*(1-(pos-i))+self.ctx[i+1]*(pos-i)

    def f(self,t,z):
        # Residual posterior drift starts near the prior.
        return self.h(t,z)+0.2*self.posterior(torch.cat([z,self.context_at(t)],dim=-1))

    def h(self,t,z):
        return self.prior(z)

    def g(self,t,z):
        return torch.cat([0.03+0.67*net(z[:,i:i+1]).sigmoid()
                          for i,net in enumerate(self.diffusions)],dim=1)


class LatentModel(nn.Module):
    """Reduced latent SDE VAE, inspired by appendix 9.13.1."""
    def __init__(self, dim=4, hidden=32):
        super().__init__()
        self.dyn = LatentDynamics(dim,hidden)
        self.gru = nn.GRU(1,hidden)
        self.context = nn.Linear(hidden,1)
        self.q0 = nn.Linear(hidden,2*dim)
        self.p0_mean = nn.Parameter(torch.zeros(dim))
        self.p0_logsd = nn.Parameter(torch.full((dim,),-1.))
        self.decoder = nn.Linear(dim,1)
        self.dim = dim

    def initial(self, data, seed):
        hidden,_ = self.gru(data.flip(0))
        hidden = hidden.flip(0)
        self.dyn.ctx = self.context(hidden)
        mean, logsd = self.q0(hidden[0]).chunk(2,dim=-1)
        logsd = logsd.clamp(-5.,1.)
        eps = torch.randn(mean.shape,generator=torch.Generator().manual_seed(seed))
        z0 = mean+logsd.exp()*eps
        kl0 = (self.p0_logsd-logsd+
               0.5*((logsd-self.p0_logsd).mul(2).exp()+
                    (mean-self.p0_mean).square()*(-2*self.p0_logsd).exp()-1)).sum(-1)
        return z0,kl0

    def loss(self,data,steps,method,seed,beta=1.):
        z0, kl0 = self.initial(data,seed)
        bm = FixedGridBrownian(steps,(data.shape[1],self.dim+1),seed+1009,
                               stored=method!="adjoint-replay")
        ts = torch.linspace(0.,1.,data.shape[0])
        adj = method!="backprop"
        # Context is produced by the encoder; include this non-parameter tensor
        # in adjoint inputs so its gradients flow back into the GRU.
        params = (*self.dyn.parameters(), self.dyn.ctx)
        zs, logqp = solve(self.dyn,z0,ts,steps,bm,"milstein",adj,
                          adjoint_params=params,logqp=True)
        reconstruction = self.decoder(zs)
        mse = (reconstruction-data).square().mean()
        # Gaussian NLL with fixed 0.01 std (constant omitted), divided by
        # observations for numerical scaling. Girsanov KL on drift difference.
        kl = (kl0+logqp.sum(dim=0)).mean()/data.shape[0]
        return mse/(2*0.01**2)+beta*kl,mse,kl

    @torch.no_grad()
    def prior_samples(self,n,steps,seed):
        z0 = self.p0_mean + self.p0_logsd.exp()*torch.randn((n,self.dim),generator=torch.Generator().manual_seed(seed))
        bm = FixedGridBrownian(steps,(n,self.dim),seed+19)
        ts = torch.linspace(0.,1.,9)
        zs = torchsde.sdeint(self.dyn,z0,ts,bm=bm,dt=1/steps,method="milstein",
                            names={"drift":"h"})
        return self.decoder(zs)


def gbm_data(n, obs, seed):
    # Same mu, sigma, initial law and observation noise as appendix 9.13.1.
    gen = torch.Generator().manual_seed(seed)
    x0 = 0.1+0.03*torch.randn(1,n,1,generator=gen)
    ts = torch.linspace(0.,1.,obs).reshape(-1,1,1)
    dW = torch.randn(obs-1,n,1,generator=gen)/math.sqrt(obs-1)
    W = torch.cat([torch.zeros(1,n,1),dW.cumsum(0)])
    return x0*torch.exp(0.875*ts+0.5*W)+0.01*torch.randn(obs,n,1,generator=gen)


def grad_vector(model):
    return torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten()
                      for p in model.parameters()])


def validation(output):
    torch.manual_seed(42)
    model = LatentModel()
    data = gbm_data(4,5,88)
    rows=[]
    for steps in (16,64,256):
        grads={}
        losses={}
        for method in METHODS:
            model.zero_grad(set_to_none=True)
            loss,mse,kl=model.loss(data,steps,method,13)
            loss.backward()
            grads[method]=grad_vector(model).detach().clone()
            losses[method]=loss.item()
            assert torch.isfinite(grads[method]).all()
            assert model.gru.weight_ih_l0.grad.norm() > 0
        torch.testing.assert_close(grads["adjoint-stored"],grads["adjoint-replay"],rtol=1e-10,atol=1e-10)
        assert max(losses.values())-min(losses.values()) < 1e-10
        g, h = grads["backprop"], grads["adjoint-stored"]
        rows.append(dict(steps=steps,loss=losses["backprop"],
                         relative_gradient_l2=(g-h).norm().item()/g.norm().item(),
                         cosine=torch.nn.functional.cosine_similarity(g,h,dim=0).item(),
                         replay_max_difference=(grads["adjoint-stored"]-grads["adjoint-replay"]).abs().max().item()))
    write_csv(output/"neural_gradient_validation.csv",rows)
    # Compare one coordinate of the direct gradient to central differences.
    model.zero_grad(set_to_none=True)
    loss,*_=model.loss(data,64,"backprop",13)
    loss.backward()
    param=model.dyn.prior[0].weight
    idx=(0,0); before=param[idx].item(); eps=1e-5
    actual=param.grad[idx].item()
    vals=[]
    for sign in (-1,1):
        with torch.no_grad():
            param[idx]=before+sign*eps
            val,*_=model.loss(data,64,"backprop",13)
            vals.append(val.item())
    with torch.no_grad(): param[idx]=before
    fd=(vals[1]-vals[0])/(2*eps)
    assert math.isclose(actual,fd,rel_tol=1e-4,abs_tol=1e-5),(actual,fd)
    (output/"finite_difference.json").write_text(json.dumps(dict(autograd=actual,central_difference=fd),indent=2))
    print("Gradient validation",rows,flush=True)


def train(output,iters,steps=64):
    train_data=gbm_data(1024,17,777)
    test_data=gbm_data(128,17,778)
    rows=[]
    for method in ("backprop","adjoint-replay"):
        torch.manual_seed(42)
        model=LatentModel()
        opt=torch.optim.Adam(model.parameters(),lr=0.01)
        t0=time.perf_counter()
        for i in range(iters):
            gen=torch.Generator().manual_seed(10000+i)
            data=train_data[:,torch.randperm(1024,generator=gen)[:16]]
            opt.zero_grad(set_to_none=True)
            loss,mse,kl=model.loss(data,steps,method,12345+i,beta=min(1.,(i+1)/50))
            loss.backward()
            assert torch.isfinite(grad_vector(model)).all()
            torch.nn.utils.clip_grad_norm_(model.parameters(),100.)
            opt.step()
            opt.param_groups[0]["lr"]*=0.999
            rows.append(dict(method=method,iteration=i+1,loss=loss.item(),mse=mse.item(),
                             kl=kl.item(),elapsed_seconds=time.perf_counter()-t0))
            if (i+1)%10==0:
                print(method,i+1,"MSE",round(mse.item(),6),flush=True)
        write_csv(output/"neural_training.csv", rows)
        with torch.no_grad():
            loss,mse,kl=model.loss(test_data,steps,"backprop",555)
            pred=model.prior_samples(128,steps,666)
        torch.save(model.state_dict(),output/(method+"_weights.pt"))
        np.savez_compressed(output/(method+"_prior.npz"),prior=pred.numpy(),
                            truth=test_data[::2].numpy())
        print("Held-out reconstruction",method,mse.item(),flush=True)
        (output/(method+"_evaluation.json")).write_text(json.dumps(dict(
            heldout_posterior_mse=mse.item(),heldout_objective=loss.item(),
            heldout_kl=kl.item(),prior_terminal_mean=pred[-1].mean().item(),
            prior_terminal_std=pred[-1].std().item(),
            true_terminal_mean=test_data[-1].mean().item(),true_terminal_std=test_data[-1].std().item()),indent=2))


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024)


def benchmark_worker(steps,method,reps,hidden,batch):
    torch.manual_seed(42); model=LatentModel(hidden=hidden)
    data=gbm_data(batch,9,813)
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    # Warm once at zero learning rate; weights stay fixed throughout.
    # Peak RSS includes warm-up.
    baseline=peak_mib()
    def once():
        opt.zero_grad(set_to_none=True)
        loss,*_=model.loss(data,steps,method,19)
        loss.backward()
        g=grad_vector(model)
        assert torch.isfinite(g).all()
        # Include same optimizer workload for all methods; lr=0 makes the
        # gradients, inputs and weights identical for every repetition.
        opt.step()
        return loss.item()
    opt.param_groups[0]["lr"]=0
    once()
    secs=[]
    for _ in range(reps):
        start=time.perf_counter()
        loss=once()
        secs.append(time.perf_counter()-start)
    return dict(steps=steps,method=method,hidden=hidden,batch=batch,repetitions=reps,
                loss=loss,baseline_peak_mib=baseline,peak_rss_mib=peak_mib(),
                increase_mib=max(0.,peak_mib()-baseline),median_seconds=statistics.median(secs),
                q25_seconds=float(np.quantile(secs,.25)),q75_seconds=float(np.quantile(secs,.75)),timings=secs)


def benchmark(output,reps):
    rows=[]; raw=[]
    for steps in (32,128,512,1024):
        for method in METHODS:
            cmd=[sys.executable,str(Path(__file__).resolve()),"worker","--steps",str(steps),
                 "--method",method,"--reps",str(reps),"--hidden","64","--batch","64"]
            r=subprocess.run(cmd,capture_output=True,text=True,check=True)
            row=json.loads(r.stdout.strip().splitlines()[-1])
            for i,seconds in enumerate(row.pop("timings")):
                raw.append(dict(steps=steps,method=method,trial=i+1,seconds=seconds))
            rows.append(row)
            write_csv(output/"neural_benchmark.csv",rows)
            write_csv(output/"neural_benchmark_raw.csv",raw)
            print(row,flush=True)


def plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def read(name):
        with open(output/name,newline="") as f: return list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    base=read("numerical_trials.csv")
    colors={"euler-backprop":"C0","milstein-backprop":"C1","milstein-adjoint":"C2"}
    for name,color in colors.items():
        q=[r for r in base if r["method"]==name]
        axes[0].scatter([float(r["seconds"]) for r in q],[float(r["gradient_rmse"]) for r in q],
                        label=name,color=color,alpha=.75)
    axes[0].set(xlabel="Gradient evaluation (s)",ylabel="Gradient RMSE",title="Analytic example 2")
    axes[0].set_yscale("log"); axes[0].legend(fontsize=8)
    conv=read("numerical_convergence.csv")
    for m in ["milstein-backprop","milstein-adjoint"]:
        steps=sorted({int(r["steps"]) for r in conv})
        err=[np.median([float(r["gradient_rmse"]) for r in conv if int(r["steps"])==s and r["method"]==m]) for s in steps]
        axes[1].loglog(steps,err,"o-",label=m,color=colors[m])
    axes[1].set(xlabel="Integration steps",ylabel="Median gradient RMSE",title="Nested-grid convergence")
    axes[1].legend(fontsize=8)
    for ax in axes: ax.grid(alpha=.25)
    fig.savefig(output/"numerical.png",dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    bench=read("neural_benchmark.csv")
    for m in METHODS:
        q=[r for r in bench if r["method"]==m]
        xs=[int(r["steps"]) for r in q]
        axes[0].plot(xs,[float(r["median_seconds"]) for r in q],"o-",label=m)
        axes[1].plot(xs,[float(r["peak_rss_mib"]) for r in q],"o-",label=m)
    axes[0].set(xscale="log",yscale="log",xlabel="Integration steps",ylabel="Median training-step time (s)",title="Neural SDE runtime")
    axes[1].set(xscale="log",xlabel="Integration steps",ylabel="Peak process RSS (MiB)",title="Neural SDE memory")
    for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.savefig(output/"neural_scaling.png",dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    train=read("neural_training.csv")
    for m in ("backprop","adjoint-replay"):
        q=[r for r in train if r["method"]==m]
        axes[0].semilogy([int(r["iteration"]) for r in q],[float(r["mse"]) for r in q],alpha=.7,label=m)
        axes[1].semilogy([float(r["elapsed_seconds"]) for r in q],[float(r["mse"]) for r in q],alpha=.7,label=m)
    for ax,xlabel in zip(axes,("Optimizer iteration","Wall time (s)")):
        ax.set(xlabel=xlabel,ylabel="Batch reconstruction MSE"); ax.legend(fontsize=8); ax.grid(alpha=.25)
    fig.savefig(output/"neural_training.png",dpi=170); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained",sharey=True)
    for ax, (method,key,title) in zip(axes,[("backprop","truth","Held-out GBM data"),("backprop","prior","Learned prior: backprop"),("adjoint-replay","prior","Learned prior: adjoint")]):
        with np.load(output/(method+"_prior.npz")) as f:
            x=f[key][:,:30,0]
        ax.plot(np.linspace(0,1,x.shape[0]),x,alpha=.38)
        ax.set(xlabel="Time",title=title)
    axes[0].set_ylabel("Observation")
    fig.savefig(output/"prior_samples.png",dpi=170); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["all","numeric","validate","train","bench","worker","plots"])
    parser.add_argument("--output",type=Path,default=HERE/"results")
    parser.add_argument("--iters",type=int,default=80)
    parser.add_argument("--trials",type=int,default=8)
    parser.add_argument("--steps",type=int,default=64)
    parser.add_argument("--reps",type=int,default=5)
    parser.add_argument("--hidden",type=int,default=64)
    parser.add_argument("--batch",type=int,default=64)
    parser.add_argument("--method",choices=METHODS,default="backprop")
    a=parser.parse_args()
    if a.task=="worker":
        print(json.dumps(benchmark_worker(a.steps,a.method,a.reps,a.hidden,a.batch)))
        return
    a.output.mkdir(parents=True,exist_ok=True)
    if a.task in ("all","numeric"): numerical(a.output,a.trials)
    if a.task in ("all","validate"): validation(a.output)
    if a.task in ("all","train"): train(a.output,a.iters,a.steps)
    if a.task in ("all","bench"): benchmark(a.output,a.reps)
    if a.task in ("all","plots"): plots(a.output)
    cpu_model = platform.processor()
    if sys.platform == "linux" and Path("/proc/cpuinfo").exists():
        cpu_model = next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),cpu_model)
    (a.output/"environment.json").write_text(json.dumps({
        "platform":platform.platform(),"python":sys.version,"torch":torch.__version__,
        "torchsde":torchsde.__version__,"numpy":np.__version__,"cpu_threads":torch.get_num_threads(),
        "processor":cpu_model,"dtype":"float64"},indent=2))


if __name__=="__main__":
    main()
