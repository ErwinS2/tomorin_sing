"""Read all four estimates in one HDemucs traversal on the H time grid."""
import numpy as np
from cover import backing as h
from training.gpu_slot import gpu_task

SR=h.SR
NAMES=("drums","bass","other","vocals")


@gpu_task
def estimates(data,device,*,model=None,progress=None):
    """The analysis windows and fades match the frozen H drum estimator."""
    import torch
    from training import thermal
    dev=torch.device(device)
    net=model if model is not None else h.drum_model(dev)
    n=len(data)
    mean=data.mean(0,dtype=np.float64).astype("f")
    std=np.float32(np.sqrt(np.mean(data*data,dtype=np.float64)))
    result=np.zeros((4,n,2),dtype="f")
    if std<1.e-7:
        return result
    span,halo,overlap=6*SR,SR,SR
    step=span-overlap
    count=1+(max(0,n-span)+step-1)//step
    ramp=(np.sin(np.linspace(0,np.pi/2,overlap))**2).astype("f")[None,:,None]
    with torch.inference_mode():
        for j in range(count):
            if dev.type=="cuda":
                thermal.pause_if_hot(block=True)
            a=j*step
            b=min(a+span,n)
            start,stop=max(0,a-halo),min(n,b+halo)
            part=(data[start:stop]-mean)/std
            part=np.pad(part,((start-a+halo,b+halo-stop),(0,0)),
                        mode="reflect" if len(part)>1 else "edge")
            batch=torch.from_numpy(np.ascontiguousarray(part.T))[None].to(dev)
            prediction=net(batch)[0,:,:,halo:halo+b-a].transpose(1,2).contiguous().cpu().numpy()*std
            if prediction.shape!=(4,b-a,2) or not np.isfinite(prediction).all():
                raise ValueError("多声部输出时间轴或数值异常")
            if j:
                result[:,a:a+overlap]*=1-ramp
                prediction[:,:overlap]*=ramp
            result[:,a:b]+=prediction
            if progress:
                progress(j+1,count)
    if np.array_equal(data[:,0],data[:,1]):
        result[:]=result.mean(axis=2,keepdims=True)
    return result
