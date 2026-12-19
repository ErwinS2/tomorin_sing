"""Compare two completed renditions on the same source, with no overall score.

Requires the local Praat-Parselmouth install and the WeSpeaker review model.
Run with python -m training.paired_check <安静|搁浅> [--device cpu|cuda].
"""
import argparse
from collections import defaultdict
import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

from assets import ROOT, digest, verified
from cover import audio
from cover.pitch import note_metrics
from cover.storage import same_stem

HOME=ROOT/'训练记录'
REVIEW=HOME/'纯度核查'
EXPORT=ROOT/'输出'
RATE=audio.SR
C5=440*2**(3/12)
STARTS={'搁浅':(16,72,202),'安静':(29,108,294)}


def read(path):
    return json.loads(path.read_text('utf8'))


def mono(path):
    y,rate=sf.read(path,dtype='float32',always_2d=True)
    assert rate==RATE and np.isfinite(y).all()
    return audio.resample(y.mean(axis=1),RATE,16000)


def praat(y):
    import parselmouth as pm
    # Praat chooses a different first-frame offset depending on duration.
    track=pm.Sound(y,sampling_frequency=16000).to_pitch_ac(
        time_step=.01,pitch_floor=75.,pitch_ceiling=1050.)
    n=(len(y)+159)//160
    ids=np.rint((np.arange(n)*.01-track.x1)/track.dx).astype(int)
    ok=(ids>=0)&(ids<track.nx)
    f0=np.zeros(n)
    f0[ok]=track.selected_array['frequency'][ids[ok]]
    return f0


def compare_pitch(a,b,energy,shift):
    good=(a>75)&(a<1050)&(energy>.05*np.percentile(energy,97))
    return {k:note_metrics(a,b,energy,shift,v) for k,v in
            {'upper_decile':float(np.percentile(a[good],90)),
             'target_c5':C5/2**(shift/12),'all':75}.items()}


def unit(x):
    return x/max(1e-8,np.linalg.norm(x))


def make_speaker():
    import onnxruntime as ort
    from torchaudio.compliance.kaldi import fbank
    model=REVIEW/'voxceleb_resnet34_LM.onnx'
    assert digest(model)=='7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068'
    opts=ort.SessionOptions()
    opts.inter_op_num_threads=1
    opts.intra_op_num_threads=2
    net=ort.InferenceSession(str(model),sess_options=opts,providers=['CPUExecutionProvider'])
    bank=np.load(REVIEW/'embedding.npy',allow_pickle=False)
    # Song-balanced centroids from the manually screened real-only training set.
    approved={v['sha256'] for v in read(HOME/'精训/逐段白名单.json').values() if v['in_strict']=='1'}
    refs=defaultdict(list)
    for q in read(REVIEW/'目录.json'):
        if q['sha256'] in approved and q['source']=='真人歌曲分轨':
            refs[q['bvid']].append(bank[q['v']])
            approved.remove(q['sha256'])
    assert not approved and len(refs)==17
    center=unit(np.mean([unit(np.mean(v,0)) for v in refs.values()],0))
    def extract(y):
        mat=fbank(torch.from_numpy(y*32768)[None],sample_frequency=16000,num_mel_bins=80,
                  frame_length=25,frame_shift=10,dither=0.)
        mat-=mat.mean(dim=0)
        return unit(net.run(None,{'feats':mat[None].numpy()})[0][0])
    return center,extract


def speakers(waves,pitch,energy,shift):
    center,extract=make_speaker()
    voiced=(pitch>75)&(energy>.05*np.percentile(energy,97))
    high=voiced&(pitch*2**(shift/12)>=C5)
    records=[]
    for start in range(0,len(pitch)-299,300):
        sl=slice(start,start+300)
        if voiced[sl].sum()<170:continue
        rec={'time':start/100,'c5_s':float(high[sl].sum()/100)}
        for k,y in waves.items():
            v=extract(y[start*160:(start+300)*160])
            rec[k]=round(float(center@v),4)
        records.append(rec)
    result={}
    for tag,minhigh in [('voiced',0),('c5',.35)]:
        used=[q for q in records if q['c5_s']>=minhigh]
        result[tag]={'windows':len(used),**{
            k:round(float(np.median([q[k] for q in used])),4) if used else None for k in waves}}
    result['windows']=records
    return result


def sample(song,masters):
    out=EXPORT/(song+' 经典与精训对照.wav')
    clips=[]
    for sec in STARTS[song]:
        for file in masters:
            with sf.SoundFile(file) as f:
                assert f.channels==2 and f.samplerate==RATE
                f.seek(sec*RATE)
                x=f.read(10*RATE,dtype='float32')
            assert len(x)==10*RATE
            ramp=np.linspace(0,1,int(RATE*.04))[:,None]
            x[:len(ramp)]*=ramp
            x[-len(ramp):]*=ramp[::-1]
            x*=audio.gain(-15-audio.loudness(x))
            clips.append(x)
    attenuation=min(0,-1.2-max(audio.true_peak(x) for x in clips))
    data=[]
    for x in clips:
        if data:data.append(np.zeros((RATE,2),'f'))
        data.append(x*audio.gain(attenuation))
    if not out.exists():audio.save(out,np.concatenate(data),True)
    full,sr=sf.read(out,dtype='float32')
    assert sr==RATE and len(full)==65*RATE and audio.true_peak(full)<-1
    assert np.max(np.abs(full-np.concatenate(data)))<2e-6
    rms=[round(audio.loudness(full[i*RATE:(i+10)*RATE]),3) for i in range(0,66,11)]
    assert np.ptp(rms)<.04
    return {'times':STARTS[song],'order':['classic','selected'],'lufs':rms,'sha256':digest(out)}


def run(song,device):
    sys.path.insert(0,str(ROOT/'tests'))
    from check_render import measure,RMVPE
    state=read(HOME/'精训/状态.json')
    assert state['status']=='done' and state['completed']==60
    dirs={'classic':EXPORT/(song+' 经典 升5'),
          'selected':EXPORT/(song+f" 精训{state['best']}轮 升5")}
    meta={k:read(d/'处理记录.json') for k,d in dirs.items()}
    a,b=meta.values()
    assert all(a.get(k)==b.get(k) for k in ('input_sha256','guide_processing','voice_semitones',
        'backing_semitones','full_song','index_rate','room','vocal_gain_db','compress','lift',
        'instrumental_sections_seconds','formant_semitones','samples_per_channel'))
    assert a['model_sha256']==digest(verified('tomori/tomori.pth'))
    assert b['model_sha256']==state['best_sha'] and a['full_song'] and a['voice_semitones']==5
    for name in ('01_原人声.wav','02_原伴奏.wav','07_混音用伴奏.wav'):
        paths=[d/name for d in dirs.values()]
        if not same_stem(*paths):
            with sf.SoundFile(paths[0]) as f1,sf.SoundFile(paths[1]) as f2:
                assert f1.frames==f2.frames and f1.samplerate==f2.samplerate
                assert all(np.max(abs(x-f2.read(len(x))))<1e-5 for x in f1.blocks(blocksize=65536))
    source=ROOT/'输入'/a['input']
    assert digest(source)==a['input_sha256']
    masters={k:next(d.glob('成品*.wav')) for k,d in dirs.items()}
    report=dict(best_epoch=state['best'],guide=a['guide_processing'],input_sha256=a['input_sha256'])
    lead=mono(dirs['classic']/'01_原人声.wav')
    wave={k:mono(d/'05_AI干声.wav') for k,d in dirs.items()}
    p=praat(lead)
    energy=audio.rms10(lead,16000)
    report['praat']={k:compare_pitch(p,praat(y),energy,5) for k,y in wave.items()}
    print('Praat',report['praat'],flush=True)
    report['speaker']=speakers({'source':lead,**wave},p,energy,5)
    print('WeSpeaker',report['speaker']['voiced'],report['speaker']['c5'],flush=True)
    report['rmvpe']={}
    with torch.inference_mode():
        net=RMVPE(str(verified('rmvpe.pt')),False,device=device)
        for k,d in dirs.items():
            buf=io.StringIO()
            with contextlib.redirect_stdout(buf):measure(d,source,net)
            result=json.loads(buf.getvalue().split(d.name,1)[1])
            report['rmvpe'][k]=dict(**result,model=meta[k]['model_sha256'],
                sha256=digest(masters[k]),lufs=meta[k]['final_lufs'])
            print(k,result['upper_decile'],result['target_c5'],flush=True)
    report['sample']=sample(song,list(masters.values()))
    out=HOME/'精训'/(song+'对照实测.json')
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),'utf8')
    print(out,report['sample'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('song',choices=STARTS.keys())
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(2)
    run(args.song,args.device)
