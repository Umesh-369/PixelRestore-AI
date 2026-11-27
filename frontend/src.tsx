import React, {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import './style.css'

type Limits = {max_pixels:number; max_side:number; max_bytes:number}
type Scores = {psnr:number; ssim:number; mse:number; ms:number}
type ModelInfo = {params:number; epochs:number; train_images:number; best_epoch:number; sha256:string}
type Report = {summary:Record<string,Record<string,Scores>>; counts:Record<string,number>; params:number; best_epoch:number; device:string; history:{epoch:number}[]; models?:Record<string,ModelInfo>; examples?:Record<string,string>}
const names:Record<string,string> = {srcnn:'SRCNN',fsrcnn:'FSRCNN (residual)',bicubic:'Bicubic',bilinear:'Bilinear',nearest:'Nearest neighbor'}
const engines:Record<string,string> = {realesrgan:'Real-ESRGAN · pretrained GAN',srcnn:'SRCNN · self-trained',fsrcnn:'Residual FSRCNN · self-trained',bicubic:'Bicubic · interpolation baseline',bilinear:'Bilinear · interpolation baseline',nearest:'Nearest · interpolation baseline'}
const resolutions:Record<string,number[]> = {'Full HD':[1920,1080],'2K DCI':[2048,1080],'4K UHD':[3840,2160],'8K UHD':[7680,4320]}
const tabs = ['Restoration Studio','Comparison Lab','Research Dashboard']
const sample = '/api/figures/sample.png'

async function request(url:string, init?:RequestInit) {
  const res = await fetch(url,init)
  if (!res.ok) throw Error((await res.json().catch(()=>({}))).detail || 'Request failed. Check the local server.')
  return res
}
function useBlobUrl(blob:Blob|null) {
  const [url,setUrl] = useState('')
  useEffect(()=>{const u = blob ? URL.createObjectURL(blob) : '';setUrl(u);return ()=>{if(u)URL.revokeObjectURL(u)}},[blob])
  return url
}
function BenchmarkDetail({dataset, image, methods}:{dataset:string; image:string; methods:string[]}) {
  const [zoom,setZoom]=useState(2),[x,setX]=useState(50),[y,setY]=useState(50)
  const [errors,setErrors]=useState(false)
  return <section className="panel"><div className="strip"><h2>Ground-truth comparison</h2>
    <label><input type="checkbox" checked={errors} onChange={e=>setErrors(e.target.checked)}/> Error heatmaps</label></div>
    <p>{dataset} · {image} · {errors?'Absolute luminance error. Black is zero, yellow is 16 or more levels on the 8-bit scale.':'All panels show the same location and magnification.'}</p>
    <div className="bench-controls"><label>Detail zoom <select value={zoom} onChange={e=>setZoom(+e.target.value)}>{[1,2,4,8].map(n=><option key={n} value={n}>{n}×</option>)}</select></label>
    <label>Horizontal <input type="range" value={x} onChange={e=>setX(+e.target.value)}/></label>
    <label>Vertical <input type="range" value={y} onChange={e=>setY(+e.target.value)}/></label></div>
    <div className="bench-grid">{['reference',...methods].map(m=><div key={m}><h3>{names[m]||'Ground truth'}</h3>
      <div className="zoom"><img style={{width:'100%',transform:'scale('+zoom+')',transformOrigin:x+'% '+y+'%'}} src={'/api/figures/'+dataset+'-'+m+(errors&&m!=='reference'?'-error':'')+'.png'} alt={dataset+' '+m+(errors&&m!=='reference'?' absolute error':' detail')}/></div></div>)}</div></section>
}
function Research({data}:{data:Report|null}) {
  const [dataset,setDataset]=useState('DIV2K')
  if(!data)return <section className="panel">Benchmark results are unavailable. Run evaluate.py.</section>
  const scores=data.summary[dataset], delta=scores.srcnn.psnr-scores.bicubic.psnr
  return <><section className="panel"><div className="strip"><h2>Held-out benchmarks</h2><select aria-label="Benchmark dataset" value={dataset} onChange={e=>setDataset(e.target.value)}>{Object.keys(data.summary).map(d=><option key={d}>{d}</option>)}</select></div>
    <p>{data.counts[dataset]} {dataset==='DIV2K'?'center crops':'images'} · 2× reconstruction · luminance, 2 px border shave</p>
    <div className="scroll"><table><thead><tr>{['Method','PSNR / dB','SSIM','MSE / [0,1]','Latency / ms'].map(h=><th key={h}>{h}</th>)}</tr></thead><tbody>{Object.entries(scores).map(([k,v])=><tr key={k}><td>{names[k]}</td><td>{v.psnr.toFixed(3)}</td><td>{v.ssim.toFixed(4)}</td><td>{v.mse.toFixed(6)}</td><td>{v.ms.toFixed(2)}</td></tr>)}</tbody></table></div>
    <p>Preliminary SRCNN results on {dataset} averaged {Math.abs(delta).toFixed(3)} dB {delta>=0?'above':'below'} bicubic.</p><a href="/api/figures/benchmarks.csv" download>Download per-image CSV</a></section>
    {data.examples?.[dataset]&&<BenchmarkDetail dataset={dataset} image={data.examples[dataset]} methods={Object.keys(scores).filter(k=>!['nearest','bilinear'].includes(k))}/>}
    <section className="panel"><h2>Training experiment</h2><p>SRCNN · {data.models?.srcnn.train_images??64} DIV2K training images · 8 validation images · {data.history.length} epochs · lowest validation MSE at epoch {data.best_epoch}</p><img className="graph" src="/api/figures/loss.png" alt="SRCNN training and validation mean squared error by epoch"/>
    {data.models?.fsrcnn&&<><p>Residual FSRCNN · {data.models.fsrcnn.epochs} epochs · selected epoch {data.models.fsrcnn.best_epoch} · {data.models.fsrcnn.params.toLocaleString()} parameters. A 5×5 filter extracts 32 LR features. A 1×1 layer shrinks them to 8 channels, two 3×3 layers map them, and a 1×1 layer expands to 32 channels. A stride-2 transposed convolution predicts a correction to bicubic luminance.</p><img className="graph" src="/api/figures/fsrcnn-loss.png" alt="FSRCNN training and validation mean squared error by epoch"/></>}</section>
    <section className="panel"><h2>SRCNN architecture</h2><div className="pipeline">{['Bicubic Y','9×9 · 64 + ReLU','1×1 · 32 + ReLU','5×5 · 1','Restored Y'].map(x=><span key={x}>{x}</span>)}</div><p>{data.params.toLocaleString()} learned parameters · benchmark device {data.device}</p></section></>
}

function App(){
 const [tab,setTab]=useState(0),[device,setDevice]=useState('Connecting'),[methods,setMethods]=useState<Record<string,boolean>>({})
 const [report,setReport]=useState<Report|null>(null),[file,setFile]=useState<File|null>(null),[method,setMethod]=useState('realesrgan')
 const [result,setResult]=useState<Blob|null>(null),[ms,setMs]=useState(0),[size,setSize]=useState([0,0])
 const [compare,setCompare]=useState<{bicubic:Blob;srcnn:Blob}|null>(null),[busy,setBusy]=useState(false),[err,setErr]=useState('')
 const [split,setSplit]=useState(50),[zoom,setZoom]=useState(3),[drag,setDrag]=useState(false)
 const [target,setTarget]=useState('4K UHD'),[custom,setCustom]=useState([3840,2160])
 const [mode,setMode]=useState('fit'),[preset,setPreset]=useState('natural'),[format,setFormat]=useState('png')
 const [actual,setActual]=useState([0,0]),[passes,setPasses]=useState(''),[progress,setProgress]=useState(0)
 const [viewZoom,setViewZoom]=useState(1),[region,setRegion]=useState([50,50])
 const gan=method==='realesrgan', [tw,th]=resolutions[target]??custom
 const validTarget=tw>=1&&th>=1&&Number.isInteger(tw)&&Number.isInteger(th)&&Math.max(tw,th)<=8192&&tw*th<=7680*4320
 const input=useRef<HTMLInputElement>(null), source=useBlobUrl(file), output=useBlobUrl(result)
 const [limits,setLimits]=useState<Limits|null>(null)
 const [checking,setChecking]=useState(false)
 const selection=useRef(0)
 const bicubicUrl=useBlobUrl(compare?.bicubic??null), srcnnUrl=useBlobUrl(compare?.srcnn??null)
 useEffect(()=>{request('/api/limits').then(r=>r.json()).then(setLimits)
   .catch(()=>setErr('Upload limits unavailable. Refresh after restarting the API.'))},[])
 useEffect(()=>{Promise.all([request('/api/health').then(r=>r.json()).then(d=>setDevice(d.device)),request('/api/models').then(r=>r.json()).then(setMethods)]).catch(()=>setDevice('Offline'))
 request('/api/benchmarks').then(r=>r.json()).then(setReport).catch(()=>{})
 request(sample).then(r=>r.blob()).then(b=>setFile(old=>old??new File([b],'DIV2K-0809.png',{type:'image/png'}))).catch(()=>{})
 },[])
 async function choose(f?:File){
   if(!f || !limits)return
   const id=++selection.current
   setChecking(true)
   setErr('')
   let url=''
   try {
     if(f.size>limits.max_bytes)throw Error('Upload exceeds '+limits.max_bytes/1048576+' MiB.')
     const sig=new Uint8Array(await f.slice(0,8).arrayBuffer())
     const png=[137,80,78,71,13,10,26,10].every((byte,i)=>sig[i]===byte)
     if(!png && !(sig[0]===255 && sig[1]===216))throw Error('Choose a PNG or JPEG image.')
     url=URL.createObjectURL(f)
     const preview=new Image()
     preview.src=url
     await preview.decode().catch(()=>{throw Error('Unreadable or damaged image.')})
     const w=preview.naturalWidth,h=preview.naturalHeight
     if(Math.max(w,h)>limits.max_side)throw Error('Input is '+w+' × '+h+'. Maximum length per side is '+limits.max_side+' px.')
     if(w*h>limits.max_pixels)throw Error('Input has '+(w*h).toLocaleString()+' pixels. Maximum is '+limits.max_pixels.toLocaleString()+' pixels.')
     if(id!==selection.current)return
     setResult(null);setCompare(null);setSize([w,h]);setFile(f);setErr('')
   } catch(e){if(id===selection.current)setErr((e as Error).message)}
   finally{if(url)URL.revokeObjectURL(url);if(id===selection.current)setChecking(false)}
 }
 async function processImage(lab:boolean){
 if(!file)return
 setBusy(true);setProgress(0);setErr('')
 let timer:ReturnType<typeof setInterval>|undefined, polling=false, active=true
 try{const body=new FormData();body.append('file',file)
 const run=(algorithm:string)=>request('/api/restore?method='+algorithm,{method:'POST',body})
 if(lab){
   const bicubic=await (await run('bicubic')).blob()
   const srcnn=await (await run('srcnn')).blob()
   setCompare({bicubic,srcnn})
 } else {
   let res:Response
   if(gan){
     const job=crypto.randomUUID()
     const params=new URLSearchParams({width:String(tw),height:String(th),mode,preset,format,job})
     timer=setInterval(async()=>{
       if(polling)return
       polling=true
       try{const status=await (await request('/api/progress/'+job)).json()
         if(active)setProgress(p=>Math.max(p,status.percent))
       }catch{}finally{polling=false}
     },700)
     res=await request('/api/uhd?'+params,{method:'POST',body})
   }else res=await run(method)
   setActual([Number(res.headers.get('X-Width')),Number(res.headers.get('X-Height'))])
   setPasses((res.headers.get('X-Neural-Passes')||'').split(',').filter(Boolean).map(v=>v+'×').join(' → '))
   setViewZoom(1);setRegion([50,50])
   setResult(await res.blob());setMs(Number(res.headers.get('X-Inference-Ms')))
 }
 }catch(e){setErr((e as Error).message)}finally{active=false;clearInterval(timer);setBusy(false)}
 }
 const width=size[0],height=size[1]
 const ratio=Math.min(tw/width,th/height)
 const planned=tab===0&&gan?(mode==='fit'?[Math.max(1,Math.round(width*ratio)),Math.max(1,Math.round(height*ratio))]:[tw,th]):[width*2,height*2]
 const transform={transform:'scale('+viewZoom+')',transformOrigin:region[0]+'% '+region[1]+'%'}
 const ext=gan?format:'png'
 return <><header><div className="wrap strip"><div className="brand"><i aria-hidden="true">▦</i> PixelRestore <em>AI</em></div><span className="device">{device}</span></div></header>
 <main className="wrap"><nav aria-label="Workspace">{tabs.map((t,i)=><button key={t} aria-current={tab===i?'page':undefined} onClick={()=>setTab(i)}>{t}</button>)}</nav>
 <div className="pagehead"><div><h1>{tabs[tab]}</h1><p>{['Reconstruct a higher-resolution image and inspect the recovered detail.','Inspect the same source across two reconstruction methods.','Explore the measured performance of the trained SRCNN.'][tab]}</p></div><span className="scale">{tab===0&&gan?'8K':'2×'} <small>{tab===0&&gan?'MAX OUTPUT':'SUPER-RESOLUTION'}</small></span></div>
 {err&&<p role="alert" className="error">{err}</p>}
 {tab===2?<Research data={report}/>:<div className="layout"><section className="panel viewer"><div className="strip"><h2>{tab===0?'Reconstruction preview':'Reconstruction comparison'}</h2><span className="mono">{width?width+' × '+height+' px':'—'}</span></div>
 {tab===0?<><div className="stage">{source?<div className="frame"><img style={output?transform:undefined} src={output||source} alt={output?'Restored image':'Input image'} onLoad={e=>{if(!output)setSize([e.currentTarget.naturalWidth,e.currentTarget.naturalHeight])}}/>{output&&<><div className="before-mask" style={{clipPath:'inset(0 '+(100-split)+'% 0 0)'}}><img className="before" style={{...transform,objectFit:gan&&mode==='crop'?'cover':'contain'}} src={source} alt="Low-resolution input"/></div><div className="line" style={{left:split+'%'}}/><input aria-label="Before and after divider" className="slider" type="range" value={split} onChange={e=>setSplit(+e.target.value)}/></>}</div>:<p>Choose an image to begin.</p>}</div>
 <div className="strip foot"><span>{output?'Input / '+(gan?'Real-ESRGAN':names[method]):'Input preview'}</span><span>{output?'Drag to compare':file?.name}</span></div>
 {output&&<div className="bench-controls"><label>Detail zoom <select value={viewZoom} onChange={e=>setViewZoom(+e.target.value)}>{Array.from({length:10},(_,i)=>i+1).map(n=><option key={n} value={n}>{n}×</option>)}</select></label>
 {['Horizontal','Vertical'].map((label,i)=><label key={label}>{label}<input aria-label={label+' region'} disabled={viewZoom===1} type="range" value={region[i]} onChange={e=>setRegion(region.map((old,j)=>i===j?+e.target.value:old))}/></label>)}</div>}</>:<>
 <div className="lab">{[['Input',source],['Bicubic',bicubicUrl],['SRCNN',srcnnUrl]].map(([label,url])=><div key={label}><h3>{label}</h3>{url?<img src={url} alt={label} onLoad={e=>{if(label==='Input')setSize([e.currentTarget.naturalWidth,e.currentTarget.naturalHeight])}}/>:<div className="empty">Awaiting comparison</div>}</div>)}</div>
 {compare&&<><div className="strip"><h2>Center detail</h2><label>Zoom <select value={zoom} onChange={e=>setZoom(+e.target.value)}>{[2,3,4,6].map(z=><option value={z} key={z}>{z}×</option>)}</select></label></div><div className="lab">{[source,bicubicUrl,srcnnUrl].map((url,i)=><div className="zoom" style={{aspectRatio:width+'/'+height}} key={i}><img src={url} alt={['Input detail','Bicubic detail','SRCNN detail'][i]} style={{transform:'scale('+zoom+')'}}/></div>)}</div></>}</>}
 </section><aside className="panel"><h2>{tab===0?'Restoration settings':'Comparison settings'}</h2><label className="field">Source image</label>
 <button className={'drop '+(drag?'active':'')} disabled={busy||!limits} onClick={()=>input.current?.click()} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);if(!busy)choose(e.dataTransfer.files[0])}}><b>＋</b> Drop or browse image<small>{limits?'PNG or JPEG · '+limits.max_bytes/1048576+' MiB · '+limits.max_pixels/1e6+' MP · '+limits.max_side+' px/side':'Loading upload limits…'}</small></button><input ref={input} hidden type="file" accept="image/png,image/jpeg" onChange={e=>{choose(e.target.files?.[0]);e.target.value=''}}/>
 {tab===0&&<label className="field">Algorithm<select disabled={busy} value={method} onChange={e=>{setMethod(e.target.value);setResult(null)}}>{Object.entries(engines).map(([k,v])=><option disabled={!methods[k]} key={k} value={k}>{v}</option>)}</select></label>}
  {tab===0&&gan&&<fieldset disabled={busy} onChange={()=>setResult(null)}>
 <p className="note">Real-ESRGAN can synthesize plausible texture, including facial detail.</p>
 {Object.keys(methods).length>0&&!methods.realesrgan&&<p role="alert" className="error">{'realesrgan' in methods?'Real-ESRGAN weights are missing. Restore the two pretrained checkpoints in results/ or select a different algorithm.':'This server is running an older PixelRestore API. Restart it from the updated project and refresh the studio.'}</p>}
 <label className="field">Resolution<select aria-label="Resolution" value={target} onChange={e=>setTarget(e.target.value)}>{[...Object.keys(resolutions),'Custom'].map(t=><option key={t}>{t}</option>)}</select></label>
 {target==='Custom'&&<div className="custom-size">{['Width','Height'].map((name,i)=><label key={name}>{name}<input type="number" min="1" max="8192" value={custom[i]||''} onChange={e=>setCustom(custom.map((v,j)=>i===j?Number(e.target.value):v))}/></label>)}</div>}
 {!validTarget&&<p className="error">Use whole pixels, up to 8192 per side and 33,177,600 total.</p>}
 <label className="field">Framing<select aria-label="Framing" value={mode} onChange={e=>setMode(e.target.value)}><option value="fit">Fit · preserve aspect ratio</option><option value="crop">Center crop · exact size</option><option value="pad">Black padding · exact size</option></select></label>
 <label className="field">Restoration preset<select value={preset} onChange={e=>setPreset(e.target.value)}><option value="natural">Natural</option><option value="balanced">Balanced</option><option value="high-detail">High Detail</option></select></label>
 <p className="note">{{natural:'Blends source texture back in for a gentler restoration.',balanced:'Retains more reconstructed texture with a lighter source blend.','high-detail':'Uses the full neural reconstruction.'}[preset]}</p>
 <label className="field">Download format<select aria-label="Download format" value={format} onChange={e=>setFormat(e.target.value)}>{['png','jpeg','webp'].map(f=><option key={f} value={f}>{f.toUpperCase()}</option>)}</select></label></fieldset>}
 <div className="readout"><span>Output dimensions</span><strong>{width&&(validTarget||!gan||tab===1)?(tab===0&&output?actual:planned).join(' × '):'—'}</strong></div><button className="primary w-full" disabled={!file||busy||checking||!limits||(tab===0?(!methods[method]||(gan&&!validTarget)):!methods.srcnn)} onClick={()=>processImage(tab===1)}>{busy?'Processing…':tab===0?'Restore image':'Run comparison'}</button>
 {busy&&<div role="status" className="status"><progress max={100} value={tab===0&&gan&&progress?progress:undefined}/>{tab===0&&gan&&progress?(progress>=95?'Encoding download…':progress+'% · restoring tiles'):'Processing image…'}</div>}
 {tab===0&&output&&<><div className="readout"><span>{gan?'Processing time':'Inference time'}</span><strong>{(ms/1000).toFixed(2)} s</strong></div>
 {passes&&<div className="readout"><span>Neural passes</span><strong>{passes}</strong></div>}
 <div className="readout"><span>File size</span><strong>{result?.size.toLocaleString()} bytes</strong></div>
 <a className="download" download={'pixelrestore-'+method+'-'+actual.join('x')+'.'+ext} href={output}>Download restored {ext.toUpperCase()}</a></>}
 </aside></div>}</main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
