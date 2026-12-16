'use client';
import { useEffect,useRef,useState } from 'react';

type Transform={scale:number;x:number;y:number};
const initial:Transform={scale:1,x:0,y:0};
export default function PhotoViewer({src,thumbnailSrc=src,label='Enlarge photo',dialogLabel='Full-screen photo',alt='Street-level view somewhere in mainland Spain',className=''}:{src:string;thumbnailSrc?:string;label?:string;dialogLabel?:string;alt?:string;className?:string}){
 const dialog=useRef<HTMLDialogElement>(null),viewport=useRef<HTMLDivElement>(null),button=useRef<HTMLButtonElement>(null);
 const [open,setOpen]=useState(false),[view,setView]=useState(initial);
 const current=useRef(initial),pointers=useRef(new Map<number,{x:number;y:number}>()),gesture=useRef<{distance:number;center:{x:number;y:number};view:Transform}|null>(null);
 function update(next:Transform){current.current=next;setView(next);}
 function close(){dialog.current?.close();setOpen(false);pointers.current.clear();gesture.current=null;button.current?.focus();}
 function zoom(scale:number,center={x:0,y:0}){const old=current.current,next=Math.min(6,Math.max(1,scale)),ratio=next/old.scale;update(next===1?initial:{scale:next,x:center.x-(center.x-old.x)*ratio,y:center.y-(center.y-old.y)*ratio});}
 function begin(){const points=[...pointers.current.values()];if(!points.length){gesture.current=null;return;}gesture.current={distance:points.length>1?Math.hypot(points[1].x-points[0].x,points[1].y-points[0].y):0,center:points.length>1?{x:(points[0].x+points[1].x)/2,y:(points[0].y+points[1].y)/2}:points[0],view:{...current.current}};}
 useEffect(()=>{if(!open)return;const previous=document.body.style.overflow;document.body.style.overflow='hidden';return()=>{document.body.style.overflow=previous;};},[open]);
 return <><button ref={button} className={`photo-expand ${className}`} onClick={()=>{update(initial);setOpen(true);dialog.current?.showModal();}} aria-label={label}><img loading="lazy" className="player-photo" src={thumbnailSrc} alt={alt}/><span>Tap to enlarge ⤢</span></button>
 <dialog ref={dialog} className="photo-dialog" aria-label={dialogLabel} onCancel={e=>{e.preventDefault();close();}} onClose={()=>setOpen(false)}>
  <div className="photo-viewer-top"><span>LOOK CLOSELY</span><button onClick={close} aria-label="Close photo">Close ✕</button></div>
  <div ref={viewport} className="photo-viewport" onDoubleClick={()=>zoom(current.current.scale>1?1:3)} onWheel={e=>{const box=viewport.current!.getBoundingClientRect();zoom(current.current.scale*Math.exp(-e.deltaY*.002),{x:e.clientX-box.left-box.width/2,y:e.clientY-box.top-box.height/2});}} onPointerDown={e=>{e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);pointers.current.set(e.pointerId,{x:e.clientX,y:e.clientY});begin();}} onPointerMove={e=>{
   if(!pointers.current.has(e.pointerId)||!gesture.current)return;
   pointers.current.set(e.pointerId,{x:e.clientX,y:e.clientY});const points=[...pointers.current.values()],g=gesture.current;
   if(points.length>=2&&g.distance){
    const scale=Math.min(6,Math.max(1,g.view.scale*Math.hypot(points[1].x-points[0].x,points[1].y-points[0].y)/g.distance));const ratio=scale/g.view.scale,box=viewport.current!.getBoundingClientRect();
    const start={x:g.center.x-box.left-box.width/2,y:g.center.y-box.top-box.height/2},center={x:(points[0].x+points[1].x)/2-box.left-box.width/2,y:(points[0].y+points[1].y)/2-box.top-box.height/2};
    update(scale===1?initial:{scale,x:center.x-(start.x-g.view.x)*ratio,y:center.y-(start.y-g.view.y)*ratio});
   }else if(g.view.scale>1)update({...g.view,x:g.view.x+points[0].x-g.center.x,y:g.view.y+points[0].y-g.center.y});
  }} onPointerUp={e=>{pointers.current.delete(e.pointerId);begin();}} onPointerCancel={e=>{pointers.current.delete(e.pointerId);begin();}}>
   <img draggable={false} src={open?src:undefined} alt={alt} style={{transform:`translate(${view.x}px,${view.y}px) scale(${view.scale})`}}/>
  </div>
  <div className="photo-viewer-bottom"><span>Pinch to zoom · Drag to explore</span><div><button aria-label="Zoom out" onClick={()=>zoom(current.current.scale/1.5)}>−</button><button aria-label="Reset photo zoom" onClick={()=>update(initial)}>{Math.round(view.scale*100)}%</button><button aria-label="Zoom in" onClick={()=>zoom(current.current.scale*1.5)}>+</button></div></div>
 </dialog></>;
}
