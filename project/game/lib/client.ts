'use client';
import { useCallback, useEffect, useState } from 'react';
import type { Snapshot } from './game';
export type Active = Extract<Snapshot,{players:unknown}> & {local?:boolean};
export type View = Snapshot & {local?:boolean};
export async function action<T=Active>(name:string,body:Record<string,unknown>={}):Promise<T>{
  const response=await fetch('/api/game',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:name,...body})});
  const value=await response.json();if(!response.ok)throw new Error(value.error||'Please retry.');return value;
}
export function useGame(room:string){
  const [state,setState]=useState<View|null>(null),[error,setError]=useState(''),[connected,setConnected]=useState(false);
  const refresh=useCallback(async()=>{
    if(!room)return;
    try{const response=await fetch(`/api/game?room=${encodeURIComponent(room)}`,{cache:'no-store'});const value=await response.json();if(!response.ok)throw new Error(value.error);setState(value);setError('');setConnected(true);}
    catch(e){setConnected(false);setError(e instanceof Error?e.message:'Reconnecting…');}
  },[room]);
  useEffect(()=>{let stopped=false,timer:ReturnType<typeof setTimeout>;async function poll(){if(stopped)return;await refresh();if(!stopped)timer=setTimeout(poll,1200);}poll();return()=>{stopped=true;clearTimeout(timer);};},[refresh]);
  return {state,error,connected,refresh,setState};
}
export function km(value:number|null|undefined){if(value==null)return '—';return value<1?`${Math.round(value*1000)} m`:`${value.toFixed(1)} km`;}
export function color(id:string){if(id==='truth')return '#ef6b35';if(id==='model')return '#3957dc';let n=0;for(const c of id)n=(n*31+c.charCodeAt(0))>>>0;return `hsl(${n%360}, 52%, 40%)`;}
