'use client';
import { Active, color, km } from '@/lib/client';
import type { Pin } from './Map';
export function Brand(){return <a className="brand" href="/">dónde<span>↗</span></a>;}
export function Connection({online}:{online:boolean}){return <span className={`connection ${online?'online':''}`}><i/>{online?'Connected':'Reconnecting'}</span>;}
export function pinsFor(state:Active,showReferences=false):Pin[]{
 if(!state.truth)return [];
 const selected=showReferences?state.references.find(r=>r.selected):undefined;
 return [{...state.truth,id:'truth',name:'Actual location'},...state.players.filter(p=>p.guess).map(p=>({...p.guess!,id:p.id,name:p.model&&selected?`${p.name} · reference ${selected.rank} (prediction location)`:p.name,referenceRank:p.model?selected?.rank:undefined})),...(showReferences?state.references.filter(r=>!r.selected).map(r=>({latitude:r.latitude,longitude:r.longitude,id:`reference-${r.rank}`,name:`Retrieved reference ${r.rank}`,referenceRank:r.rank,reference:true})):[])];
}
export function PlayerList({state,highlight,onHighlight}:{state:Active;highlight?:string;onHighlight?:(id:string)=>void}){
 const results=state.phase==='reveal'||state.phase==='finished';
 return <div className="player-list">{state.players.map((p,i)=><button type="button" className={`player-row ${p.model?'model-row':''} ${highlight===p.id?'row-highlight':''}`} key={p.id} onClick={()=>onHighlight?.(p.id)}>
   <span className="player-avatar" style={{background:color(p.id)}}>{results?i+1:p.model?'M':p.name.charAt(0).toUpperCase()}</span>
   <span className="player-name">{p.name}{p.model&&<small>THE MODEL</small>}</span>
   {results?<span className="player-error">{km(state.phase==='finished'?p.completed?p.totalKm:null:p.errorKm)}{state.phase==='finished'&&<><small>Mean error: {km(p.meanKm)}</small><small>{p.completed}/{state.playedRoundCount} rounds</small></>}</span>:<span className={`player-status status-${p.status}`}>{p.status==='submitted'?'✓ Submitted':p.status==='predicting'?'◌ Predicting':p.status==='loading'?'◌ Loading':p.status==='ready'?'✓ Ready':p.status==='thinking'?(state.phase==='lobby'?'Joined':'Thinking'):p.status==='offline'?'Offline':'Unavailable'}</span>}
 </button>)}</div>;
}
export function Legend({references=false}:{references?:boolean}){return <div className="map-legend"><span><i style={{background:color('truth')}}/>Actual location</span><span><i style={{background:color('model')}}/>GeoGuessr AI</span>{references&&<span><i className="reference-legend-key"/>References 1–5 · selected at AI pin</span>}<span>Tap a pin or name to highlight</span></div>;}
