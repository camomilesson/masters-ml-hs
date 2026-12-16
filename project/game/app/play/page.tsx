'use client';
import { useEffect, useState } from 'react';
import GameMap from '@/components/GameMap';
import { Brand, Connection, Legend, pinsFor, PlayerList } from '@/components/Shared';
import { action, Active, km, useGame } from '@/lib/client';
import type { Point } from '@/lib/game';
export default function Play(){
 const [room,setRoom]=useState(''),[name,setName]=useState(''),[draft,setDraft]=useState<Point|null>(null),[busy,setBusy]=useState(false),[error,setError]=useState(''),[highlight,setHighlight]=useState('');
 const {state:raw,error:networkError,connected,refresh}=useGame(room);const state=raw&&'players'in raw?raw as Active:null;
 useEffect(()=>{setRoom((new URLSearchParams(location.search).get('room')||'').toUpperCase());},[]);
 useEffect(()=>{setDraft(null);setError('');},[state?.roundId]);
 if(!room)return <main className="entry"><Brand/><div className="entry-content compact"><h1>Find your room.</h1><p>Scan the QR code on the projector or enter the room code.</p><a className="primary" href="/">Enter room code →</a></div></main>;
 if(!state)return <main className="entry player-entry"><Brand/><div className="entry-content compact"><p className="eyebrow">ROOM {room}</p><h1>You versus<br/>the model.</h1>{raw?.phase&&raw.phase!=='lobby'?<p>This game has started. Joining is closed. If you already joined, use the same browser to reconnect.</p>:<form onSubmit={async e=>{e.preventDefault();setBusy(true);setError('');try{await action('join',{code:room,name});await refresh();}catch(e){setError((e as Error).message);}finally{setBusy(false);}}}><label htmlFor="name">WHAT SHOULD WE CALL YOU?</label><input id="name" autoComplete="nickname" maxLength={24} placeholder="Your name" value={name} onChange={e=>setName(e.target.value)} required/><button className="primary large" disabled={busy||!raw}>Join the game ↗</button></form>}{(error||networkError)&&<p className="error" role="alert">{error||networkError}</p>}</div></main>;
 const me=state.players.find(p=>p.id===state.playerId),revealed=state.phase==='reveal'||state.phase==='finished',locked=!!state.ownGuess;
 return <main className="player-shell"><header className="topbar"><Brand/><div className="header-right"><span className="your-name">{me?.name}</span><Connection online={connected}/></div></header>
 {(error||networkError)&&<div className="error notice" role="alert">{error||networkError}</div>}
 {state.phase==='lobby'?<section className="player-wait"><span className="waiting-mark">↗</span><p className="eyebrow">YOU’RE IN, {me?.name?.toUpperCase()}</p><h1>Trust your<br/>sense of place.</h1><p>Watch the projector.<br/>Your host will start the first round.</p><span className="waiting-count">{state.players.length-1} players in the room</span></section>:<>
 <div className="player-round-title"><span className="eyebrow">{state.phase==='finished'?'FINAL RESULTS':`ROUND ${state.roundNumber} / ${state.roundCount}`}</span><h1>{state.phase==='finished'?'How did you do?':revealed?'The reveal.':locked?'Guess locked.':'Where are we?'}</h1></div>
 {state.photo&&<img className="player-photo" src={state.photo.path} alt="Street-level view somewhere in mainland Spain"/>}
 <div className="player-map"><GameMap pins={revealed?pinsFor(state):[]} choice={draft||state.ownGuess} onPick={setDraft} locked={locked||revealed||!connected} fitKey={`${state.roundId}-${state.phase}`} highlight={highlight} onHighlight={setHighlight}/></div>
 {revealed?<section className="player-results"><Legend/><div className="your-error"><span>{state.phase==='finished'?'YOUR TOTAL ERROR':'YOUR DISTANCE ERROR'}</span><strong>{km(state.phase==='finished'?me?.completed?me.totalKm:null:me?.errorKm)}</strong></div><PlayerList state={state} highlight={highlight} onHighlight={setHighlight}/><p className="muted">{state.phase==='finished'?'Thanks for playing. Look up for the final results.':'Look up. Your host will start the next round.'}</p></section>:<div className="submit-bar">{locked?<><strong>✓ Your guess is submitted</strong><span>Wait for the reveal on the projector.</span></>:<><span>{draft?'Happy with your pin? Lock it in.':'Zoom in, then tap the map to place your pin.'}</span><button className="primary large" disabled={!draft||busy||!connected} onClick={async()=>{if(!draft)return;setBusy(true);setError('');try{await action('submit',{code:room,roundId:state.roundId,guess:draft});await refresh();}catch(e){setError((e as Error).message);await refresh();}finally{setBusy(false);}}}>{busy?'Submitting…':'Submit my guess ↗'}</button></>}</div>}
 </>}
 </main>;
}
