import { randomUUID } from 'node:crypto';
import { NextRequest } from 'next/server';
import { change } from '@/lib/store';
import { ACTIVE_DEMO,activeDemo } from '@/lib/demo';
import { GameError,workerPoll,workerResult } from '@/lib/game';
import { prepareReferences,saveReferences,removeReferences } from '@/lib/references';
import { equal,json,failure } from '@/lib/auth';
export const runtime='nodejs';
async function discardUnused(keys:string[]){const state=await activeDemo(),used=new Set(state.rounds.flatMap(r=>(r.references||[]).map(ref=>ref.assetKey)));await removeReferences(keys.filter(key=>!used.has(key)));}
export async function POST(req:NextRequest){try{
  const key=process.env.WORKER_SECRET;
  if(!key||!equal(req.headers.get('authorization')||'',`Bearer ${key}`))throw new GameError('Worker authentication failed.',401);
  const raw=await req.text();if(raw.length>3200000)throw new GameError('Prediction payload is too large.',413);
  const body=JSON.parse(raw);
  if(typeof body.workerId!=='string'||!body.workerId||body.workerId.length>100)throw new GameError('Missing worker identity.');
  await activeDemo();
  if(body.action==='poll'||body.action==='heartbeat'){
    const {result}=await change(ACTIVE_DEMO,g=>workerPoll(g,body.workerId,!!body.ready,randomUUID()));
    return json({job:body.action==='poll'?result:null});
  }
  if(body.action==='result'){
    const before=await activeDemo(),round=before.rounds[before.index];
    if(body.sessionId!==before.sessionId||before.phase!=='guessing'||round?.id!==body.roundId||!round?.lease||round.lease.worker!==body.workerId||round.lease?.token!==body.lease||round.lease.until<Date.now())throw new GameError('Round closed or prediction lease expired.',409);
    if(round.model||round.modelError)return json({ok:true});
    const prepared=body.error?[]:prepareReferences(body.references,body.prediction,before.sessionId,round.id,body.lease);
    let references=prepared.map(r=>r.reference);
    try{await saveReferences(prepared);}catch{console.error('Reference upload unavailable; preserving coordinate prediction.');await discardUnused(references.map(r=>r.assetKey)).catch(()=>{});references=[];}
    try{
      const {game}=await change(ACTIVE_DEMO,g=>{
        if(body.sessionId!==g.sessionId)throw new GameError('Demo reset; result discarded.',409);
        workerResult(g,body.workerId,{...body,references});
      });return json({ok:true,sessionId:game.sessionId,referencesAvailable:references.length===5});
    }catch(error){await discardUnused(references.map(r=>r.assetKey)).catch(()=>{});throw error;}
  }
  throw new GameError('Unknown worker action.');
}catch(e){return failure(e);}}
