import { randomUUID } from 'node:crypto';
import { NextRequest } from 'next/server';
import { change } from '@/lib/store';
import { ACTIVE_DEMO,activeDemo } from '@/lib/demo';
import { GameError,workerPoll,workerResult } from '@/lib/game';
import { equal,json,failure } from '@/lib/auth';
export const runtime='nodejs';
export async function POST(req:NextRequest){try{
  const key=process.env.WORKER_SECRET;
  if(!key||!equal(req.headers.get('authorization')||'',`Bearer ${key}`))throw new GameError('Worker authentication failed.',401);
  const body=await req.json();
  if(typeof body.workerId!=='string'||!body.workerId||body.workerId.length>100)throw new GameError('Missing worker identity.');
  await activeDemo();
  if(body.action==='poll'||body.action==='heartbeat'){
    const {result}=await change(ACTIVE_DEMO,g=>workerPoll(g,body.workerId,!!body.ready,randomUUID()));
    return json({job:body.action==='poll'?result:null});
  }
  if(body.action==='result'){
    const {game}=await change(ACTIVE_DEMO,g=>{
      if(body.sessionId!==g.sessionId)throw new GameError('Demo reset; result discarded.',409);
      workerResult(g,body.workerId,body);
    });return json({ok:true,sessionId:game.sessionId});
  }
  throw new GameError('Unknown worker action.');
}catch(e){return failure(e);}}
