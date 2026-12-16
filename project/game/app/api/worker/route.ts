import { randomUUID } from 'node:crypto';
import { NextRequest } from 'next/server';
import { change } from '@/lib/store';
import { GameError, workerPoll, workerResult } from '@/lib/game';
import { equal, code, json, failure } from '@/lib/auth';
export const runtime='nodejs';
export async function POST(req:NextRequest){try{
  const key=process.env.WORKER_SECRET;
  if(!key||!equal(req.headers.get('authorization')||'',`Bearer ${key}`))throw new GameError('Worker authentication failed.',401);
  const body=await req.json(),room=code(body.code);
  if(typeof body.workerId!=='string'||body.workerId.length>100)throw new GameError('Missing worker identity.');
  if(body.action==='poll'||body.action==='heartbeat'){
    const {result}=await change(room,g=>workerPoll(g,body.workerId,!!body.ready,randomUUID()));
    return json({job:body.action==='poll'?result:null});
  }
  if(body.action==='result'){
    await change(room,g=>workerResult(g,body.workerId,body));return json({ok:true});
  }
  throw new GameError('Unknown worker action.');
}catch(e){return failure(e);}}
