import { randomBytes, randomUUID } from 'node:crypto';
import { NextRequest } from 'next/server';
import { catalog } from '@/lib/catalog';
import { create, read, change, storageMode } from '@/lib/store';
import { GameError, newGame, snapshot, join, hostAction, submit } from '@/lib/game';
import { host, player, cookie, sign, sameOrigin, equal, code, json, failure } from '@/lib/auth';
export const runtime='nodejs';
export const dynamic='force-dynamic';
export async function GET(req:NextRequest){try{
  const room=req.nextUrl.searchParams.get('room');
  if(!room)return json({host:host(req),local:storageMode()==='memory'});
  const key=code(room),{state}=await read(key),session=player(req,key);
  return json({...snapshot(state,host(req)?'host':session?'player':'guest',session?.id),local:storageMode()==='memory'});
}catch(e){return failure(e);}}
export async function POST(req:NextRequest){try{
  sameOrigin(req);if(Number(req.headers.get('content-length')||0)>4096)throw new GameError('Request is too large.',413);
  const body=await req.json();
  if(body.action==='login'){
    if(!process.env.HOST_PASSWORD)throw new GameError('Set HOST_PASSWORD before hosting.',503);
    if(typeof body.password!=='string'||!equal(body.password,process.env.HOST_PASSWORD))throw new GameError('Incorrect host password.',401);
    const res=json({ok:true});cookie(res,'geo_host',sign({role:'host'}));return res;
  }
  if(body.action==='create'){
    if(!host(req))throw new GameError('Host sign-in required.',401);
    let room='';
    for(let i=0;i<5;i++){room=Array.from(randomBytes(6),b=>'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'[b%32]).join('');try{await create(newGame(room,catalog));break;}catch(e){if(!(e instanceof GameError)||e.status!==409||i===4)throw e;}}
    return json({code:room});
  }
  const room=code(body.code);
  if(body.action==='join'){
    const existing=player(req,room),id=existing?.id||randomUUID();
    const {game}=await change(room,g=>join(g,id,String(body.name||'')));
    const res=json(snapshot(game,'player',id));cookie(res,`geo_player_${room}`,sign({role:'player',code:room,id}));return res;
  }
  if(body.action==='submit'){
    const s=player(req,room);if(!s?.id)throw new GameError('Join this room first.',401);
    const {game}=await change(room,g=>submit(g,s.id!,String(body.roundId),body.guess));return json(snapshot(game,'player',s.id));
  }
  if(!host(req))throw new GameError('Host sign-in required.',401);
  const {game}=await change(room,g=>hostAction(g,body.action));return json(snapshot(game,'host'));
}catch(e){return failure(e);}}
