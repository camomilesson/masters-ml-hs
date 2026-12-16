import { randomUUID } from 'node:crypto';
import { NextRequest } from 'next/server';
import { change, storageMode } from '@/lib/store';
import { removeReferences } from '@/lib/references';
import { ACTIVE_DEMO,activeDemo,roundPhotos } from '@/lib/demo';
import { GameError,snapshot,join,hostAction,submit,resetGame } from '@/lib/game';
import { host,player,cookie,sign,sameOrigin,equal,json,failure } from '@/lib/auth';
export const runtime='nodejs';
export const dynamic='force-dynamic';
export async function GET(req:NextRequest){try{
  const state=await activeDemo(),session=player(req,state.sessionId);
  return json({...snapshot(state,host(req)?'host':session?'player':'guest',session?.id),host:host(req),local:storageMode()==='memory'});
}catch(e){return failure(e);}}
export async function POST(req:NextRequest){try{
  sameOrigin(req);if(Number(req.headers.get('content-length')||0)>4096)throw new GameError('Request is too large.',413);
  const body=await req.json();
  if(body.action==='login'){
    if(!process.env.HOST_PASSWORD)throw new GameError('Set HOST_PASSWORD before hosting.',503);
    if(typeof body.password!=='string'||!equal(body.password,process.env.HOST_PASSWORD))throw new GameError('Incorrect host password.',401);
    const res=json({ok:true});cookie(res,'geo_host',sign({role:'host'}));return res;
  }
  await activeDemo();
  const {game,result}=await change(ACTIVE_DEMO,g=>{
    if(body.sessionId!==g.sessionId)throw new GameError('The demo was reset. Refresh and join again.',409);
    if(body.action==='join'){
      const existing=player(req,g.sessionId),id=existing?.id||randomUUID();
      join(g,id,String(body.name||''));return id;
    }
    if(body.action==='submit'){
      const session=player(req,g.sessionId);if(!session?.id)throw new GameError('Join the demo first.',401);
      submit(g,session.id,String(body.roundId),body.guess);return;
    }
    if(!host(req))throw new GameError('Host sign-in required.',401);
    if(body.action==='reset'){const keys=g.rounds.flatMap(r=>(r.references||[]).map(ref=>ref.assetKey));resetGame(g,roundPhotos(g.rounds.map(r=>r.photo.key)));return keys;}
    else hostAction(g,body.action);
  });
  if(body.action==='reset'&&Array.isArray(result))await removeReferences(result).catch(()=>console.error('Old reference cleanup unavailable.'));
  const session=player(req,game.sessionId);
  if(body.action==='join'){
    const identity=game.players.find(p=>p.id===result);
    if(!identity)throw new GameError('Could not join the demo.',409);
    const res=json(snapshot(game,'player',identity.id));cookie(res,'geo_player',sign({role:'player',sessionId:game.sessionId,id:identity.id}));return res;
  }
  return json(snapshot(game,host(req)?'host':'player',session?.id));
}catch(e){return failure(e);}}
