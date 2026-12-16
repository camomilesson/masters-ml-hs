import { NextRequest } from 'next/server';
import { host,failure } from '@/lib/auth';
import { activeDemo } from '@/lib/demo';
import { GameError } from '@/lib/game';
import { referenceImage } from '@/lib/references';
export const runtime='nodejs';
export const dynamic='force-dynamic';
export async function GET(req:NextRequest){try{
 if(!host(req))throw new GameError('Host sign-in required.',401);
 const state=await activeDemo(),round=state.rounds[state.index],rank=Number(req.nextUrl.searchParams.get('rank'));
 if(!['reveal','finished'].includes(state.phase)||state.sessionId!==req.nextUrl.searchParams.get('session')||round?.id!==req.nextUrl.searchParams.get('round'))throw new GameError('References are available only after this round is revealed.',403);
 const ref=round.references?.find(r=>r.rank===rank);if(!ref)throw new GameError('Reference not found.',404);
 const size=req.nextUrl.searchParams.get('size')==='full'?'full':'thumb';
 return new Response(new Uint8Array(await referenceImage(ref.assetKey,size)),{headers:{'Content-Type':'image/jpeg','Cache-Control':'private, no-store','X-Content-Type-Options':'nosniff'}});
}catch(e){return failure(e);}}
