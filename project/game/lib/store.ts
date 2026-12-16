import { Game, GameError } from './game';

type Row = {code:string;version:number;state:Game};
const globalStore=globalThis as typeof globalThis & {geoRooms?:Map<string,Row>};
function memory() { return globalStore.geoRooms??=new Map(); }
export function storageMode() {
  const mode=process.env.GAME_STORE||'supabase';
  if(mode==='memory' && process.env.VERCEL) throw new GameError('Configure Supabase before deploying this game.',503);
  return mode;
}
async function request(path:string, init:RequestInit={}) {
  const url=process.env.SUPABASE_URL, key=process.env.SUPABASE_SECRET_KEY;
  if(!url||!key) throw new GameError('Supabase is not configured. See game/README.md.',503);
  const response=await fetch(`${url.replace(/\/$/,'')}/rest/v1/geo_games${path}`,{...init,cache:'no-store',headers:{apikey:key,Authorization:`Bearer ${key}`,'Content-Type':'application/json',Prefer:'return=representation',...init.headers}});
  if(!response.ok) {
    if(response.status===409) throw new GameError('Room code already exists.',409);
    console.error('Game storage failed',response.status);
    throw new GameError('Shared state is temporarily unavailable. Please retry.',503);
  }
  return await response.json() as Row[];
}
export async function read(code:string):Promise<Row> {
  const row=storageMode()==='memory'?memory().get(code):(await request(`?code=eq.${encodeURIComponent(code)}&select=code,version,state`))[0];
  if(!row) throw new GameError('Room not found. Check the room code.',404);
  return structuredClone(row);
}
export async function create(state:Game) {
  if(storageMode()==='memory') {
    if(memory().has(state.code)) throw new GameError('Room code already exists.',409);
    memory().set(state.code,{code:state.code,version:0,state:structuredClone(state)});
  } else await request('',{method:'POST',body:JSON.stringify({code:state.code,version:0,state})});
}
export async function change<T>(code:string, mutate:(game:Game)=>T):Promise<{game:Game;result:T}> {
  // Memory mode mutates without yielding: one atomic operation in this process.
  if(storageMode()==='memory') {
    const stored=memory().get(code);
    if(!stored) throw new GameError('Room not found. Check the room code.',404);
    const state=structuredClone(stored.state),result=mutate(state);
    memory().set(code,{code,version:stored.version+1,state});
    return {game:state,result};
  }
  // Optimistic version checks make concurrent submissions and Start/Reveal atomic.
  for(let attempt=0;attempt<24;attempt++) {
    const row=await read(code), result=mutate(row.state);
    const updated=await request(`?code=eq.${encodeURIComponent(code)}&version=eq.${row.version}`,{method:'PATCH',body:JSON.stringify({state:row.state,version:row.version+1})});
    if(updated.length) return {game:row.state,result};
    await new Promise(resolve=>setTimeout(resolve,20+Math.random()*80));
  }
  throw new GameError('Several players submitted together. Please retry.',409);
}
