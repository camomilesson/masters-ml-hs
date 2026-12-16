import { test } from 'node:test';
import assert from 'node:assert/strict';
import { create, change, read } from '../lib/store';
import { join,newGame } from '../lib/game';
test('simultaneous joins are not lost',async()=>{process.env.GAME_STORE='memory';const g=newGame('CAS234',[{key:'x',path:'/x',sourceId:'private',latitude:40,longitude:-3}]);await create(g);await Promise.all(Array.from({length:30},(_,i)=>change(g.code,s=>join(s,String(i),`Player ${i}`))));assert.equal((await read(g.code)).state.players.length,30);});
test('Supabase adapter retries version conflicts without losing simultaneous joins',async()=>{
 process.env.GAME_STORE='supabase';process.env.SUPABASE_URL='https://test.invalid';process.env.SUPABASE_SECRET_KEY='server-only-test-key';
 const original=globalThis.fetch;let stored:{code:string;version:number;state:ReturnType<typeof newGame>}|null=null;
 globalThis.fetch=async(input,init)=>{
  const url=new URL(String(input)),headers=init?.headers as Record<string,string>;
  assert.equal(headers.apikey,'server-only-test-key');
  if(init?.method==='POST'){stored=JSON.parse(String(init.body));return Response.json([stored]);}
  if(init?.method==='PATCH'){
   if(stored&&url.searchParams.get('version')===`eq.${stored.version}`){stored={...stored,...JSON.parse(String(init.body))};return Response.json([stored]);}
   return Response.json([]);
  }
  return Response.json(stored?[structuredClone(stored)]:[]);
 };
 try{const g=newGame('DBS234',[{key:'x',path:'/x',sourceId:'private',latitude:40,longitude:-3}]);await create(g);await Promise.all(Array.from({length:20},(_,i)=>change(g.code,s=>join(s,String(i),`Player ${i}`))));assert.equal((await read(g.code)).state.players.length,20);}
 finally{globalThis.fetch=original;process.env.GAME_STORE='memory';delete process.env.SUPABASE_URL;delete process.env.SUPABASE_SECRET_KEY;}
});
