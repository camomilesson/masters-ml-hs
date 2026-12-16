import { test } from 'node:test';
import assert from 'node:assert/strict';
import { newGame,join,hostAction,submit,snapshot,workerPoll,workerResult,GameError,distance } from '../lib/game';
const photos=[{key:'one',path:'/photos/opaque.png',sourceId:'private-id',latitude:40,longitude:-3},{key:'two',path:'/photos/two.png',sourceId:'other-id',latitude:42,longitude:1}];
function room(){const g=newGame('ABC234',photos,1);join(g,'a','Alice',2);join(g,'b','Bob',3);return g;}
test('guesses, truth and source IDs stay hidden until reveal',()=>{
 const g=room();hostAction(g,'start',10);submit(g,'a',g.rounds[0].id,{latitude:41,longitude:-4},11);
 const job=workerPoll(g,'worker',true,'lease',12)!;workerResult(g,'worker',{roundId:job.roundId,lease:job.lease,prediction:{latitude:40.1,longitude:-3}},13);
 for(const role of ['host','player'] as const){const s=snapshot(g,role,'b',14);assert.ok('players'in s);assert.equal(s.truth,null);assert.equal(s.players.find(p=>p.id==='a')?.guess,null);assert.equal(s.players.find(p=>p.id==='model')?.guess,null);assert.equal(JSON.stringify(s).includes('sourceId'),false);assert.equal(JSON.stringify(s).includes('private-id'),false);}
 hostAction(g,'reveal',15);const shown=snapshot(g,'host',undefined,16);assert.ok('players'in shown);assert.deepEqual(shown.truth,{latitude:40,longitude:-3});assert.equal(shown.players[0].id,'model');assert.equal(shown.players.at(-1)?.id,'b');
});
test('Start closes joining but reconnects retain identity',()=>{const g=room();hostAction(g,'start');assert.throws(()=>join(g,'c','Cara'),GameError);join(g,'a','Alice');assert.equal(g.players.length,2);});
test('submissions lock and stale rounds cannot accept guesses',()=>{const g=room();hostAction(g,'start');const id=g.rounds[0].id;submit(g,'a',id,{latitude:40,longitude:-3});submit(g,'a',id,{latitude:40,longitude:-3});assert.throws(()=>submit(g,'a',id,{latitude:41,longitude:-3}));hostAction(g,'reveal');assert.throws(()=>submit(g,'b',id,{latitude:40,longitude:-3}));hostAction(g,'next');assert.throws(()=>submit(g,'a',id,{latitude:40,longitude:-3}));});
test('worker claims are exclusive, heartbeat extends lease, stale results rejected',()=>{const g=room();hostAction(g,'start',10);const first=workerPoll(g,'w',true,'token',11)!;assert.throws(()=>workerPoll(g,'other',true,'other-token',12));const again=workerPoll(g,'w',true,'new-token',15)!;assert.equal(again.lease,first.lease);hostAction(g,'reveal',16);assert.throws(()=>workerResult(g,'w',{roundId:first.roundId,lease:first.lease,prediction:{latitude:40,longitude:-3}},17));});
test('a worker can reclaim a job after the old connection and lease expire',()=>{const g=room();hostAction(g,'start',10);workerPoll(g,'w',true,'old',11);const next=workerPoll(g,'new',true,'new',70000)!;assert.equal(next.lease,'new');assert.throws(()=>workerResult(g,'w',{roundId:next.roundId,lease:'old',prediction:{latitude:40,longitude:-3}},70001));});
test('final ranking puts complete players ahead of missed rounds',()=>{const g=room();hostAction(g,'start');submit(g,'a',g.rounds[0].id,photos[0]);submit(g,'b',g.rounds[0].id,photos[0]);hostAction(g,'reveal');hostAction(g,'next');submit(g,'a',g.rounds[1].id,{latitude:35,longitude:-9});hostAction(g,'reveal');hostAction(g,'next');const s=snapshot(g,'host');assert.ok('players'in s);assert.equal(s.phase,'finished');assert.equal(s.players![0].id,'a');});
test('reserved/duplicate names and invalid coordinates are rejected',()=>{const g=room();assert.throws(()=>join(g,'c',' alice '));assert.throws(()=>join(g,'d','StreetCLIP'));hostAction(g,'start');assert.throws(()=>submit(g,'a',g.rounds[0].id,{latitude:NaN,longitude:1}));assert.throws(()=>submit(g,'a',g.rounds[0].id,{latitude:'40',longitude:1}));assert.ok(distance({latitude:40,longitude:-3},{latitude:40,longitude:-3})===0);});

test('reset rotates session and round identities, clears guesses and preserves live worker',async()=>{
 const {resetGame}=await import('../lib/game');const g=room();hostAction(g,'start',10);submit(g,'a',g.rounds[0].id,{latitude:40,longitude:-3},11);
 const job=workerPoll(g,'worker',true,'token',12)!,oldSession=g.sessionId,oldRound=g.rounds[0].id;
 resetGame(g,[...photos].reverse(),13);
 assert.notEqual(g.sessionId,oldSession);assert.notEqual(g.rounds[0].id,oldRound);assert.equal(g.players.length,0);assert.equal(g.phase,'lobby');assert.deepEqual(g.rounds[0].guesses,{});assert.equal(g.worker?.id,'worker');
 join(g,'new','New player',14);hostAction(g,'start',15);
 assert.throws(()=>submit(g,'new',oldRound,{latitude:40,longitude:-3},16));
 assert.throws(()=>workerResult(g,'worker',{sessionId:oldSession,roundId:job.roundId,lease:job.lease,prediction:{latitude:40,longitude:-3}},16));
});
test('random rounds have no repeats and avoid the previous demo gallery',async()=>{
 const {samplePhotos}=await import('../lib/game');const pool=Array.from({length:12},(_,i)=>({...photos[0],key:String(i)}));
 const first=samplePhotos(pool,3,[],()=>0),second=samplePhotos(pool,3,first.map(p=>p.key),()=>0);
 assert.equal(new Set(first.map(p=>p.key)).size,3);assert.equal(new Set(second.map(p=>p.key)).size,3);assert.ok(second.every(p=>!first.some(q=>p.key===q.key)));
 assert.equal(pool.length,12);assert.throws(()=>samplePhotos(pool,13,[],()=>0));
});

test('reference metadata is reveal-only and host-only, without private storage keys',()=>{
 const g=room();hostAction(g,'start',10);const job=workerPoll(g,'w',true,'token',11)!;
 const references=Array.from({length:5},(_,i)=>({rank:i+1,referenceId:String(9876500+i),latitude:40+i,longitude:-3,selected:i===0,cosineSimilarity:.8,rankingScore:.7,aggregationWeight:.2,assetKey:`private/${i}`}));
 workerResult(g,'w',{sessionId:g.sessionId,roundId:job.roundId,lease:job.lease,prediction:{latitude:40,longitude:-3},references},12);
 for(const role of ['host','player'] as const){const s=snapshot(g,role,'a',13);assert.ok('references'in s);assert.deepEqual(s.references,[]);assert.ok(!JSON.stringify(s).includes('9876500'));}
 hostAction(g,'reveal',14);const hostView=snapshot(g,'host',undefined,15),playerView=snapshot(g,'player','a',15);assert.ok('references'in hostView&&'references'in playerView);assert.equal(hostView.references?.length,5);assert.deepEqual(playerView.references,[]);assert.ok(!JSON.stringify(hostView).includes('private/'));assert.equal(hostView.references?.filter(r=>r.selected).length,1);
});

test('ending early scores only revealed rounds actually played',()=>{
 const g=room();hostAction(g,'start');assert.throws(()=>hostAction(g,'finish'));
 submit(g,'a',g.rounds[0].id,{latitude:40,longitude:-3});hostAction(g,'reveal');hostAction(g,'finish');
 const s=snapshot(g,'host');assert.ok('players'in s);assert.equal(s.phase,'finished');assert.equal(s.roundCount,2);assert.equal(s.playedRoundCount,1);assert.equal(s.players![0].completed,1);assert.equal(s.players![0].totalKm,0);assert.equal(s.players![0].meanKm,0);assert.equal(s.players!.find(p=>p.id==='b')!.meanKm,null);
});

 test('live game draws three distinct official-test photos and avoids the preceding game',async()=>{
 const {catalog}=await import('../lib/catalog');
 const {roundPhotos}=await import('../lib/demo');
 const {readFileSync}=await import('node:fs');
 const manifest=readFileSync(new URL('../../results/final_test_v1/test_manifest.csv',import.meta.url),'utf8');
 const ids=new Set(manifest.trim().split('\n').slice(1).map(row=>row.split(',')[1]));
 assert.equal(catalog.length,1816);assert.equal(ids.size,1816);
 assert.equal(new Set(catalog.map(p=>p.sourceId)).size,1816);
 for(const photo of catalog){assert.ok(ids.has(photo.sourceId));assert.match(photo.path,/^\/photos\/[a-f0-9]{20}\.jpg$/);}
 const first=roundPhotos(),next=roundPhotos(first.map(p=>p.key));
 assert.equal(first.length,3);assert.equal(new Set(first.map(p=>p.key)).size,3);
 assert.equal(next.length,3);assert.equal(new Set(next.map(p=>p.key)).size,3);
 assert.ok(next.every(p=>!first.some(q=>p.key===q.key)));
 });

test('final mean uses submitted rounds, with no zero-error credit for missed guesses',()=>{
 const g=room();hostAction(g,'start');
 submit(g,'a',g.rounds[0].id,{latitude:41,longitude:-3});submit(g,'b',g.rounds[0].id,{latitude:41,longitude:-3});
 assert.equal(snapshot(g,'host').players?.find(p=>p.id==='a')?.meanKm,null);
 hostAction(g,'reveal');hostAction(g,'next');submit(g,'a',g.rounds[1].id,{latitude:40,longitude:-3});hostAction(g,'reveal');hostAction(g,'next');
 const s=snapshot(g,'host');assert.ok('players'in s);
 const a=s.players!.find(p=>p.id==='a')!,b=s.players!.find(p=>p.id==='b')!;
 assert.equal(a.meanKm,a.totalKm/2);assert.equal(b.meanKm,b.totalKm);assert.equal(b.completed,1);
 assert.equal(s.players!.find(p=>p.id==='model')!.meanKm,null);
});
