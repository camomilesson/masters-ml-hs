import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { prepareReferences,saveReferences,referenceImage,removeReferences } from '../lib/references';
const bytes=readFileSync(new URL('./fixtures/reference.jpg',import.meta.url)),image=bytes.toString('base64');
const refs=()=>Array.from({length:5},(_,i)=>({rank:i+1,referenceId:String(1000+i),latitude:40+i,longitude:-3,selected:i===2,cosineSimilarity:.8,rankingScore:.7,aggregationWeight:.2,imageBase64:image,thumbnailBase64:image}));
test('reference validation binds the selected training photo to the prediction',()=>{
 const prepared=prepareReferences(refs(),{latitude:42,longitude:-3},'session','round','lease');assert.equal(prepared.length,5);assert.ok(prepared[2].reference.selected);assert.deepEqual(prepared[2].image,new Uint8Array(bytes));
 assert.throws(()=>prepareReferences(refs(),{latitude:40,longitude:-3},'session','round','lease'));
 const invalid=refs();invalid[0].selected=true;assert.throws(()=>prepareReferences(invalid,{latitude:42,longitude:-3},'session','round','lease'));
 const bad=refs();bad[0].thumbnailBase64=Buffer.from('<svg/>').toString('base64');assert.throws(()=>prepareReferences(bad,{latitude:42,longitude:-3},'session','round','lease'));
 assert.deepEqual(prepareReferences(undefined,{latitude:42,longitude:-3},'session','round','lease'),[]);
});
test('local reference bytes are separate from game state and removable on reset',async()=>{
 process.env.GAME_STORE='memory';const prepared=prepareReferences(refs(),{latitude:42,longitude:-3},'session','round','lease');await saveReferences(prepared);
 assert.deepEqual(await referenceImage(prepared[0].reference.assetKey,'thumb'),new Uint8Array(bytes));await removeReferences(prepared.map(r=>r.reference.assetKey));await assert.rejects(referenceImage(prepared[0].reference.assetKey,'thumb'));
});
