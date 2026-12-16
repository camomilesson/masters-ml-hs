import { GameError,point,RetrievedReference } from './game';
import { storageMode } from './store';
export const REFERENCE_BUCKET='geo-references';
const memory=globalThis as typeof globalThis & {geoReferenceImages?:Map<string,Uint8Array>};
function images(){return memory.geoReferenceImages??=new Map();}
export type PreparedReference={reference:RetrievedReference;thumbnail:Uint8Array;image:Uint8Array};
function jpeg(value:unknown,max:number){
 if(typeof value!=='string'||value.length>max*1.4||!/^[-A-Za-z0-9+/=]+$/.test(value))throw new GameError('Invalid reference image.');
 const bytes=Buffer.from(value,'base64');
 if(bytes.length>max||bytes.length<4||bytes[0]!==255||bytes[1]!==216||bytes[2]!==255||bytes.at(-2)!==255||bytes.at(-1)!==217)throw new GameError('Reference images must be JPEG.');
 return new Uint8Array(bytes);
}
export function prepareReferences(input:unknown,prediction:unknown,session:string,round:string,lease:string):PreparedReference[]{
 if(input===undefined)return []; // predictions from older workers remain usable
 if(!Array.isArray(input)||input.length!==5)throw new GameError('Expected five retrieved references.');
 const chosen=point(prediction);
 const refs=input.map((item,i)=>{
  const p=point(item);
  if(item.rank!==i+1||typeof item.referenceId!=='string'||!/^\d{1,32}$/.test(item.referenceId)||typeof item.selected!=='boolean'||typeof item.cosineSimilarity!=='number'||!Number.isFinite(item.cosineSimilarity)||Math.abs(item.cosineSimilarity)>1.000001||typeof item.rankingScore!=='number'||!Number.isFinite(item.rankingScore)||typeof item.aggregationWeight!=='number'||!Number.isFinite(item.aggregationWeight)||item.aggregationWeight<0||item.aggregationWeight>1)throw new GameError('Invalid reference metadata.');
  return {reference:{...p,rank:i+1,referenceId:item.referenceId,selected:item.selected,cosineSimilarity:item.cosineSimilarity,rankingScore:item.rankingScore,aggregationWeight:item.aggregationWeight,assetKey:`${session}/${round}/${lease}/${i+1}`},thumbnail:jpeg(item.thumbnailBase64,80000),image:jpeg(item.imageBase64,350000)};
 });
 const selected=refs.filter(r=>r.reference.selected);
 if(selected.length!==1||Math.abs(selected[0].reference.latitude-chosen.latitude)>1e-9||Math.abs(selected[0].reference.longitude-chosen.longitude)>1e-9||Math.abs(refs.reduce((sum,r)=>sum+r.reference.aggregationWeight,0)-1)>1e-6||new Set(refs.map(r=>r.reference.referenceId)).size!==5)throw new GameError('Selected reference must match the predicted location.');
 return refs;
}
async function storage(path:string,init:RequestInit={}){
 const url=process.env.SUPABASE_URL,key=process.env.SUPABASE_SECRET_KEY;
 if(!url||!key)throw new GameError('Reference storage is not configured.',503);
 const response=await fetch(`${url.replace(/\/$/,'')}/storage/v1${path}`,{...init,cache:'no-store',headers:{apikey:key,Authorization:`Bearer ${key}`,...init.headers}});
 if(!response.ok)throw new GameError('Reference images are temporarily unavailable.',503);
 return response;
}
export async function saveReferences(prepared:PreparedReference[]){
 await Promise.all(prepared.flatMap(r=>[['thumb',r.thumbnail],['full',r.image]].map(async([size,data])=>{
  const key=`${r.reference.assetKey}/${size}.jpg`,bytes=data as Uint8Array;
  if(storageMode()==='memory'){images().set(key,bytes);return;}
  await storage(`/object/${REFERENCE_BUCKET}/${key}`,{method:'POST',headers:{'Content-Type':'image/jpeg','x-upsert':'true','Cache-Control':'max-age=0'},body:new Uint8Array(bytes)});
 })));
}
export async function referenceImage(assetKey:string,size:'thumb'|'full'){
 const key=`${assetKey}/${size}.jpg`;
 if(storageMode()==='memory'){const bytes=images().get(key);if(!bytes)throw new GameError('Reference image unavailable.',404);return bytes;}
 return new Uint8Array(await (await storage(`/object/authenticated/${REFERENCE_BUCKET}/${key}`)).arrayBuffer());
}
export async function removeReferences(keys:string[]){
 if(!keys.length)return;
 const paths=keys.flatMap(key=>[`${key}/thumb.jpg`,`${key}/full.jpg`]);
 if(storageMode()==='memory'){for(const path of paths)images().delete(path);return;}
 await storage(`/object/${REFERENCE_BUCKET}`,{method:'DELETE',headers:{'Content-Type':'application/json'},body:JSON.stringify({prefixes:paths})});
}
