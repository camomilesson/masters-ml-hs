import { createHmac, timingSafeEqual } from 'node:crypto';
import { NextRequest, NextResponse } from 'next/server';
import { GameError } from './game';
export type Session={role:'host'|'player';code?:string;id?:string;expires:number};
function secret(){const value=process.env.SESSION_SECRET;if(!value||value.length<32) throw new GameError('Set SESSION_SECRET to at least 32 random characters.',503);return value;}
export function equal(a:string,b:string){const x=Buffer.from(a),y=Buffer.from(b);return x.length===y.length&&timingSafeEqual(x,y);}
export function sign(value:Omit<Session,'expires'>){const body=Buffer.from(JSON.stringify({...value,expires:Date.now()+6*3600000})).toString('base64url');return `${body}.${createHmac('sha256',secret()).update(body).digest('base64url')}`;}
export function decode(token?:string):Session|null{if(!token)return null;try{const [body,signature]=token.split('.');if(!equal(signature||'',createHmac('sha256',secret()).update(body).digest('base64url')))return null;const s=JSON.parse(Buffer.from(body,'base64url').toString());return s.expires>Date.now()?s:null;}catch{return null;}}
export function host(req:NextRequest){return decode(req.cookies.get('geo_host')?.value)?.role==='host';}
export function player(req:NextRequest,code:string){const s=decode(req.cookies.get(`geo_player_${code}`)?.value);return s?.role==='player'&&s.code===code?s:null;}
export function cookie(res:NextResponse,name:string,value:string){res.cookies.set(name,value,{httpOnly:true,sameSite:'lax',secure:process.env.NODE_ENV==='production',maxAge:6*3600,path:'/'});}
export function sameOrigin(req:NextRequest){const origin=req.headers.get('origin');if(origin&&new URL(origin).host!==req.headers.get('host'))throw new GameError('Request origin rejected.',403);}
export function code(value:unknown){if(typeof value!=='string'||!/^([A-Z2-9]){6}$/.test(value))throw new GameError('Enter the six-character room code.');return value;}
export function json(data:unknown,status=200){return NextResponse.json(data,{status,headers:{'Cache-Control':'no-store, private'}});}
export function failure(e:unknown){if(e instanceof GameError)return json({error:e.message},e.status);console.error('Game request failed',e instanceof Error?e.message:'Unknown failure');return json({error:'Something went wrong. Please retry.'},500);}
