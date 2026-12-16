export type Point = { latitude: number; longitude: number };
export type Photo = Point & { key: string; path: string; sourceId: string };
export type Guess = Point & { at: number };
export type Player = { id: string; name: string; joinedAt: number };
export type RetrievedReference = Point & {rank:number;referenceId:string;selected:boolean;cosineSimilarity:number;rankingScore:number;aggregationWeight:number;assetKey:string};
export type Round = { id: string; photo: Photo; guesses: Record<string, Guess>; model?: Guess; modelName?: string; modelError?: string; references?:RetrievedReference[]; lease?: { worker: string; token: string; until: number }; startedAt?: number };
export type Game = { code: string; sessionId: string; phase: 'lobby'|'guessing'|'reveal'|'finished'; index: number; players: Player[]; rounds: Round[]; worker?: { id: string; at: number; ready: boolean }; createdAt: number };
export class GameError extends Error { constructor(message: string, public status = 400) { super(message); } }
export function point(value: unknown): Point {
  const p = value as Point;
  if (!p || typeof p.latitude !== 'number' || typeof p.longitude !== 'number' || !Number.isFinite(p.latitude) || !Number.isFinite(p.longitude) || Math.abs(p.latitude)>90 || Math.abs(p.longitude)>180) throw new GameError('Choose a valid location on the map.');
  return {latitude:p.latitude, longitude:p.longitude};
}
export function distance(a: Point, b: Point) {
  const rad = Math.PI/180, dlat=(b.latitude-a.latitude)*rad, dlon=(b.longitude-a.longitude)*rad;
  const h=Math.sin(dlat/2)**2+Math.cos(a.latitude*rad)*Math.cos(b.latitude*rad)*Math.sin(dlon/2)**2;
  return 2*6371.0088*Math.asin(Math.sqrt(Math.min(1,Math.max(0,h))));
}
export function newGame(code: string, photos: Photo[], now=Date.now()): Game {
  if (photos.length<1) throw new GameError('No round photos configured.',503);
  const sessionId=crypto.randomUUID();
  return {code,sessionId,phase:'lobby',index:-1,players:[],rounds:photos.map((photo,i)=>({id:`${sessionId}-${i+1}`,photo,guesses:{}})),createdAt:now};
}
export function join(game: Game, id: string, rawName: string, now=Date.now()) {
  if (game.players.some(p=>p.id===id)) return; // reconnecting is allowed after Start
  if (game.phase!=='lobby') throw new GameError('This game has started. Joining is closed.',409);
  const name=rawName.trim().replace(/\s+/g,' ');
  if (!name || name.length>24 || /[\u0000-\u001f\u007f]/.test(name)) throw new GameError('Use a name between 1 and 24 characters.');
  if (['model','streetclip','geoguessr ai','actual location'].includes(name.toLowerCase())) throw new GameError('That name is reserved.');
  if (game.players.length>=80) throw new GameError('This demo is full.',409);
  if (game.players.some(p=>p.name.toLowerCase()===name.toLowerCase())) throw new GameError('That name is taken. Add an initial.',409);
  game.players.push({id,name,joinedAt:now});
}
export function hostAction(game: Game, action: string, now=Date.now()) {
  if (action==='start') {
    if (game.phase!=='lobby' || !game.players.length) throw new GameError('Wait for at least one player, then start.',409);
    game.phase='guessing';game.index=0;game.rounds[0].startedAt=now;
  } else if (action==='reveal') {
    if (game.phase!=='guessing') throw new GameError('There is no open round to reveal.',409);
    game.phase='reveal';delete game.rounds[game.index].lease;
  } else if (action==='next') {
    if (game.phase!=='reveal') throw new GameError('Reveal the current round first.',409);
    if (game.index+1===game.rounds.length) game.phase='finished';
    else {game.index++;game.phase='guessing';game.rounds[game.index].startedAt=now;}
  } else if(action==='finish'){
    if(game.phase!=='reveal')throw new GameError('Reveal the current round before ending.',409);
    game.phase='finished';
  } else throw new GameError('Unknown host action.');
}
export function submit(game: Game, id: string, roundId: string, value: unknown, now=Date.now()) {
  const round=game.rounds[game.index];
  if (!game.players.some(p=>p.id===id)) throw new GameError('Join the demo first.',403);
  if (game.phase!=='guessing' || round?.id!==roundId) throw new GameError('This round is closed.',409);
  const guess=point(value);
  if (round.guesses[id]) {
    if (round.guesses[id].latitude===guess.latitude && round.guesses[id].longitude===guess.longitude) return;
    throw new GameError('Your guess is already locked in.',409);
  }
  round.guesses[id]={...guess,at:now};
}
export function workerPoll(game: Game, worker: string, ready: boolean, token: string, now=Date.now()) {
  // One paired worker controls the demo until its heartbeat expires.
  if (game.worker && game.worker.id!==worker && now-game.worker.at<20000) throw new GameError('Another model worker is connected.',409);
  game.worker={id:worker,at:now,ready};
  const round=game.rounds[game.index];
  if (round?.lease?.worker===worker) round.lease.until=now+60000;
  if (!ready || game.phase!=='guessing' || !round || round.model || round.modelError) return null;
  if (round.lease && round.lease.worker!==worker && round.lease.until>now) return null;
  if (!round.lease || round.lease.until<=now) round.lease={worker,token,until:now+60000};
  return {sessionId:game.sessionId,roundId:round.id,photoKey:round.photo.key,imagePath:round.photo.path,lease:round.lease.token};
}
export function workerResult(game: Game, worker: string, payload: {sessionId?:string;roundId:string;lease:string;prediction?:unknown;model?:string;error?:string;references?:RetrievedReference[]},now=Date.now()) {
  const round=game.rounds[game.index];
  if ((payload.sessionId && payload.sessionId!==game.sessionId) || game.phase!=='guessing' || round?.id!==payload.roundId) throw new GameError('Round closed; result discarded.',409);
  if (round.lease?.worker!==worker || round.lease.token!==payload.lease || round.lease.until<now) throw new GameError('Prediction lease expired.',409);
  if (round.model || round.modelError) return; // retry after a lost response
  if (payload.error) round.modelError='Prediction unavailable';
  else {round.references=payload.references||[];round.model={...point(payload.prediction),at:now};round.modelName=String(payload.model||'StreetCLIP').slice(0,100);}
  game.worker={id:worker,at:now,ready:true};
}
export function snapshot(game: Game, role:'host'|'player'|'guest', playerId?: string, now=Date.now()) {
  if (role==='guest') return {role,sessionId:game.sessionId,phase:game.phase,joinable:game.phase==='lobby',roundCount:game.rounds.length};
  const round=game.rounds[game.index];
  const revealed=game.phase==='reveal'||game.phase==='finished';
  const online=!!game.worker && now-game.worker.at<20000;
  const entrants=[...game.players.map(p=>({...p,model:false})),{id:'model',name:'GeoGuessr AI',joinedAt:0,model:true}];
  const players=entrants.map(p=>{
    const guess=p.model?round?.model:round?.guesses[p.id];
    const errors=game.rounds.slice(0,game.phase==='finished'?game.index+1:Math.max(0,game.index)+(revealed?1:0)).map(r=>{const g=p.model?r.model:r.guesses[p.id];return g?distance(g,r.photo):null;});
    const totalKm=errors.reduce<number>((sum,e)=>sum+(e??0),0),completed=errors.filter(e=>e!==null).length;
    return {id:p.id,name:p.name,model:p.model,status:guess?'submitted':p.model?(round?.modelError?'unavailable':online?(game.worker?.ready?(game.phase==='lobby'?'ready':'predicting'):'loading'):'offline'):'thinking',
      guess:revealed&&guess?{latitude:guess.latitude,longitude:guess.longitude}:null,
      errorKm:revealed&&guess?distance(guess,round.photo):null,
      totalKm,completed,meanKm:game.phase==='finished'&&completed?totalKm/completed:null};
  });
  if(revealed) players.sort((a,b)=>game.phase==='finished'?(b.completed-a.completed)||(a.totalKm-b.totalKm)||a.name.localeCompare(b.name):(a.errorKm??Infinity)-(b.errorKm??Infinity)||a.name.localeCompare(b.name));
  const own=playerId?round?.guesses[playerId]:undefined;
  return {role,sessionId:game.sessionId,phase:game.phase,roundNumber:game.index+1,roundCount:game.rounds.length,playedRoundCount:Math.max(0,game.index+1),roundId:round?.id??null,
    photo:round?{key:round.photo.key,path:round.photo.path}:null,
    references:role==='host'&&revealed?(round?.references||[]).map(({assetKey,...ref})=>({...ref,thumbnailUrl:`/api/reference?session=${game.sessionId}&round=${round.id}&rank=${ref.rank}&size=thumb`,imageUrl:`/api/reference?session=${game.sessionId}&round=${round.id}&rank=${ref.rank}&size=full`})):[],
    truth:revealed&&round?{latitude:round.photo.latitude,longitude:round.photo.longitude}:null,
    players,playerId:playerId??null,ownGuess:own?{latitude:own.latitude,longitude:own.longitude}:null,
    submitted:players.filter(p=>p.status==='submitted'&&!p.model).length,workerOnline:online,workerReady:online&&!!game.worker?.ready};
}
export type Snapshot = ReturnType<typeof snapshot>;

export function resetGame(game:Game,photos:Photo[],now=Date.now()){
  const worker=game.worker;
  Object.assign(game,newGame(game.code,photos,now));
  delete game.worker;
  if(worker && now-worker.at<20000) game.worker={...worker};
}
export function samplePhotos(pool:Photo[],count:number,previous:string[],index:(max:number)=>number){
  const unique=[...new Map(pool.map(p=>[p.key,p])).values()];
  const fresh=unique.filter(p=>!previous.includes(p.key));
  const available=[...(fresh.length>=count?fresh:unique)];
  if(available.length<count)throw new GameError('Not enough photos for the demo.',503);
  for(let i=available.length-1;i>0;i--){const j=index(i+1);[available[i],available[j]]=[available[j],available[i]];}
  return available.slice(0,count);
}
