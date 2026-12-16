import { test,expect } from '@playwright/test';
import { spawn } from 'node:child_process';
import { readFileSync,mkdirSync,writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
const env=Object.fromEntries(readFileSync(resolve(process.env.GAME_TEST_ENV_FILE||'.env.local'),'utf8').trim().split('\n').filter(l=>l&&!l.startsWith('#')).map(l=>{const i=l.indexOf('=');return[l.slice(0,i),l.slice(i+1)];}));
test('projector + two phones + live laptop model, three complete rounds',async({browser,baseURL})=>{
 const host=await browser.newContext({viewport:{width:1600,height:1000}}),phoneA=await browser.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true}),phoneB=await browser.newContext({viewport:{width:390,height:844},isMobile:true,hasTouch:true});
 const projector=await host.newPage(),alice=await phoneA.newPage(),bob=await phoneB.newPage();
 const errors:string[]=[];for(const p of [projector,alice,bob])p.on('pageerror',e=>errors.push(e.message));
 let worker:ReturnType<typeof spawn>|undefined,workerLog='',previousReferenceUrl='';
 try{
 await projector.goto('/host');await projector.getByLabel('HOST PASSWORD').fill(env.HOST_PASSWORD);await projector.getByRole('button',{name:'Open host desk'}).click();await expect(projector.getByRole('button',{name:'Reset demo',exact:true}).first()).toBeVisible();const priorSession=(await (await host.request.get('/api/game')).json()).sessionId;await projector.getByRole('button',{name:'Reset demo',exact:true}).first().click();await projector.getByRole('button',{name:'Reset and reopen'}).click();await expect.poll(async()=>(await (await host.request.get('/api/game')).json()).sessionId).not.toBe(priorSession);
 await expect(projector.getByRole('button',{name:'Start game'})).toBeVisible();expect(new URL(projector.url()).search).toBe('');const initial=await (await host.request.get('/api/game')).json();const sessionId=initial.sessionId;expect(initial.players).toHaveLength(1);expect(initial.roundCount).toBe(3);
 for(const [page,name] of [[alice,'Alice'],[bob,'Bob']] as const){await page.goto('/play');await page.getByLabel('WHAT SHOULD WE CALL YOU?').fill(name);await page.getByRole('button',{name:'Join the game'}).click();await expect(page.getByText('Watch the projector.')).toBeVisible();}
 await expect(projector.getByText('2 joined')).toBeVisible();
 expect((await phoneA.request.post('/api/game',{data:{action:'reveal',sessionId}})).status()).toBe(401);
 expect((await host.request.post('/api/worker',{data:{action:'poll',sessionId,workerId:'intruder'}})).status()).toBe(401);
 expect((await host.request.post('/api/game',{headers:{Origin:'https://unrelated.invalid'},data:{action:'start',sessionId}})).status()).toBe(403);
 worker=spawn(resolve('../.venv/bin/python'),['-u',resolve('../scripts/game_worker.py'),'--url',baseURL!,'--device','mps'],{cwd:resolve('../..'),env:{...process.env,WORKER_SECRET:env.WORKER_SECRET}});
 worker.stdout?.on('data',d=>workerLog+=d.toString());worker.stderr?.on('data',d=>workerLog+=d.toString());
 await expect(projector.getByText('Live model is ready',{exact:false})).toBeVisible({timeout:45000});
 mkdirSync('test-results/screenshots',{recursive:true});await projector.screenshot({path:'test-results/screenshots/host-lobby.png',fullPage:true});
 await projector.getByRole('button',{name:'Start game'}).click();
 // A new browser may not join once Start has closed the lobby.
 const late=await browser.newContext();const latePage=await late.newPage();await latePage.goto('/play');await expect(latePage.getByText('Joining is closed.',{exact:false})).toBeVisible();await late.close();
 for(let round=1;round<=3;round++){
   await expect(alice.getByRole('heading',{name:'Where are we?'})).toBeVisible();
   for(const [page,x] of [[alice,155],[bob,240]] as const){const button=page.getByRole('button',{name:'Submit my guess'});await expect(button).toBeDisabled();expect(await page.evaluate(()=>document.documentElement.scrollWidth)).toBe(390);await page.locator('.game-map').click({position:{x,y:145}});await expect(button).toBeEnabled();
     if(round===1&&page===alice){
       const pinBefore=await page.locator('.map-pin').boundingBox();
       await page.getByRole('button',{name:'Enlarge photo'}).click();const modal=page.getByRole('dialog',{name:'Full-screen photo'});await expect(modal).toBeVisible();
       await expect(page.getByRole('button',{name:'Reset photo zoom'})).toHaveText('100%');await modal.getByRole('button',{name:'Zoom in',exact:true}).click();await expect(page.getByRole('button',{name:'Reset photo zoom'})).toHaveText('150%');
       await page.getByRole('button',{name:'Reset photo zoom'}).click();
       const cdp=await phoneA.newCDPSession(page);const box=(await page.locator('.photo-viewport').boundingBox())!;const cx=box.x+box.width/2,cy=box.y+box.height/2;
       await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x:cx-30,y:cy,id:0},{x:cx+30,y:cy,id:1}]});
       await cdp.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:cx-65,y:cy,id:0},{x:cx+65,y:cy,id:1}]});
       await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
       await expect(page.getByRole('button',{name:'Reset photo zoom'})).not.toHaveText('100%');
       const imageTransform=await modal.locator('.photo-viewport img').getAttribute('style');
       await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x:cx,y:cy,id:0}]});await cdp.send('Input.dispatchTouchEvent',{type:'touchMove',touchPoints:[{x:cx+35,y:cy+20,id:0}]});await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
       await expect(modal.locator('.photo-viewport img')).not.toHaveAttribute('style',imageTransform!);
       await page.screenshot({path:'test-results/screenshots/phone-enlarged.png'});
       await page.getByRole('button',{name:'Close photo'}).click();await expect(modal).not.toBeVisible();await expect(page.getByRole('button',{name:'Enlarge photo'})).toBeFocused();
       const pinAfter=await page.locator('.map-pin').boundingBox();expect(pinAfter?.x).toBeCloseTo(pinBefore!.x,0);expect(pinAfter?.y).toBeCloseTo(pinBefore!.y,0);await expect(button).toBeEnabled();
     }
     await button.click();await expect(page.getByText('Your guess is submitted')).toBeVisible();}
   await expect(projector.locator('.status-submitted')).toHaveCount(3,{timeout:30000});
   const before=await (await host.request.get('/api/game')).json();expect(before.sessionId).toBe(sessionId);expect(before.truth).toBeNull();expect(before.references).toEqual([]);expect((await host.request.get(`/api/reference?session=${sessionId}&round=${before.roundId}&rank=1&size=thumb`)).status()).toBe(403);await expect(projector.getByText('Why this guess?',{exact:true})).toHaveCount(0);expect(before.players.every((p:{guess:unknown})=>p.guess===null)).toBe(true);expect(JSON.stringify(before)).not.toContain('sourceId');
   expect(await projector.locator('.map-pin').count()).toBe(0);
   expect((await phoneA.request.post('/api/game',{data:{action:'submit',sessionId,roundId:before.roundId,guess:{latitude:0,longitude:0}}})).status()).toBe(409);
   if(round===1){await alice.reload();await expect(alice.getByText('Your guess is submitted')).toBeVisible();await projector.screenshot({path:'test-results/screenshots/host-guessing.png',fullPage:true});expect(await bob.evaluate(()=>document.documentElement.scrollWidth)).toBe(390);await bob.screenshot({path:'test-results/screenshots/phone-submitted.png',fullPage:true});}
   await projector.getByRole('button',{name:'Reveal locations'}).click();await expect(projector.locator('.truth-pin')).toHaveCount(1);await expect(projector.locator('.map-pin')).toHaveCount(8);await expect(projector.locator('.reference-pin')).toHaveCount(4);await expect(projector.locator('.model-reference')).toHaveCount(1);
   const after=await (await host.request.get('/api/game')).json();expect(after.truth).toBeTruthy();expect(after.references).toHaveLength(5);previousReferenceUrl=after.references[0].imageUrl;expect(after.references.filter((r:{selected:boolean})=>r.selected)).toHaveLength(1);const selected=after.references.find((r:{selected:boolean})=>r.selected),ai=after.players.find((p:{model:boolean})=>p.model);expect(selected.latitude).toBe(ai.guess.latitude);expect(selected.longitude).toBe(ai.guess.longitude);expect((await (await phoneA.request.get('/api/game')).json()).references).toEqual([]);expect((await phoneA.request.get(after.references[0].thumbnailUrl)).status()).toBe(401);const thumbnail=await host.request.get(after.references[0].thumbnailUrl);expect(thumbnail.status()).toBe(200);expect(thumbnail.headers()['content-type']).toContain('image/jpeg');expect(after.players.every((p:{errorKm:unknown})=>typeof p.errorKm==='number')).toBe(true);expect(after.players.map((p:{errorKm:number})=>p.errorKm)).toEqual(after.players.map((p:{errorKm:number})=>p.errorKm).sort((a:number,b:number)=>a-b));
   if(round===1){await projector.getByRole('checkbox',{name:'Show reference locations'}).uncheck();await expect(projector.locator('.map-pin')).toHaveCount(4);await projector.getByRole('checkbox',{name:'Show reference locations'}).check();await expect(projector.locator('.map-pin')).toHaveCount(8);await projector.getByRole('button',{name:'End demo here'}).click();await expect(projector.getByRole('alertdialog',{name:'End demo confirmation'})).toBeVisible();await projector.getByRole('button',{name:'Keep playing'}).click();await projector.getByText('Why this guess?',{exact:true}).click();await expect(projector.locator('.reference-card')).toHaveCount(5);await expect(projector.locator('.selected-reference')).toHaveCount(1);await projector.getByRole('button',{name:'Locate reference 1 on map',exact:true}).click();await expect(projector.locator('.reference-highlight')).toHaveCount(1);await expect(projector.locator('.map-pin.pin-highlight')).toHaveCount(1);await projector.getByRole('button',{name:'Enlarge retrieved reference 1',exact:true}).click();await expect(projector.getByRole('dialog',{name:'Retrieved reference 1',exact:true})).toBeVisible();await projector.getByRole('button',{name:'Close photo'}).click();await projector.screenshot({path:'test-results/screenshots/retrieved-references.png',fullPage:true});await expect.poll(()=>projector.locator('.leaflet-tile-loaded').count(),{timeout:10000}).toBeGreaterThan(1);await projector.screenshot({path:'test-results/screenshots/host-reveal.png',fullPage:true});await alice.screenshot({path:'test-results/screenshots/phone-reveal.png',fullPage:true});}
   await projector.getByRole('button',{name:round===3?'Final leaderboard':'Next photo'}).click();
 }
 await expect(projector.getByRole('heading',{name:'Humans. Model. Moment of truth.'})).toBeVisible();await expect(projector.getByText('3/3 rounds')).toHaveCount(3);await expect(projector.getByText(/Mean error:/)).toHaveCount(3);await projector.screenshot({path:'test-results/screenshots/host-final.png',fullPage:true});
 expect(workerLog.match(/Submitted live prediction/g)?.length).toBe(3);
 const oldSession=sessionId;await projector.getByRole('button',{name:'Reset demo',exact:true}).first().click();await projector.getByRole('button',{name:'Reset and reopen'}).click();
 await expect(alice.getByLabel('WHAT SHOULD WE CALL YOU?')).toBeVisible();const fresh=await (await host.request.get('/api/game')).json();expect(fresh.sessionId).not.toBe(oldSession);expect(fresh.players).toHaveLength(1);expect((await host.request.get(previousReferenceUrl)).status()).toBe(403);
 expect((await phoneA.request.post('/api/game',{data:{action:'join',sessionId:oldSession,name:'Stale'}})).status()).toBe(409);
 await expect(projector.getByText('Live model is ready',{exact:false})).toBeVisible();expect(errors).toEqual([]);
 } finally {worker?.kill('SIGTERM');writeFileSync('test-results/worker.log',workerLog);await host.close();await phoneA.close();await phoneB.close();}
});
