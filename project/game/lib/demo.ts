import { randomInt } from 'node:crypto';
import { catalog } from './catalog';
import { create,read } from './store';
import { GameError,newGame,samplePhotos } from './game';
// One permanent storage row. Session/round IDs change on Reset; never shown as room codes.
export const ACTIVE_DEMO='DEMO22';
export const roundPhotos=(previous:string[]=[])=>samplePhotos(catalog,5,previous,randomInt);
export async function activeDemo(){
  try{return (await read(ACTIVE_DEMO)).state;}
  catch(error){
    if(!(error instanceof GameError)||error.status!==404)throw error;
    try{await create(newGame(ACTIVE_DEMO,roundPhotos()));}
    catch(e){if(!(e instanceof GameError)||e.status!==409)throw e;}
    return (await read(ACTIVE_DEMO)).state;
  }
}
