'use client';
import type { Active } from '@/lib/client';
import PhotoViewer from './PhotoViewer';
export default function ReferencesPanel({references,highlight,onHighlight}:{references:Active['references'];highlight?:string;onHighlight?:(id:string)=>void}){
 if(!references.length)return null;
 return <details className="references-panel" onToggle={e=>{if(e.currentTarget.open)e.currentTarget.scrollIntoView({behavior:'smooth',block:'nearest'});}}>
  <summary><span>Why this guess?</span><small>5 retrieved references <b>＋</b></small></summary>
  <div className="references-content"><div className="references-heading"><h2>What GeoGuessr AI retrieved</h2><p>Ranked using visual similarity and geographic weighting. The highlighted reference supplied the final coordinates.</p></div>
  <div className="references-grid">{references.map(ref=><article key={ref.rank} className={`reference-card ${ref.selected?'selected-reference':''} ${highlight===(ref.selected?'model':`reference-${ref.rank}`)?'reference-highlight':''}`}>
   <div className="reference-label"><button className="reference-locate" aria-label={`Locate reference ${ref.rank} on map`} onClick={()=>{onHighlight?.(ref.selected?'model':`reference-${ref.rank}`);document.getElementById('reveal-map')?.scrollIntoView({behavior:'smooth',block:'center'});}}>REFERENCE {ref.rank} ↗</button>{ref.selected&&<strong>Prediction location</strong>}</div>
   <PhotoViewer className="reference-photo" thumbnailSrc={ref.thumbnailUrl} src={ref.imageUrl} label={`Enlarge retrieved reference ${ref.rank}`} dialogLabel={`Retrieved reference ${ref.rank}`} alt={`Retrieved training photo ${ref.rank}${ref.selected?', used for the final location':''}`}/>
   <div className="reference-caption"><span>Visual similarity <b>{ref.cosineSimilarity.toFixed(3)}</b></span><span>{ref.selected?'Selected geographic medoid':'Retrieved neighbour'}</span></div>
  </article>)}</div><p className="reference-disclaimer">Similarity is a cosine score, not a confidence probability. The model chooses a representative location from this set; it need not be the first match.</p></div>
 </details>;
}
