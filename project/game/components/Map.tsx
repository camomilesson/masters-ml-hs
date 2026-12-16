'use client';
import { useEffect, useRef } from 'react';
import L from 'leaflet';
import type { Point } from '@/lib/game';
import { color } from '@/lib/client';
export type Pin=Point & {id:string;name:string;referenceRank?:number;reference?:boolean};
export default function GameMap({pins=[],choice,onPick,locked=false,fitKey='',highlight,onHighlight}:{pins?:Pin[];choice?:Point|null;onPick?:(p:Point)=>void;locked?:boolean;fitKey?:string;highlight?:string;onHighlight?:(id:string)=>void}){
  const element=useRef<HTMLDivElement>(null),map=useRef<L.Map|null>(null),layer=useRef<L.LayerGroup|null>(null);
  const pinKey=JSON.stringify(pins);
  const pick=useRef(onPick),isLocked=useRef(locked),lastFit=useRef('');pick.current=onPick;isLocked.current=locked;
  useEffect(()=>{
    if(!element.current)return;
    const m=L.map(element.current,{center:[40,-3.4],zoom:5.5,zoomSnap:.5,zoomAnimation:false,fadeAnimation:false,markerZoomAnimation:false,minZoom:4,maxBounds:[[33,-15],[47,9]],maxBoundsViscosity:.7});map.current=m;
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'}).addTo(m);
    layer.current=L.layerGroup().addTo(m);
    m.fitBounds([[35.8,-9.6],[43.9,3.4]],{padding:[12,12]});
    m.on('click',(e:L.LeafletMouseEvent)=>{if(!isLocked.current)pick.current?.({latitude:e.latlng.lat,longitude:e.latlng.lng});});
    const observer=new ResizeObserver(()=>m.invalidateSize());observer.observe(element.current);
    return()=>{observer.disconnect();m.remove();map.current=null;};
  },[]);
  useEffect(()=>{
    if(!map.current||!layer.current)return;layer.current.clearLayers();
    const all=[...pins];if(choice&&!pins.length)all.push({...choice,id:'you',name:'Your guess'});
    for(const pin of all){
      const el=document.createElement('div');el.className=`map-pin ${pin.id==='truth'?'truth-pin':pin.id==='model'?'model-pin':''} ${pin.reference?'reference-pin':''} ${pin.id==='model'&&pin.referenceRank?'model-reference':''} ${highlight===pin.id?'pin-highlight':''}`;
      el.style.background=pin.reference?'#fffef9':pin.id==='you'?'#153b31':color(pin.id);el.textContent=pin.reference?String(pin.referenceRank):pin.id==='truth'?'★':pin.id==='model'?'M':pin.name.charAt(0).toUpperCase();if(pin.referenceRank)el.dataset.reference=String(pin.referenceRank);
      const label=document.createElement('span');label.textContent=pin.name;
      L.marker([pin.latitude,pin.longitude],{icon:L.divIcon({html:el,className:'pin-wrapper',iconSize:[32,32],iconAnchor:[16,16]}),title:pin.name,zIndexOffset:highlight===pin.id?2000:pin.id==='truth'?1000:pin.id==='model'?200:0}).bindTooltip(label,{direction:'top',offset:[0,-15]}).on('click',()=>onHighlight?.(pin.id)).addTo(layer.current);
    }
    if(pins.length&&fitKey!==lastFit.current){map.current.fitBounds(L.latLngBounds(pins.map(p=>[p.latitude,p.longitude])),{padding:[45,45],maxZoom:10});lastFit.current=fitKey;}
  },[pinKey,choice?.latitude,choice?.longitude,highlight,fitKey,onHighlight]);
  return <div ref={element} className={`game-map ${onPick&&!locked?'pickable':''}`} aria-label={onPick?'Zoomable map of Spain. Tap to place your guess.':'Map of player guesses and the actual location.'}/>;
}
