'use client';
import dynamic from 'next/dynamic';
export default dynamic(()=>import('./Map'),{ssr:false,loading:()=> <div className="map-loading">Opening the map…</div>});
