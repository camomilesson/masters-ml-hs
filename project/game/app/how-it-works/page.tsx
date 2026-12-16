import type { Metadata } from 'next';
import HowItWorks from '@/components/HowItWorks';
export const metadata:Metadata={title:'How it works · GeoGuessr AI',description:'The measured path from image embeddings to geographic retrieval, and the live classroom game.'};
export default function Page(){return <HowItWorks/>;}
