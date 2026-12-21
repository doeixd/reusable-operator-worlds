// Independent reconstruction of the combinatorial counts. No model or example access.
import { readFileSync } from 'node:fs'
const check=(data)=>{
const eq=(a,b)=>{if(JSON.stringify(a)!==JSON.stringify(b))throw Error(JSON.stringify([a,b]))}
const bag=p=>[...p].sort().join("")
const triples=function*(arr){for(const x of arr)for(const y of arr)for(const z of arr)if(x!=y&&x!=z&&y!=z)yield x+y+z}
const add=(m,k)=>m.set(k,(m.get(k)||0)+1)
const result=[]
for(const [i,{words,probe,world}] of data.inputs.entries()){
  const all=new Set([...words,probe]),freq=new Map()
  for(const word of words) if(word.length<6) for(const part of word.matchAll(/(?=(...))/g))add(freq,part[1])
  const whole=[...new Set(words.filter(x=>x.length==3))].sort()
  const d=data.worlds[i];eq(d.world,world);eq(whole,d.whole)
  const ref=new Map()
  for(const p of triples(whole))if(!all.has(p))add(ref,bag(p))
  const rank=[...freq].sort((x,y)=>y[1]-x[1]||x[0].localeCompare(y[0]))
  const test=new RegExp(whole.join("|")), row={world}
  for(const [label,s] of Object.entries(d.supply)){
    const m=s.alphabet
    if(label=="distinct_contexts"||label=="edges_only"){
      const sources=[...new Set(words.filter(p=>[4,5].includes(p.length)))]
      const edge=(p,g)=>p.slice(0,3)==g||p.slice(-3)==g
      const expected=rank.map(x=>x[0]).filter(g=>!whole.includes(g)&&sources.filter(p=>label=="edges_only"?edge(p,g):p.indexOf(g)>=0).length>=3)
      eq(m,expected)
      if(label=="distinct_contexts"){
        eq(m.filter(g=>!sources.some(p=>edge(p,g))),d.interior_only)
        const freqEdge=new Map()
        for(const p of sources) for(const g of new Set([p.slice(0,3),p.slice(-3)])) if(!whole.includes(g))add(freqEdge,g)
        const cut=[...freqEdge.values()].sort((x,y)=>y-x)[m.length-1]
        const n=[...freqEdge.values()].filter(x=>x>cut).length
        const spare=m.length-n
        const mandatory=m.filter(g=>freqEdge.get(g)>cut).length
        const tied=m.filter(g=>freqEdge.get(g)==cut).length
        const otherTies=[...freqEdge.values()].filter(x=>x==cut).length-tied
        row.edges={all:freqEdge.size,required:m.length,cut,min:mandatory+Math.max(0,spare-otherTies),max:mandatory+Math.min(tied,spare),bags:new Set(s.pairs.map(p=>bag(p.slice(0,9)))).size}
      }
    } else if(label!="s0_actual"){
     const n=label=="optimistic_ties"?12:18, cut=label=="all_repeated"?3:rank[n-1][1]
     const filter=rank.filter(([g,f])=>!whole.includes(g)&&f>=cut)
     eq(m,filter.filter(([g,f])=>label!="certain_18"||filter.length<=12||f>cut).map(([g])=>g))
    }
    const a=new Map(),b=new Map(),clean=new Set()
    let total=0
    for(const p of triples(m)){
      if(all.has(p))continue
      total++;add(a,bag(p))
      if(!test.test(p)){clean.add(p);add(b,bag(p))}
    }
    const count=map=>[...ref].reduce((v,[k,n])=>v+Math.min(n,map.get(k)||0),0)
    eq([s.candidates,s.clean,s.aligned_pairs,s.strict_pairs],[total,clean.size,count(a),count(b)])
    const used=new Set()
    for(const pair of s.pairs){
      const [x,y]=pair.split('/')
      eq(clean.has(x),true);eq(bag(x),bag(y));eq(all.has(y),false)
      const ys=y.match(/.../g);eq(new Set(ys).size,3);eq(ys.every(g=>whole.includes(g)),true)
      used.add(x);used.add(y)
    }
    eq(used.size,2*s.strict_pairs);row[label]=s.strict_pairs
  }
  result.push(row)
}
return result
}
console.log(JSON.stringify(check(JSON.parse(readFileSync(new URL('./panel.json',import.meta.url),'utf8'))),null,2))
