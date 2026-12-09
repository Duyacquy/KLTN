// Chẩn đoán M3 (ZS-CSD): cạnh sai theo phe GOLD cấp người dùng, theo độ sâu; người dùng sai phe; người viết nhiều bài.
// Chạy từ gốc repo: node tools/m3_damage.js [dev|test]   (M2 pair+ctx seed 1234 vs luật cấu trúc)
// Mỗi cạnh sai (theo phe GOLD cấp người dùng) kéo sai bao nhiêu nút F/A? (ZS test, cây = 1 thành phần)
const fs=require('fs');const J=f=>JSON.parse(fs.readFileSync(f,'utf8'));
const M=J('results/m2_dump/m2_dump_zscsd.json'),S=J('results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json');
const sp=process.argv[2]||'test', nodes=S[sp], meta=M.meta[sp];
const dir=v=>v.label===0?1:v.label===1?-1:0;
for (const [name,wf] of [['cấu trúc',()=>-1],['M2 seed1234',(i)=>{let p=Math.min(Math.max(M.prob['pair+ctx|1234'][sp][i],1e-3),1-1e-3);return Math.log((1-p)/p)}]]){
 let agg={edgesGold:0,errGold:0,errOnNeutralUser:0,errNearRoot:0,dmgSum:0,errs:0,lab:0,labErr:0,depthErr:[0,0,0,0],depthTot:[0,0,0,0]};
 const targets=[...new Set(nodes.map(v=>v.target))];
 for(const t of targets){
  // phe gold cấp người dùng
  const gu=new Map(); nodes.forEach(v=>{if(v.target===t&&dir(v)){const u=String(v.user);gu.set(u,(gu.get(u)||0)+dir(v));}});
  const g=u=>{const x=gu.get(u);return x?Math.sign(x):0;};
  const W=new Map(),add=(a,b,w)=>{if(!W.has(a))W.set(a,new Map());W.get(a).set(b,(W.get(a).get(b)||0)+w);};
  const E=[]; meta.forEach((p,i)=>{const c=nodes[p.idx];if(c.target!==t)return;const a=String(c.user),b=String(c.parent_user);if(a===b)return;const w=wf(i);add(a,b,w);add(b,a,w);E.push({a,b,i,depth:(()=>{let d=0,x=c;while(x.parent>=0){d++;x=nodes[x.parent];}return d;})()});});
  // phân hoạch: phổ + greedy (như m2_local)
  const C=[...W.keys()],id=new Map(C.map((u,i)=>[u,i]));let c=0;for(const u of C){let r=0;for(const[,w]of W.get(u))r+=Math.abs(w);c=Math.max(c,r);}
  let x=C.map((_,i)=>Math.sin(i+1));for(let it=0;it<300;it++){const y=x.map(v=>c*v);C.forEach((u,i)=>{for(const[v,w]of W.get(u))if(w)y[i]+=w*x[id.get(v)];});const n=Math.hypot(...y)||1;x=y.map(v=>v/n);}
  const s=new Map(C.map((u,i)=>[u,x[i]>=0?1:-1]));
  for(let it=0;it<50;it++){let ch=0;for(const u of C){let h=0;for(const[v,w]of W.get(u))if(w)h+=w*s.get(v);const ns=h>=0?1:-1;if(h&&ns!==s.get(u)){s.set(u,ns);ch++;}}if(!ch)break;}
  // hướng oracle: chọn o để khớp gold nhiều nhất
  let o=0;for(const[u]of gu)if(s.has(u))o+=s.get(u)*g(u);o=o>=0?1:-1;
  // nút F/A bị sai theo người dùng
  const wrongU=new Set([...gu.keys()].filter(u=>s.has(u)&&g(u)&&s.get(u)*o!==g(u)));
  // cạnh giữa 2 người có phe gold: đúng nếu (s_a≠s_b) == (g_a≠g_b)
  const seen=new Set();
  for(const e of E){const k=e.a<e.b?e.a+'|'+e.b:e.b+'|'+e.a;if(seen.has(k))continue;seen.add(k);
   if(!g(e.a)||!g(e.b))continue; agg.edgesGold++; const d=Math.min(e.depth,3); agg.depthTot[d]++;
   const ok=(s.get(e.a)!==s.get(e.b))===(g(e.a)!==g(e.b)); if(!ok){agg.errGold++;agg.depthErr[d]++;}}
  // số nút F/A sai trong cây
  nodes.forEach(v=>{if(v.target===t&&dir(v)&&wrongU.has(String(v.user)))agg.dmgSum++;});
  agg.uWrong=(agg.uWrong||0)+wrongU.size; agg.uTot=(agg.uTot||0)+[...gu.keys()].filter(u=>s.has(u)&&g(u)).length;
  for(const u of wrongU){const n=nodes.filter(v=>v.target===t&&dir(v)&&String(v.user)===u).length; if(n>=5){agg.heavyWrong=(agg.heavyWrong||0)+n;}}
  for(const u of gu.keys()){const n=nodes.filter(v=>v.target===t&&dir(v)&&String(v.user)===u).length; if(n>=5){agg.heavyTot=(agg.heavyTot||0)+n; agg.heavyU=(agg.heavyU||0)+1;}}
 }
 const tot=nodes.filter(v=>dir(v)).length;
 console.log(`  [${name}] NGƯỜI DÙNG sai phe: ${agg.uWrong}/${agg.uTot} (${(100*agg.uWrong/agg.uTot).toFixed(1)}%) | người viết >=5 bài F/A: ${agg.heavyU} người, ${agg.heavyTot} bài, bài sai ${agg.heavyWrong||0} (${(100*(agg.heavyWrong||0)/agg.heavyTot).toFixed(1)}%)`);
 console.log(`${sp} ${name}: cạnh giữa 2 người CÓ phe gold: ${agg.edgesGold}, sai ${agg.errGold} (${(100*agg.errGold/agg.edgesGold).toFixed(1)}%); nút F/A sai ${agg.dmgSum}/${tot} (${(100*agg.dmgSum/tot).toFixed(1)}%)`);
 console.log(`   % cạnh sai theo độ sâu cạnh (con ở độ sâu 1 = trả lời bài gốc, 2, 3+): `+[1,2,3].map(d=>`${d}: ${agg.depthErr[d]}/${agg.depthTot[d]} (${(100*agg.depthErr[d]/agg.depthTot[d]).toFixed(1)}%)`).join(' | '));
}
