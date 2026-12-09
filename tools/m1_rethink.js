// PHÂN TÍCH LẠI M1: "có lập trường" do đâu quyết định, LRKF và M1 cũ nắm được phần nào, cùng sai ở đâu.
// Chạy từ gốc repo: node tools/m1_rethink.js > results/m1_rethink_output.txt
// Cần: data/ZS-CSD, data/Stanceosaurus_reconstructed_dialogues, results/scd_dump (LRKF v1), results/m1_dump (M1).
const fs = require('fs');
const J = f => JSON.parse(fs.readFileSync(f, 'utf8'));
const f2 = x => (Number.isFinite(x) ? x.toFixed(2) : 'nan');
const pc = (a, b) => (b ? (100 * a / b).toFixed(1) : '—');
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
let _s = 7; const rnd = () => ((_s = (_s * 1103515245 + 12345) % 2147483648) / 2147483648);
function auc(y, s) {
  const n = y.length, idx = s.map((v, i) => i).sort((a, b) => s[a] - s[b]); let i = 0, sp = 0, P = 0;
  while (i < n) { let j = i; while (j + 1 < n && s[idx[j + 1]] === s[idx[i]]) j++; const r = (i + j) / 2 + 1; for (let k = i; k <= j; k++) if (y[idx[k]]) { sp += r; P++; } i = j + 1; }
  const N = n - P; return P && N ? 100 * (sp - P * (P + 1) / 2) / (P * N) : NaN;
}
function f1c(y, p, c) { let tp = 0, fp = 0, fn = 0; for (let i = 0; i < y.length; i++) { if (p[i] === c && y[i] === c) tp++; else if (p[i] === c) fp++; else if (y[i] === c) fn++; } return tp ? 200 * tp / (2 * tp + fp + fn) : 0; }
const mf1 = (y, s, th) => { const p = s.map(v => +(v >= th)); return (f1c(y, p, 0) + f1c(y, p, 1)) / 2; };
const bestTh = (y, s) => { let b = [-1, 0.5]; for (let t = 0.02; t < 0.981; t += 0.01) { const m = mf1(y, s, t); if (m > b[0]) b = [m, t]; } return b[1]; };
// nhắc chủ đề (giống m1_local)
const PREF = ['反对', '反感', '不喜欢', '讨厌', '抵制', '排斥', '厌恶', '不愿意', '不支持', '不赞成', '拒绝', '吐槽', '支持', '赞成', '喜欢', '建议', '应当', '应该', '认为', '质疑'];
const core = t => { for (const p of PREF) if (t.startsWith(p) && t.length > p.length + 1) return t.slice(p.length); return t; };
const STOPC = new Set('的了是在和与及对把被就都也还又很更最不没有这那个一上下中之为以于而或吗呢吧啊'.split(''));
const big = s => { const o = new Set(), c = [...s.replace(/[\s\p{P}\p{S}a-z0-9]/giu, '')]; for (let i = 0; i + 1 < c.length; i++) if (!(STOPC.has(c[i]) && STOPC.has(c[i + 1]))) o.add(c[i] + c[i + 1]); return o; };
const STOPW = new Set('the a an of to in on for is are was were be been and or but that this it its with as at by from will would can could should have has had not no do does did they them their he she his her we our you your i me my so if than then there what which who about into over just also more most very all any some such only user httpurl'.split(' '));
const cw = s => (s.toLowerCase().match(/[a-z][a-z']+/g) || []).filter(w => w.length > 2 && !STOPW.has(w));
function mentions(s, t, lang) {
  if (!s) return false;
  if (lang === 'en') { const T = new Set(cw(t)); return cw(s).some(w => T.has(w)); }
  const k = core(t); if (/^[\x00-\x7F]+$/.test(k)) return s.toLowerCase().includes(k.toLowerCase());
  const B = big(k), S = big(s); for (const b of B) if (S.has(b)) return true; return false;
}
const SRC = {
  zscsd: { dir: 'data/ZS-CSD/', files: ['train_data.json', 'dev_data.json', 'test_data.json'], scd: 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json', lang: 'zh' },
  stance: { dir: 'data/Stanceosaurus_reconstructed_dialogues/', files: ['train_conversations.json', 'dev_conversations.json', 'test_conversations.json'], scd: 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json', lang: 'en' },
};
const LAB = ['F', 'A', 'N'];
const cut = (s, n) => (s || '').replace(/\s+/g, ' ').slice(0, n);

for (const ds of ['zscsd', 'stance']) {
  const C = SRC[ds], D = {}, S = J(C.scd), M = J(`results/m1_dump/m1_dump_${ds}.json`);
  ['train', 'dev', 'test'].forEach((sp, k) => (D[sp] = J(C.dir + C.files[k])));
  const V = M.best_variant, ens = sp => D[sp].map((_, i) => mean(M.seeds.map(sd => M.prob[`${V}|${sd}`][sp][i])));
  const Y = sp => D[sp].map(x => +(Number(x.label) !== 2));
  console.log('\n' + '#'.repeat(110) + `\n# ${ds.toUpperCase()}   (M1 = ${V}, ensemble 3 seed; LRKF v1 = 1 − P(Neutral))\n` + '#'.repeat(110));

  // ---------- (A) "có lập trường" có phải là tính chất của RIÊNG câu chữ không? ----------
  // Cùng một câu trả lời (chuẩn hoá) xuất hiện trong NHIỀU hội thoại khác nhau (cha khác nhau) -> nhãn có giống nhau không?
  const norm = s => s.replace(/\s+/g, '').replace(/@\S+/g, '').toLowerCase();
  const byChild = new Map(), seenConv = new Set();
  for (const x of D.train) {
    const s = x.sentences, conv = JSON.stringify(s); if (seenConv.has(conv)) continue; seenConv.add(conv);   // bỏ bản soi gương
    const k = norm(s[s.length - 1]); if (k.length < 1) continue;
    if (!byChild.has(k)) byChild.set(k, []); byChild.get(k).push({ y: +(Number(x.label) !== 2), par: s.length > 1 ? s[s.length - 2] : '', tgt: x.target });
  }
  let grp = 0, mixed = 0, nPost = 0; const exMixed = [];
  for (const [k, a] of byChild) {
    if (a.length < 2 || new Set(a.map(v => v.par)).size < 2) continue;
    grp++; nPost += a.length; const ys = new Set(a.map(v => v.y)); if (ys.size > 1) { mixed++; if (exMixed.length < 6) exMixed.push([k, a]); }
  }
  console.log(`\n(A) CÙNG MỘT CÂU, KHÁC NGỮ CẢNH (train, đã bỏ bản soi gương): ${grp} câu xuất hiện ở ≥2 hội thoại khác cha (${nPost} bài);`);
  console.log(`    trong đó ${mixed} câu (${pc(mixed, grp)}%) có CẢ nhãn "có lập trường" LẪN "trung lập" -> nhãn phụ thuộc ngữ cảnh, không chỉ câu chữ.`);
  for (const [k, a] of exMixed) console.log(`      "${cut(k, 30)}": ` + a.slice(0, 4).map(v => `${v.y ? 'LT' : 'N'} [chủ đề ${cut(v.tgt, 14)} | cha: ${cut(v.par, 28)}]`).join(' ; '));

  // ---------- (B) Mỗi nguồn thông tin giải thích được bao nhiêu (AUC test) ----------
  const depthOf = x => Math.min(x.sentences.length - 1, 4);
  const yTr = Y('train'), dTr = D.train.map(depthOf);
  const prior = [0, 1, 2, 3, 4].map(d => { const ix = dTr.map((v, i) => i).filter(i => dTr[i] === d); return ix.length ? mean(ix.map(i => yTr[i])) : 0.5; });
  const yT = Y('test'), dT = D.test.map(depthOf), sL = S.test.map(v => 1 - v.P[2]), sM = ens('test');
  const par = S.test.map(v => v.parent), hasP = par.map(p => p != null && p >= 0);
  const pGold = par.map(p => (p != null && p >= 0 ? yT[p] : null));             // nhãn THẬT có lập trường của bài cha (oracle)
  const pLR = par.map(p => (p != null && p >= 0 ? sL[p] : null));               // LRKF đoán cho bài cha
  // ước lượng P(con có LT | độ sâu, cha có LT) trên DEV (dev có cùng cấu trúc cha) -> điểm "cấu trúc + cha oracle"
  const yD = Y('dev'), dD = D.dev.map(depthOf), parD = S.dev.map(v => v.parent);
  const tab = new Map(); D.dev.forEach((_, i) => { const p = parD[i]; const k = `${Math.min(dD[i], 2)}|${p != null && p >= 0 ? yD[p] : 'r'}`; const a = tab.get(k) || [0, 0]; a[0] += yD[i]; a[1]++; tab.set(k, a); });
  const sStructOracle = D.test.map((_, i) => { const k = `${Math.min(dT[i], 2)}|${pGold[i] === null ? 'r' : pGold[i]}`; const a = tab.get(k); return a ? (a[0] + 1) / (a[1] + 2) : 0.5; });
  const sDepth = dT.map(d => prior[d]);
  const sMent = D.test.map((x, i) => +mentions(x.sentences[x.sentences.length - 1], x.target, C.lang) + 0.01 * prior[dT[i]]);
  console.log(`\n(B) MỖI NGUỒN THÔNG TIN TÁCH "CÓ LẬP TRƯỜNG" ĐƯỢC BAO NHIÊU (AUC test; 50 = đoán mò)`);
  console.log(`    chỉ độ sâu (tỉ lệ train)                         ${f2(auc(yT, sDepth))}`);
  console.log(`    chỉ "bài cuối nhắc chủ đề" (+ độ sâu phá hoà)      ${f2(auc(yT, sMent))}`);
  console.log(`    độ sâu + nhãn THẬT của bài cha (oracle, bảng dev) ${f2(auc(yT, sStructOracle))}   <- nếu biết chắc cha có LT hay không`);
  console.log(`    LRKF v1                                          ${f2(auc(yT, sL))}`);
  console.log(`    M1 cũ                                            ${f2(auc(yT, sM))}`);
  const ixP = D.test.map((_, i) => i).filter(i => hasP[i]);
  console.log(`    (chỉ bài có cha trong split, n=${ixP.length}) LRKF-điểm-của-CHA làm điểm cho CON: ${f2(auc(ixP.map(i => yT[i]), ixP.map(i => pLR[i])))} | nhãn thật cha: ${f2(auc(ixP.map(i => yT[i]), ixP.map(i => pGold[i])))}`);

  // ---------- (C) Lỗi: ai sai, sai loại gì ----------
  const thL = bestTh(Y('dev'), S.dev.map(v => 1 - v.P[2])), thM = bestTh(Y('dev'), ens('dev'));
  const pL = sL.map(v => +(v >= thL)), pM = sM.map(v => +(v >= thM));
  const cat = yT.map((y, i) => (pL[i] !== y) * 2 + (pM[i] !== y));               // 0 cả đúng, 1 chỉ M1 sai, 2 chỉ LRKF sai, 3 cả sai
  const n = yT.length, cnt = c => cat.filter(v => v === c).length;
  console.log(`\n(C) LỖI (ngưỡng chọn trên dev: LRKF ${f2(thL)}, M1 ${f2(thM)}) — n=${n}: cả đúng ${pc(cnt(0), n)}% | chỉ M1 sai ${pc(cnt(1), n)}% | chỉ LRKF sai ${pc(cnt(2), n)}% | CẢ HAI SAI ${pc(cnt(3), n)}%`);
  const both = yT.map((_, i) => i).filter(i => cat[i] === 3);
  const fn = both.filter(i => yT[i] === 1), fp = both.filter(i => yT[i] === 0);
  console.log(`    cả hai sai: ${both.length} bài = ${fn.length} bài CÓ LT bị đoán trung lập (bỏ sót) + ${fp.length} bài TRUNG LẬP bị đoán có LT (báo nhầm)`);
  const row = (name, f) => {
    const keys = [...new Set(D.test.map((x, i) => f(i)))].sort();
    console.log(`    theo ${name}:`);
    for (const k of keys) {
      const all = yT.map((_, i) => i).filter(i => f(i) === k); if (all.length < 15) continue;
      const b = all.filter(i => cat[i] === 3);
      console.log(`      ${String(k).padEnd(30)} n=${String(all.length).padStart(4)} | %LT ${pc(all.filter(i => yT[i]).length, all.length).padStart(5)} | cả hai sai ${pc(b.length, all.length).padStart(5)}% ` +
        `(bỏ sót ${b.filter(i => yT[i] === 1).length}, báo nhầm ${b.filter(i => yT[i] === 0).length}) | chỉ M1 sai ${pc(all.filter(i => cat[i] === 1).length, all.length)}% | chỉ LRKF sai ${pc(all.filter(i => cat[i] === 2).length, all.length)}%`);
    }
  };
  row('độ sâu', i => `sâu ${dT[i] >= 3 ? '≥3' : dT[i]}`);
  row('nhãn thật bài cha', i => (pGold[i] === null ? 'không có cha trong split' : pGold[i] ? 'cha có LT' : 'cha trung lập'));
  row('bài cuối nhắc chủ đề', i => (mentions(D.test[i].sentences.at(-1), D.test[i].target, C.lang) ? 'có nhắc' : 'không nhắc'));
  row('cha nhắc chủ đề', i => (D.test[i].sentences.length < 2 ? 'không có cha' : mentions(D.test[i].sentences.at(-2), D.test[i].target, C.lang) ? 'cha có nhắc' : 'cha không nhắc'));
  if (ds === 'stance') row('nhãn gốc chi tiết', i => { const x = D.test[i]; return `${x.final_annotation}${x.final_leaning && x.final_leaning !== 'nan' ? '/' + x.final_leaning : ''}`; });
  const lenOf = s => (C.lang === 'zh' ? [...s].length : (s.match(/\S+/g) || []).length);
  row('độ dài bài cuối', i => { const L = lenOf(D.test[i].sentences.at(-1)); return C.lang === 'zh' ? (L <= 10 ? 'a ≤10 chữ' : L <= 30 ? 'b 11-30' : 'c >30') : (L <= 8 ? 'a ≤8 từ' : L <= 25 ? 'b 9-25' : 'c >25'); });

  // ---------- (D) Đọc ví dụ cả hai cùng sai ----------
  const show = (arr, title, k) => {
    console.log(`\n(D) ${title} — ${k} ví dụ ngẫu nhiên (cả LRKF và M1 cùng sai):`);
    const pick = [...arr].sort(() => rnd() - 0.5).slice(0, k);
    for (const i of pick) {
      const x = D.test[i], s = x.sentences;
      const extra = ds === 'stance' ? ` | gốc: ${x.final_annotation}${x.final_leaning && x.final_leaning !== 'nan' ? '/' + x.final_leaning : ''}` : '';
      console.log(`  #${i} chủ đề: ${cut(x.target, 60)} | nhãn ${LAB[x.label]} | sâu ${s.length - 1} | cha: ${pGold[i] === null ? '—' : LAB[D.test[par[i]].label]} | LRKF ${f2(sL[i])} M1 ${f2(sM[i])}${extra}`);
      if (s.length > 2) console.log(`      ông : ${cut(s[s.length - 3], 110)}`);
      if (s.length > 1) console.log(`      cha : ${cut(s[s.length - 2], 140)}`);
      console.log(`      CUỐI: ${cut(s[s.length - 1], 200)}`);
    }
  };
  show(fn, 'BỎ SÓT: nhãn CÓ lập trường, cả hai đoán TRUNG LẬP', 12);
  show(fp, 'BÁO NHẦM: nhãn TRUNG LẬP, cả hai đoán CÓ lập trường', 12);
}

// ---------- (E) Đo 2 cơ chế thấy được khi đọc lỗi: (1) KẾ THỪA qua đồng tình, (2) TRÔI CHỦ ĐỀ ----------
// (1) bài cuối mở đầu bằng lời đồng tình/hưởng ứng ngắn -> có LT phụ thuộc vào CHA có LT hay không?
// (2) khoảng cách (số lượt) từ bài cuối lùi về lượt GẦN NHẤT có nhắc chủ đề -> tỉ lệ trung lập tăng theo độ trôi?
const AGREE = { zh: /^(对|是的|是啊|确实|同意|赞同|说得对|有道理|没错|我也是|我也|真的|\+1|太对了|就是|嗯)/, en: /^(@\S+\s+)*(yes|yeah|yep|exactly|agreed?|true|right|same|this|so true|absolutely|indeed|correct|100%|\+1)\b/i };
for (const ds of ['zscsd', 'stance']) {
  const C = SRC[ds], S = J(C.scd), M = J(`results/m1_dump/m1_dump_${ds}.json`);
  console.log('\n' + '#'.repeat(110) + `\n# (E) ${ds.toUpperCase()} — KẾ THỪA và TRÔI CHỦ ĐỀ\n` + '#'.repeat(110));
  const tr = J(C.dir + C.files[0]), te = J(C.dir + C.files[2]);
  // (1) kế thừa: cần nhãn cha -> dùng chính chuỗi trong train: cha là sample nếu prefix tồn tại
  const lab = new Map(); for (const x of tr) lab.set(x.target + '\u0001' + JSON.stringify(x.sentences), Number(x.label));
  const tabA = {};
  for (const x of tr) {
    const s = x.sentences; if (s.length < 2) continue;
    const pl = lab.get(x.target + '\u0001' + JSON.stringify(s.slice(0, -1))); if (pl === undefined) continue;
    const ag = AGREE[C.lang].test(s[s.length - 1].trim()), k = `${ag ? 'mở đầu ĐỒNG TÌNH' : 'không'} | cha ${pl === 2 ? 'trung lập' : 'có LT'}`;
    const a = tabA[k] || [0, 0]; a[0] += +(Number(x.label) !== 2); a[1]++; tabA[k] = a;
  }
  console.log('(E1) KẾ THỪA (train, chỉ bài có cha trong dữ liệu): % bài cuối CÓ lập trường');
  for (const k of Object.keys(tabA).sort()) console.log(`     ${k.padEnd(36)} n=${String(tabA[k][1]).padStart(5)} | có LT ${pc(tabA[k][0], tabA[k][1])}%`);
  // (2) trôi chủ đề: khoảng cách tới lượt gần nhất nhắc chủ đề (0 = bài cuối tự nhắc; 'không lượt nào' = cả chuỗi không nhắc)
  const dist = x => { const s = x.sentences; for (let k = 0; k < s.length; k++) if (mentions(s[s.length - 1 - k], x.target, C.lang)) return k; return 99; };
  const bucket = (k, d) => (k === 99 ? 'z cả chuỗi không nhắc' : k >= 3 ? 'c ≥3 lượt trước' : `${k === 0 ? 'a tự nhắc (0)' : 'b ' + k + ' lượt trước'}`);
  const tabD = {};
  for (const x of tr) { const d = Math.min(x.sentences.length - 1, 3), k = bucket(dist(x)); const key = `${k} | sâu ${d === 3 ? '≥3' : d}`; const a = tabD[key] || [0, 0]; a[0] += +(Number(x.label) === 2); a[1]++; tabD[key] = a; }
  console.log('(E2) TRÔI CHỦ ĐỀ (train): % TRUNG LẬP theo "lượt gần nhất có nhắc chủ đề" × độ sâu');
  for (const k of Object.keys(tabD).sort()) if (tabD[k][1] >= 30) console.log(`     ${k.padEnd(36)} n=${String(tabD[k][1]).padStart(5)} | trung lập ${pc(tabD[k][0], tabD[k][1])}%`);
  // AUC test: điểm khoảng cách (tỉ lệ train theo khoảng cách) vs độ sâu
  const pr = {}; for (const x of tr) { const k = bucket(dist(x)); const a = pr[k] || [0, 0]; a[0] += +(Number(x.label) !== 2); a[1]++; pr[k] = a; }
  const yT = te.map(x => +(Number(x.label) !== 2)), sD = te.map(x => { const a = pr[bucket(dist(x))]; return a[0] / a[1]; });
  console.log(`     AUC test chỉ dùng "khoảng cách tới lượt nhắc chủ đề": ${f2(auc(yT, sD))}`);
  if (ds === 'stance') {
    const urlOnly = te.filter(x => x.sentences[x.sentences.length - 1].replace(/HTTPURL|https?:\/\/\S+|@\S+|[\s\p{P}\p{S}]/gu, '').length < 3);
    console.log(`(E3) Bài cuối CHỈ có URL/@/ký hiệu (không có chữ): ${urlOnly.length}/${te.length} test (${pc(urlOnly.length, te.length)}%), % có LT ${pc(urlOnly.filter(x => Number(x.label) !== 2).length, urlOnly.length)}% -> nhãn dựa vào nội dung link, mô hình không thấy`);
  }
}
