// PHÂN TÍCH CHO THIẾT KẾ M1: bài CÓ LẬP TRƯỜNG khác bài TRUNG LẬP ở đâu? Chạy từ gốc repo: node tools/m1_analysis.js
// (1) Cấu trúc (cả 2 dataset, từ results/scd_dump: target, user, parent, label — không cần văn bản):
//     tỉ lệ Neutral theo độ sâu / bài gốc / tự trả lời / nhãn bài cha / loại target; nhất quán Neutral theo người dùng.
// (2) Văn bản (Stanceosaurus có sẵn; ZS-CSD chưa có văn bản trên máy): thành phần nhãn gốc chi tiết, độ dài, dấu hỏi,
//     URL/mention/hashtag, độ trùng từ với target, từ ngữ quan điểm, ngôi thứ nhất, phủ định.
const fs = require('fs');
const J = f => JSON.parse(fs.readFileSync(f, 'utf8'));
const pct = (a, b) => (b ? (100 * a / b).toFixed(1) : 'nan');
const NAMES = { zh: ['Favor', 'Against', 'Neutral'], en: ['Supporting', 'Refuting', 'Other'] };

// ===================== (1) CẤU TRÚC =====================
for (const [lang, f] of [['zh', 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json'], ['en', 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json']]) {
  const S = J(f);
  console.log('\n' + '='.repeat(100) + `\n(1) CẤU TRÚC — ${lang === 'zh' ? 'ZS-CSD' : 'Stanceosaurus'} (nhãn ${NAMES[lang].join('/')})\n` + '='.repeat(100));
  for (const sp of ['train', 'test']) {
    const N = S[sp];
    const depth = v => { let d = 0, x = v; while (x.parent >= 0 && d < 50) { d++; x = N[x.parent]; } return x.parent >= 0 ? null : d; };
    const neu = v => v.label === 2;
    const tab = (title, keyf) => {
      const g = new Map();
      for (const v of N) { const k = keyf(v); if (k === null || k === undefined) continue; const a = g.get(k) || [0, 0]; a[0] += +neu(v); a[1]++; g.set(k, a); }
      console.log(`  ${title}: ` + [...g.entries()].sort((a, b) => String(a[0]).localeCompare(String(b[0]))).map(([k, [a, b]]) => `${k}: ${pct(a, b)}% (${b})`).join(' | '));
    };
    console.log(`\n [${sp}] ${N.length} bài, Neutral ${pct(N.filter(neu).length, N.length)}%`);
    tab('% Neutral theo ĐỘ SÂU (0 = bài gốc)', v => { const d = depth(v); return d === null ? (v.parent >= 0 ? 'cha ngoài split' : null) : (d >= 4 ? '4+' : d); });
    tab('% Neutral theo NHÃN BÀI CHA', v => (v.parent >= 0 ? NAMES[lang][N[v.parent].label] : 'không có cha'));
    tab('% Neutral: TỰ TRẢ LỜI chính mình?', v => (v.parent_user == null ? null : String(v.user) === String(v.parent_user) ? 'tự trả lời' : 'trả lời người khác'));
    if (N[0].ttype) tab('% Neutral theo LOẠI TARGET (n = cụm danh từ, c = mệnh đề)', v => v.ttype);
    // người dùng: nhất quán Neutral
    const byU = new Map();
    for (const v of N) { const k = v.target + '|' + v.user; const a = byU.get(k) || []; a.push(neu(v)); byU.set(k, a); }
    let same = 0, pairs = 0, nAllN = 0, nAllS = 0, nMix = 0, multi = 0;
    for (const a of byU.values()) {
      if (a.length < 2) continue; multi++;
      const k = a.filter(x => x).length; if (k === a.length) nAllN++; else if (k === 0) nAllS++; else nMix++;
      for (let i = 0; i < a.length; i++) for (let j = i + 1; j < a.length; j++) { pairs++; same += +(a[i] === a[j]); }
    }
    const base = N.filter(neu).length / N.length, chance = base * base + (1 - base) * (1 - base);
    console.log(`  NGƯỜI DÙNG (≥2 bài cùng target, ${multi} người): toàn Neutral ${pct(nAllN, multi)}% | toàn có lập trường ${pct(nAllS, multi)}% | lẫn ${pct(nMix, multi)}%` +
      ` ; 2 bài bất kỳ cùng người cùng loại (Neutral/không) ${pct(same, pairs)}% (ngẫu nhiên ${(100 * chance).toFixed(1)}%)`);
    // số bài của người dùng
    const cnt = new Map(); for (const v of N) { const k = v.target + '|' + v.user; cnt.set(k, (cnt.get(k) || 0) + 1); }
    tab('% Neutral theo SỐ BÀI của người viết trong target', v => { const c = cnt.get(v.target + '|' + v.user); return c >= 5 ? '5+' : String(c); });
    tab('% Neutral: người viết có phải TÁC GIẢ BÀI GỐC?', v => { let x = v; while (x.parent >= 0) x = N[x.parent]; return x === v ? null : (String(x.user) === String(v.user) ? 'tác giả gốc' : 'người khác'); });
  }
}

// ===================== (2) VĂN BẢN — Stanceosaurus =====================
const D = J('data/Stanceosaurus_reconstructed_dialogues/train_conversations.json');
console.log('\n' + '='.repeat(100) + '\n(2) VĂN BẢN — Stanceosaurus TRAIN (' + D.length + ' mẫu; bài cần đoán = câu CUỐI)\n' + '='.repeat(100));
const fine = new Map();
for (const x of D) { const k = `${NAMES.en[x.label]} <- ${String(x.final_annotation).trim()}${x.final_leaning !== 'nan' && x.final_leaning ? ' (nghiêng ' + x.final_leaning + ')' : ''}`; fine.set(k, (fine.get(k) || 0) + 1); }
console.log(' Thành phần nhãn gốc chi tiết (Stanceosaurus có 5 nhãn: Supporting/Refuting/Discussing/Querying/Irrelevant):');
for (const [k, v] of [...fine.entries()].sort()) console.log(`   ${String(v).padStart(5)}  ${k}`);

const STOP = new Set('the a an of to in on for is are was were be been and or but that this it its with as at by from will would can could should have has had not no do does did they them their he she his her we our you your i me my so if than then there what which who whom about into over just also more most very all any some such only own same too s t don now'.split(' '));
const words = s => (s.toLowerCase().match(/[a-z][a-z']+/g) || []);
const content = s => words(s).filter(w => !STOP.has(w) && w.length > 2 && w !== 'user' && w !== 'httpurl');
const OPINION = /\b(think|believe|agree|disagree|true|false|fake|lie|lies|lying|liar|real|truth|wrong|right|stupid|idiot|nonsense|hoax|debunk\w*|proof|evidence|fact|facts|actually|obviously|clearly|definitely|absolutely|bullshit|bs|scam|conspiracy|propaganda|misinformation|ridiculous|crazy|insane|lol|lmao)\b/i;
const FEATS = {
  'độ dài (từ, trung vị)': null,
  'có dấu ?': s => /\?/.test(s),
  'có dấu !': s => /!/.test(s),
  'có URL': s => /http|www\.|HTTPURL/i.test(s),
  'có hashtag': s => /#\w/.test(s),
  'ngôi thứ nhất (I/my/me/we)': s => /\b(i|i'm|im|my|me|we|our)\b/i.test(s),
  'từ ngữ quan điểm/đánh giá': s => OPINION.test(s),
  'phủ định (not/no/n\'t/never)': s => /\b(not|no|never|nothing)\b|n't/i.test(s),
  'trùng ≥1 từ nội dung với target': (s, t) => { const T = new Set(content(t)); return content(s).some(w => T.has(w)); },
  'chỉ toàn @mention/URL/emoji (≤3 từ)': s => words(s.replace(/@user/gi, '').replace(/httpurl/gi, '')).length <= 3,
};
const grp = { S: [], R: [], O_irr: [], O_disc: [], O_query: [] };
for (const x of D) {
  const s = x.sentences[x.sentences.length - 1], fa = String(x.final_annotation).trim();
  const k = x.label === 0 ? 'S' : x.label === 1 ? 'R' : fa === 'Irrelevant' ? 'O_irr' : fa === 'Querying' ? 'O_query' : 'O_disc';
  grp[k].push({ s, t: x.target, depth: x.sentences.length - 1 });
}
const head = ['Supporting', 'Refuting', 'Other:Irrelevant', 'Other:Discussing', 'Other:Querying'];
console.log('\n Đặc trưng bề mặt của câu cuối (% mẫu có đặc trưng):');
console.log('   ' + 'đặc trưng'.padEnd(40) + head.map(h => h.padStart(18)).join(''));
for (const [name, fn] of Object.entries(FEATS)) {
  const vals = Object.values(grp).map(a => {
    if (!fn) { const L = a.map(o => words(o.s).length).sort((x, y) => x - y); return String(L[Math.floor(L.length / 2)]); }
    return pct(a.filter(o => fn(o.s, o.t)).length, a.length) + '%';
  });
  console.log('   ' + name.padEnd(40) + vals.map(v => v.padStart(18)).join(''));
}
console.log('   ' + 'số mẫu'.padEnd(40) + Object.values(grp).map(a => String(a.length).padStart(18)).join(''));
console.log('   ' + 'độ sâu = 0 (câu cuối là bài gốc)'.padEnd(40) + Object.values(grp).map(a => (pct(a.filter(o => o.depth === 0).length, a.length) + '%').padStart(18)).join(''));

// ví dụ
console.log('\n Ví dụ ngẫu nhiên (cố định) mỗi nhóm:');
let seed = 3; const r = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
for (const [k, a] of Object.entries(grp)) {
  console.log(`  [${k}]`);
  for (let i = 0; i < 4; i++) { const o = a[Math.floor(r() * a.length)]; console.log(`     target: ${o.t.slice(0, 70)}\n       -> ${o.s.replace(/\s+/g, ' ').slice(0, 200)}`); }
}

// ===================== (3) LRKF v1 TÁCH NEUTRAL SAI Ở ĐÂU (test) =====================
console.log('\n' + '='.repeat(100) + '\n(3) LRKF v1 tách "có lập trường / Neutral" sai ở đâu? (TEST, Presence = có lập trường là lớp dương)\n' + '='.repeat(100));
for (const [lang, f] of [['zh', 'results/scd_dump/scd_dump_zh_LRKFv1_seed1234.json'], ['en', 'results/scd_dump/scd_dump_en_LRKFv1_seed42.json']]) {
  const N = J(f).test;
  const depth = v => { let d = 0, x = v; while (x.parent >= 0 && d < 50) { d++; x = N[x.parent]; } return d; };
  const pN = v => v.P.indexOf(Math.max(...v.P)) === 2;
  const groups = { 'tất cả': () => true };
  for (const d of [0, 1, 2, 3]) groups['độ sâu ' + d + (d === 3 ? '+' : '')] = v => (d === 3 ? depth(v) >= 3 : depth(v) === d);
  groups['cha gold Neutral'] = v => v.parent >= 0 && N[v.parent].label === 2;
  groups['cha gold F/A'] = v => v.parent >= 0 && N[v.parent].label !== 2;
  console.log(` ${lang === 'zh' ? 'ZS-CSD' : 'Stanceosaurus'}:`);
  for (const [g, fn] of Object.entries(groups)) {
    const V = N.filter(fn); if (!V.length) continue;
    let tp = 0, fp = 0, fn_ = 0, tn = 0;
    for (const v of V) { const y = v.label !== 2, p = !pN(v); if (y && p) tp++; else if (!y && p) fp++; else if (y && !p) fn_++; else tn++; }
    const f1p = 200 * tp / (2 * tp + fp + fn_), f1n = 200 * tn / (2 * tn + fn_ + fp);
    console.log(`   ${g.padEnd(18)} n=${String(V.length).padStart(4)} | Neutral thật ${pct(tn + fp, V.length).padStart(5)}% | LRKF đoán Neutral ${pct(tn + fn_, V.length).padStart(5)}% | ` +
      `F1 Neutral ${f1n.toFixed(1).padStart(5)} | F1 có-lập-trường ${f1p.toFixed(1).padStart(5)} | acc ${pct(tp + tn, V.length)}%`);
  }
  // LRKF có dùng tín hiệu "cha Neutral"? P(LRKF đoán Neutral | cha được LRKF đoán Neutral)
  const kids = N.filter(v => v.parent >= 0);
  const a = kids.filter(v => pN(N[v.parent])), b = kids.filter(v => !pN(N[v.parent]));
  console.log(`   LRKF đoán Neutral khi LRKF đoán cha Neutral: ${pct(a.filter(pN).length, a.length)}% | khi cha không Neutral: ${pct(b.filter(pN).length, b.length)}%` +
    `  (thật: cha Neutral -> con Neutral ${pct(kids.filter(v => N[v.parent].label === 2 && v.label === 2).length, kids.filter(v => N[v.parent].label === 2).length)}%)`);
}
