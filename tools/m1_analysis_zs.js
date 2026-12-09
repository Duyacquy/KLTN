// PHÂN TÍCH VĂN BẢN ZS-CSD CHO M1: bài có lập trường vs trung lập. Chạy từ gốc repo: node tools/m1_analysis_zs.js
// Cần data/ZS-CSD/{train,dev,test}_data.json. Bài cần đoán = câu CUỐI của mỗi mẫu; độ sâu = số câu − 1.
const fs = require('fs');
const L = sp => JSON.parse(fs.readFileSync(`data/ZS-CSD/${sp}_data.json`, 'utf8'));
const pct = (a, b) => (b ? (100 * a / b).toFixed(1) : '-');
const NAME = ['Favor', 'Against', 'Neutral'];

// lõi target: bỏ tiền tố cực tính (như TPN) để đo "có nhắc chủ đề"
const PREF = ['反对', '反感', '不喜欢', '讨厌', '抵制', '排斥', '厌恶', '不愿意', '不支持', '不赞成', '拒绝', '吐槽', '支持', '赞成', '喜欢', '建议', '应当', '应该'];
const core = t => { for (const p of PREF) if (t.startsWith(p) && t.length > p.length + 1) return t.slice(p.length); return t; };
const STOPC = new Set('的了是在和与及对把被就都也还又很更最不没有这那个一上下中之为以于而或吗呢吧啊'.split(''));
const bigrams = s => { const o = new Set(); const c = [...s.replace(/[\s\p{P}\p{S}a-z0-9]/giu, '')]; for (let i = 0; i + 1 < c.length; i++) if (!(STOPC.has(c[i]) && STOPC.has(c[i + 1]))) o.add(c[i] + c[i + 1]); return o; };
const mentions = (s, t) => {
  const k = core(t), low = s.toLowerCase();
  if (/^[\x00-\x7F]+$/.test(k)) return low.includes(k.toLowerCase());          // target Latin (vd Sora)
  const B = bigrams(k), S = bigrams(s); for (const b of B) if (S.has(b)) return true; return false;
};
const FEATS = {
  'nhắc chủ đề (≥1 bigram lõi target)': (s, t) => mentions(s, t),
  'câu hỏi (？/?/吗/呢/什么/怎么/为什么/难道)': s => /[？?]|吗|呢$|什么|怎么|为什么|为啥|咋|难道/.test(s),
  'độ dài ≤ 10 ký tự': s => [...s].length <= 10,
  'đồng tình ngắn (对/没错/确实/同意/赞同/说得好/有道理/是的/+1/顶)': s => /说得对|说的对|没错|确实|同意|赞同|赞成|说得好|说的好|有道理|是的|^对|对啊|对呀|\+1|顶|支持你|同感/.test(s),
  'phản bác ngắn (胡说/放屁/扯/不对/错了/你懂/呵呵/搞笑/别/瞎)': s => /胡说|放屁|扯淡|瞎扯|不对|错了|你懂个|呵呵|搞笑|别逗|瞎说|滚|无知|脑残|傻|蠢|洗地|杠/.test(s),
  'từ đánh giá (好/坏/牛/厉害/垃圾/恶心/喜欢/讨厌/支持/反对/应该/不该)': s => /好|坏|牛|厉害|垃圾|恶心|喜欢|讨厌|支持|反对|应该|不该|必须|可怕|离谱|太.{0,3}了/.test(s),
  'cười/đùa (哈哈/笑死/hhh/[笑]/😂/doge)': s => /哈哈|笑死|hhh|\[笑|😂|doge|\[允悲|\[二哈/i.test(s),
  'nhắc người khác (@/你/您)': s => /@|你|您/.test(s),
  'ngôi thứ nhất (我)': s => /我/.test(s),
  'phủ định (不/没/别/非)': s => /不|没|别|非/.test(s),
};

for (const sp of ['train', 'test']) {
  const D = L(sp);
  console.log('\n' + '='.repeat(110) + `\nZS-CSD ${sp.toUpperCase()} — ${D.length} mẫu (câu cuối). % mẫu có đặc trưng, theo nhãn × độ sâu\n` + '='.repeat(110));
  const groups = {};
  for (const x of D) {
    const d = x.sentences.length - 1, b = d === 0 ? '0' : d === 1 ? '1' : '≥2';
    for (const k of [`${NAME[x.label]}|tất cả`, `${NAME[x.label]}|sâu ${b}`]) (groups[k] = groups[k] || []).push(x);
  }
  const cols = ['Favor|tất cả', 'Against|tất cả', 'Neutral|tất cả', 'Favor|sâu 1', 'Neutral|sâu 1', 'Favor|sâu ≥2', 'Against|sâu ≥2', 'Neutral|sâu ≥2'];
  console.log('  ' + 'đặc trưng'.padEnd(64) + cols.map(c => c.replace('|', ' ').padStart(13)).join(''));
  for (const [name, fn] of Object.entries(FEATS)) {
    console.log('  ' + name.padEnd(64) + cols.map(c => { const g = groups[c] || []; return (pct(g.filter(x => fn(x.sentences.at(-1), x.target)).length, g.length) + '%').padStart(13); }).join(''));
  }
  console.log('  ' + 'độ dài trung vị (ký tự)'.padEnd(64) + cols.map(c => { const g = (groups[c] || []).map(x => [...x.sentences.at(-1)].length).sort((a, b) => a - b); return String(g[Math.floor(g.length / 2)]).padStart(13); }).join(''));
  console.log('  ' + 'số mẫu'.padEnd(64) + cols.map(c => String((groups[c] || []).length).padStart(13)).join(''));

  // S2: ở độ sâu ≥2, bài KHÔNG nhắc chủ đề: có lập trường hay trung lập? + bài cha
  const deep = D.filter(x => x.sentences.length >= 3);
  const lab = new Map(D.map(x => [x.target + '\u0001' + x.sentences.join('\u0002'), x.label]));
  const par = x => lab.get(x.target + '\u0001' + x.sentences.slice(0, -1).join('\u0002'));
  const tab = (title, sel) => {
    const g = deep.filter(sel);
    const by = c => g.filter(x => x.label === c).length;
    console.log(`  ${title.padEnd(70)} n=${String(g.length).padStart(5)} | Favor ${pct(by(0), g.length)}% Against ${pct(by(1), g.length)}% Neutral ${pct(by(2), g.length)}%`);
  };
  console.log(`\n  KIỂM TRA S2 (độ sâu ≥2, ${deep.length} mẫu): nhãn theo "có nhắc chủ đề" × "bài cha có lập trường"`);
  tab('nhắc chủ đề', x => mentions(x.sentences.at(-1), x.target));
  tab('KHÔNG nhắc chủ đề', x => !mentions(x.sentences.at(-1), x.target));
  tab('KHÔNG nhắc chủ đề, cha có lập trường (F/A)', x => !mentions(x.sentences.at(-1), x.target) && par(x) !== undefined && par(x) !== 2);
  tab('KHÔNG nhắc chủ đề, cha trung lập', x => !mentions(x.sentences.at(-1), x.target) && par(x) === 2);
  tab('KHÔNG nhắc chủ đề, cha F/A, có đồng tình/phản bác ngắn', x => !mentions(x.sentences.at(-1), x.target) && par(x) !== undefined && par(x) !== 2 && (FEATS[Object.keys(FEATS)[3]](x.sentences.at(-1)) || FEATS[Object.keys(FEATS)[4]](x.sentences.at(-1))));
  tab('KHÔNG nhắc chủ đề, cha F/A, có cười/đùa', x => !mentions(x.sentences.at(-1), x.target) && par(x) !== undefined && par(x) !== 2 && FEATS[Object.keys(FEATS)[6]](x.sentences.at(-1)));
  tab('nhắc chủ đề, cha trung lập', x => mentions(x.sentences.at(-1), x.target) && par(x) === 2);
  // con có lập trường sau cha có lập trường: cùng chiều hay khác chiều với cha?
  const fa = deep.filter(x => x.label !== 2 && par(x) !== undefined && par(x) !== 2 && !mentions(x.sentences.at(-1), x.target));
  console.log(`  (bài KHÔNG nhắc chủ đề, có lập trường, cha F/A: cùng chiều cha ${pct(fa.filter(x => x.label === par(x)).length, fa.length)}%)`);

  if (sp === 'train') {
    let seed = 11; const r = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
    const show = (title, sel, n = 8) => {
      const g = deep.filter(sel); console.log(`\n  VÍ DỤ — ${title} (${g.length} mẫu):`);
      for (let i = 0; i < n; i++) { const x = g[Math.floor(r() * g.length)]; console.log(`    [${NAME[x.label]}] target: ${x.target} | cha: ${x.sentences.at(-2).slice(0, 60)}\n        -> ${x.sentences.at(-1).slice(0, 120)}`); }
    };
    show('độ sâu ≥2, TRUNG LẬP, cha có lập trường', x => x.label === 2 && par(x) !== undefined && par(x) !== 2);
    show('độ sâu ≥2, CÓ lập trường, KHÔNG nhắc chủ đề', x => x.label !== 2 && !mentions(x.sentences.at(-1), x.target));
    show('độ sâu ≥2, TRUNG LẬP, CÓ nhắc chủ đề', x => x.label === 2 && mentions(x.sentences.at(-1), x.target));
  }
}
