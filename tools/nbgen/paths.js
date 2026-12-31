// Đường dẫn notebook theo cấu trúc thư mục (xem README.md ở gốc repo).
// Mọi script make_*.js gọi NB('<tên notebook>.ipynb') thay vì nối trực tiếp với gốc repo.
const path = require('path');
const ROOT = path.resolve(__dirname, '..', '..');
const RULES = [
  [/^m2-/, '10_m2'],
  [/^m1-/, '11_m1'],
  [/^m4-/, '12_m4'],
  [/^bt-/, '13_bac_thang'],
  [/^g2-/, '14_giai_phap_2'],
  [/^v2-/, '15_giai_phap_2_vong2'],
  [/^g4-/, '16_cau_lam_chu_de'],
  [/^g7-/, '17_dinh_huong'],
  [/^scd-/, '04_scd'],
  [/^lrkf-ablation-/, '05_ablation'],
  [/^(cod|tpn)-/, '03_cod_tpn'],
  [/^stsp/, '02_stsp'],
  [/^(relational-knowledge-fusion|rkf-|lrkf-|spark-)/, '01_lrkf'],
  [/^(sitpcl|bertweet|stbase)/, '00_baselines'],
];
function NB(f) {
  for (const [re, d] of RULES) if (re.test(f)) return path.join(ROOT, 'notebooks', d, f);
  throw new Error('Chưa có thư mục cho notebook ' + f + ' — thêm luật vào tools/nbgen/paths.js');
}
module.exports = { ROOT, NB };
