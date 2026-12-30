# Nếu coi mỗi CÂU trong cây là một "chủ đề" thì có bao nhiêu cặp học được từ chính file train? Nhãn có tin được không? Chỉ train.
import sys,collections,itertools,numpy as np
sys.argv=sys.argv[:1]; sys.path.insert(0,'tools'); import bt_local as L
for ds in ('zscsd','stance'):
    ex=L.Split(ds,'train').ex; by=collections.defaultdict(list); [by[e['target']].append(e) for e in ex]
    st={t:[e for e in v if e['y']<2] for t,v in by.items()}; key={(e['target'],e['sents']):e for e in ex}
    pc=[(key[(e['target'],e['sents'][:-1])],e) for e in ex if len(e['sents'])>1 and (e['target'],e['sents'][:-1]) in key]; pc2=[(a,b) for a,b in pc if a['y']<2 and b['y']<2]
    sib=sum(len(v)*(len(v)-1)//2 for v in st.values()); same=np.mean([a['y']==b['y'] for v in st.values() for a,b in itertools.combinations(v,2)])
    anc=[(key[(e['target'],e['sents'][:k])],e) for e in ex if e['y']<2 for k in range(1,len(e['sents'])) if (e['target'],e['sents'][:k]) in key]; anc=[(a,b) for a,b in anc if a['y']<2]
    print(f"{ds}: {len(by)} chủ đề độc lập, {len(ex)} bài | câu có lập trường khác nhau dùng làm 'chủ đề': {len({(e['target'],e['sents'][-1]) for v in st.values() for e in v})}")
    print(f"   cặp cha-con {len(pc2)} (cùng phe {100*np.mean([a['y']==b['y'] for a,b in pc2]):.0f}%), cặp tổ tiên-con {len(anc)} (cùng phe {100*np.mean([a['y']==b['y'] for a,b in anc]):.0f}%), mọi cặp cùng cây {sib} (cùng phe {100*same:.0f}%)")
    n=[len(v) for v in st.values()]; print(f"   bài có lập trường mỗi chủ đề: 10/50/90 = {np.percentile(n,[10,50,90]).round(0)}; cặp cha-con kể cả trung lập: {len(pc)}")
