"""타이타닉 6단계 EDA: 품질 진단, 정제·파생변수, 가설 검증 집계와 차트 저장

실행 (저장소 최상위 폴더에서):  python src/eda.py
차트: data/eda_charts/*.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "titanic_train.csv"
OUT = DATA.parent / "eda_charts"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120})
C_SURV, C_DIED, C_MAIN, C_MUTED = "#2f7ed8", "#d9534f", "#2f7ed8", "#b0b7c3"


def sec(t):
    print(f"\n===== {t} =====")


def chi(table):
    c, p, dof, _ = stats.chi2_contingency(table, correction=False)
    v = np.sqrt(c / (table.values.sum() * (min(table.shape) - 1)))
    return c, p, v


def rate_bar(ax, s, n, title, color=C_MAIN):
    bars = ax.bar(s.index.astype(str), s.values * 100, color=color)
    for b, r, k in zip(bars, s.values, n.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{r:.1%}\n(n={k})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 110); ax.set_ylabel("생존율 (%)"); ax.set_title(title)
    ax.axhline(df.Survived.mean() * 100, ls="--", c="gray", lw=1)
    ax.text(0.99, 0.98, f"점선: 전체 생존율 {df.Survived.mean():.1%}", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="gray")


df = pd.read_csv(DATA)

# ---------- 2. 구조 ----------
sec("구조")
print(df.shape); print(df.dtypes.to_string())
print("PassengerId 고유:", df.PassengerId.is_unique)
print("Ticket 고유 수:", df.Ticket.nunique(), " Cabin 고유 수:", df.Cabin.nunique())

# ---------- 3. 품질 ----------
sec("품질")
miss = df.isna().sum(); print((miss[miss > 0]).to_string()); print((miss[miss > 0] / len(df)).round(3).to_string())
print("완전 중복 행:", df.duplicated().sum(), " PassengerId 제외 중복:", df.drop(columns="PassengerId").duplicated().sum())
print("Age 범위:", df.Age.min(), "~", df.Age.max(), " 소수 나이(<1 또는 .5):", ((df.Age % 1) != 0).sum())
q1, q3 = df.Fare.quantile([.25, .75]); hi = q3 + 1.5 * (q3 - q1)
print(f"Fare IQR 상한 {hi:.1f} 초과: {(df.Fare > hi).sum()}건, Fare=0: {(df.Fare == 0).sum()}건, 최대 {df.Fare.max()}")
print("Fare=0 등급 분포:", df[df.Fare == 0].Pclass.value_counts().to_dict(), " 생존:", df[df.Fare == 0].Survived.sum())
print("SibSp 최대:", df.SibSp.max(), " Parch 최대:", df.Parch.max())
print("나이 결측 여부별 생존율:", df.groupby(df.Age.isna()).Survived.mean().round(3).to_dict())
print("나이 결측 등급 분포:", df[df.Age.isna()].Pclass.value_counts().to_dict())

fig, ax = plt.subplots(figsize=(7, 3.2))
m = (miss / len(df) * 100).sort_values()
ax.barh(m.index, m.values, color=[C_DIED if v > 0 else C_MUTED for v in m.values])
for i, v in enumerate(m.values):
    if v > 0: ax.text(v + 1, i, f"{v:.1f}% ({int(miss[m.index[i]])}건)", va="center", fontsize=9)
ax.set_xlim(0, 100); ax.set_xlabel("결측 비율 (%)"); ax.set_title("열별 결측치")
fig.tight_layout(); fig.savefig(OUT / "q_missing.png"); plt.close(fig)

# ---------- 4. 정제·파생 ----------
sec("정제·파생")
d = df.copy()
d["Title"] = d.Name.str.extract(r",\s*([^.]+)\.")[0].str.strip().replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
d.loc[~d.Title.isin(["Mr", "Miss", "Mrs", "Master"]), "Title"] = "Rare"
d["AgeMissing"] = d.Age.isna()
d["AgeFilled"] = d.Age.fillna(d.groupby(["Title", "Pclass"]).Age.transform("median"))
d["Embarked"] = d.Embarked.fillna("S")
d["Sex_kr"] = d.Sex.map({"female": "여성", "male": "남성"})
d["FamilySize"] = d.SibSp + d.Parch + 1
d["FamilyCat"] = pd.cut(d.FamilySize, [0, 1, 4, 11], labels=["혼자(1)", "소가족(2~4)", "대가족(5+)"])
d["AgeGroup"] = pd.cut(d.Age, [0, 12, 18, 30, 45, 60, 80], labels=["0~12", "13~18", "19~30", "31~45", "46~60", "61~80"])
d["HasCabin"] = d.Cabin.notna()
d["Deck"] = d.Cabin.str[0].fillna("미기록")
d["TicketGroup"] = d.groupby("Ticket").Ticket.transform("size")
d["FareFree"] = d.Fare == 0
print(d[["Title", "FamilySize", "FamilyCat", "AgeGroup", "HasCabin", "Deck", "TicketGroup"]].head(3).to_string())
print("분석 데이터:", d.shape)

# ---------- 5. 검증 ----------
sec("H1 성별")
t = pd.crosstab(d.Sex_kr, d.Survived); c, p, v = chi(t)
g = d.groupby("Sex_kr").Survived.agg(["mean", "size"]).loc[["여성", "남성"]]
print(g.round(3).to_string(), f"\nchi2={c:.1f} p={p:.1e} V={v:.3f}")
fig, ax = plt.subplots(figsize=(5, 4)); rate_bar(ax, g["mean"], g["size"], "H1. 성별 생존율")
fig.tight_layout(); fig.savefig(OUT / "h1_sex.png"); plt.close(fig)

sec("H2 객실 등급 (성별 통제)")
t = pd.crosstab(d.Pclass, d.Survived); c, p, v = chi(t)
print(d.groupby("Pclass").Survived.agg(["mean", "size"]).round(3).to_string(), f"\nchi2={c:.1f} p={p:.1e} V={v:.3f}")
sc = d.pivot_table(index="Pclass", columns="Sex_kr", values="Survived", aggfunc=["mean", "size"])
print(sc.round(3).to_string())
for s in ["여성", "남성"]:
    tt = pd.crosstab(d[d.Sex_kr == s].Pclass, d[d.Sex_kr == s].Survived); cc, pp, vv = chi(tt)
    print(f"  {s} 내 등급 chi2={cc:.1f} p={pp:.1e}")
fig, ax = plt.subplots(figsize=(6.5, 4)); w = 0.38; x = np.arange(3)
for i, (s, col) in enumerate([("여성", C_SURV), ("남성", C_MUTED)]):
    r = sc["mean"][s]; n = sc["size"][s]
    bars = ax.bar(x + (i - .5) * w, r * 100, w, label=s, color=col)
    for b, rr, nn in zip(bars, r, n): ax.text(b.get_x() + w / 2, b.get_height() + 1, f"{rr:.0%}\nn={nn}", ha="center", fontsize=8)
ax.set_xticks(x, ["1등급", "2등급", "3등급"]); ax.set_ylim(0, 112); ax.set_ylabel("생존율 (%)"); ax.legend(frameon=False)
ax.set_title("H2. 객실 등급별 생존율 (성별로 나눠 봄)")
fig.tight_layout(); fig.savefig(OUT / "h2_class_by_sex.png"); plt.close(fig)

sec("H3 나이 (어린이 우선)")
a = d.dropna(subset=["Age"])
ag = a.groupby("AgeGroup", observed=True).Survived.agg(["mean", "size"]); print(ag.round(3).to_string())
ch = a.assign(Child=a.Age <= 12)
cs = ch.pivot_table(index="Child", columns="Sex_kr", values="Survived", aggfunc=["mean", "size"]); print(cs.round(3).to_string())
t = pd.crosstab(ch.Child, ch.Survived); c, p, v = chi(t); print(f"어린이 vs 그 외 chi2={c:.1f} p={p:.1e} V={v:.3f}")
mb = ch[ch.Sex == "male"]; t = pd.crosstab(mb.Child, mb.Survived); c2, p2, v2 = chi(t); print(f"남성 중 어린이 vs 성인 chi2={c2:.1f} p={p2:.1e}")
print("Master 생존율:", d[d.Title == "Master"].Survived.agg(["mean", "size"]).round(3).to_dict())
print("나이 Mann-Whitney:", stats.mannwhitneyu(a[a.Survived == 1].Age, a[a.Survived == 0].Age).pvalue)
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
bins = np.arange(0, 85, 5)
axs[0].hist([a[a.Survived == 0].Age, a[a.Survived == 1].Age], bins=bins, stacked=True, color=[C_DIED, C_SURV], label=["사망", "생존"])
axs[0].set_xlabel("나이"); axs[0].set_ylabel("인원"); axs[0].legend(frameon=False); axs[0].set_title("나이 분포 (나이 기록 714명)")
rate_bar(axs[1], ag["mean"], ag["size"], "나이대별 생존율")
axs[1].set_xlabel("나이대")
fig.suptitle("H3. 어린이 우선 여부"); fig.tight_layout(); fig.savefig(OUT / "h3_age.png"); plt.close(fig)

sec("H4 가족 규모")
fg = d.groupby("FamilyCat", observed=True).Survived.agg(["mean", "size"]); print(fg.round(3).to_string())
t = pd.crosstab(d.FamilyCat, d.Survived); c, p, v = chi(t); print(f"chi2={c:.1f} p={p:.1e} V={v:.3f}")
print(d.groupby("FamilySize").Survived.agg(["mean", "size"]).round(3).T.to_string())
fs = d.pivot_table(index="FamilyCat", columns="Sex_kr", values="Survived", aggfunc=["mean", "size"], observed=True); print(fs.round(3).to_string())
print("대가족 등급 분포:", d[d.FamilySize >= 5].Pclass.value_counts().to_dict())
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
rate_bar(axs[0], fg["mean"], fg["size"], "가족 규모 그룹별 생존율")
fz = d.groupby("FamilySize").Survived.agg(["mean", "size"])
axs[1].plot(fz.index, fz["mean"] * 100, marker="o", color=C_MAIN)
for k, r in fz.iterrows(): axs[1].annotate(f"n={int(r['size'])}", (k, r["mean"] * 100), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
axs[1].set_xlabel("가족 수 (본인 포함)"); axs[1].set_ylabel("생존율 (%)"); axs[1].set_ylim(-5, 100); axs[1].set_title("가족 수별 생존율")
fig.suptitle("H4. 가족 규모와 생존"); fig.tight_layout(); fig.savefig(OUT / "h4_family.png"); plt.close(fig)

sec("H5 승선항")
eg = d.groupby("Embarked").Survived.agg(["mean", "size"]).loc[["C", "Q", "S"]]; print(eg.round(3).to_string())
t = pd.crosstab(d.Embarked, d.Survived); c, p, v = chi(t); print(f"chi2={c:.1f} p={p:.1e} V={v:.3f}")
comp = pd.crosstab(d.Embarked, d.Pclass, normalize="index").loc[["C", "Q", "S"]]; print(comp.round(3).to_string())
print("여성 비율:", d.groupby("Embarked").Sex.apply(lambda s: (s == "female").mean()).round(3).to_dict())
ec = d.pivot_table(index="Pclass", columns="Embarked", values="Survived", aggfunc=["mean", "size"]); print(ec.round(3).to_string())
ecs = d.groupby(["Sex_kr", "Pclass", "Embarked"]).Survived.agg(["mean", "size"]).unstack("Embarked")
print("성별×등급×승선항:\n", ecs.round(2).to_string())
# 등급·성별 구성을 같게 맞췄을 때의 기대 생존율 (직접 표준화)
base = d.groupby(["Sex", "Pclass"]).Survived.mean()
exp = d.assign(E=d.set_index(["Sex", "Pclass"]).index.map(base)).groupby("Embarked").E.mean()
print("등급·성별 구성만으로 기대되는 생존율:", exp.round(3).to_dict())
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
rate_bar(axs[0], eg["mean"], eg["size"], "승선항별 생존율")
axs[0].set_xticks(range(3), ["셰르부르(C)", "퀸스타운(Q)", "사우샘프턴(S)"])
bottom = np.zeros(3)
for cl, col in zip([1, 2, 3], ["#1f4e79", "#5b9bd5", "#c9d6e8"]):
    axs[1].bar(["셰르부르(C)", "퀸스타운(Q)", "사우샘프턴(S)"], comp[cl] * 100, bottom=bottom, color=col, edgecolor="#7f8c9d", linewidth=0.5, label=f"{cl}등급")
    for i, vv in enumerate(comp[cl]):
        if vv > .06: axs[1].text(i, bottom[i] + vv * 50, f"{vv:.0%}", ha="center", va="center", fontsize=9, color="white" if cl == 1 else "black")
    bottom += comp[cl].values * 100
axs[1].set_ylabel("승객 구성 (%)"); axs[1].legend(frameon=False, loc="upper right", fontsize=8); axs[1].set_title("승선항별 객실 등급 구성")
fig.suptitle("H5. 승선항과 생존 (등급 구성 차이)"); fig.tight_layout(); fig.savefig(OUT / "h5_embarked.png"); plt.close(fig)

sec("H6 같은 등급 안에서 운임")
for cl in [1, 2, 3]:
    s = d[d.Pclass == cl]
    rho, pr = stats.spearmanr(s.Fare, s.Survived)
    med = s.Fare.median()
    lo, hi_ = s[s.Fare <= med].Survived.mean(), s[s.Fare > med].Survived.mean()
    mw = stats.mannwhitneyu(s[s.Survived == 1].Fare, s[s.Survived == 0].Fare).pvalue
    print(f"{cl}등급 n={len(s)} 중앙값 {med:.1f} 하위절반 {lo:.3f} 상위절반 {hi_:.3f} spearman={rho:.3f} p={pr:.1e} MW p={mw:.1e}")
    print("   생존/사망 운임 중앙값:", s.groupby("Survived").Fare.median().round(1).to_dict())
# 3등급 운임은 티켓 공유 인원 합계 → 1인당 운임 확인
d["FarePP"] = d.Fare / d.TicketGroup
for cl in [1, 2, 3]:
    s = d[d.Pclass == cl]; rho, pr = stats.spearmanr(s.FarePP, s.Survived)
    print(f"  {cl}등급 1인당 운임 spearman={rho:.3f} p={pr:.1e}")
fig, ax = plt.subplots(figsize=(7, 4.2))
pos, data, cols = [], [], []
for i, cl in enumerate([1, 2, 3]):
    for j, (sv, col) in enumerate([(0, C_DIED), (1, C_SURV)]):
        pos.append(i * 3 + j); data.append(d[(d.Pclass == cl) & (d.Survived == sv)].Fare.clip(lower=1)); cols.append(col)
bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True, flierprops={"markersize": 3})
for patch, col in zip(bp["boxes"], cols): patch.set_facecolor(col); patch.set_alpha(.7)
ax.set_yscale("log"); ax.set_xticks([0.5, 3.5, 6.5], ["1등급", "2등급", "3등급"]); ax.set_ylabel("운임 (£, 로그 축)")
ax.legend([bp["boxes"][0], bp["boxes"][1]], ["사망", "생존"], frameon=False)
ax.set_title("H6. 같은 등급 안에서 생존자와 사망자의 운임")
fig.tight_layout(); fig.savefig(OUT / "h6_fare_within_class.png"); plt.close(fig)

# ---------- 추가 발견 ----------
sec("추가: 호칭")
print(d.groupby("Title").Survived.agg(["mean", "size"]).round(3).sort_values("size", ascending=False).to_string())
sec("추가: 갑판 (객실 기록자)")
dk = d.groupby("Deck").Survived.agg(["mean", "size"]); print(dk.round(3).to_string())
print("객실 기록 등급 분포:", d[d.HasCabin].Pclass.value_counts().to_dict())
print("등급별 객실 기록 유무 생존율:\n", d.pivot_table(index="Pclass", columns="HasCabin", values="Survived", aggfunc=["mean", "size"]).round(3).to_string())
sec("추가: 티켓 공유 인원")
tg = d.assign(TG=pd.cut(d.TicketGroup, [0, 1, 4, 11], labels=["단독", "2~4명", "5명+"])).groupby("TG", observed=True).Survived.agg(["mean", "size"])
print(tg.round(3).to_string())
print("Ticket 그룹 vs 가족 수 불일치(혼자인데 공유):", ((d.FamilySize == 1) & (d.TicketGroup > 1)).sum())
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
tt = d.groupby("Title").Survived.agg(["mean", "size"]).loc[["Mr", "Master", "Miss", "Mrs", "Rare"]]
rate_bar(axs[0], tt["mean"], tt["size"], "호칭별 생존율")
dk2 = dk[dk["size"] >= 10].sort_values("mean")
rate_bar(axs[1], dk2["mean"], dk2["size"], "갑판별 생존율 (10명 이상)", color=[C_MUTED if k == "미기록" else C_MAIN for k in dk2.index])
fig.suptitle("추가 발견: 호칭과 갑판"); fig.tight_layout(); fig.savefig(OUT / "x_title_deck.png"); plt.close(fig)

print("\n저장된 차트:", sorted(p.name for p in OUT.glob("*.png")))
