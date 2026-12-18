import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
z=np.load("results/viz_learning.npz")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":12.5,"axes.titleweight":"bold","axes.titlelocation":"left"})
ST=[("init","Chưa train","#9aa4ae"),("10k","10k bước","#8ccbe0"),("30k","30k bước (CoDeS)","#1585a5"),("ms","+ 5k multi-step","#c55a11")]
fig,ax=plt.subplots(2,2,figsize=(14,10.2))
a=ax[0,0]; a.plot([0,1],[0,0],color="#1f2a33",lw=3); a.plot([0,1],[0,0],"o",color="#1f2a33",ms=9)
a.annotate("$x_k$",(0,0),(0,-.065),ha="center"); a.annotate("$x_{k+1}$ (đích)",(1,0),(1,-.065),ha="center")
for n,l,c in ST:
    p=z["path_"+n].mean((0,3)); a.plot(p[:,0],p[:,1],color=c,lw=2.4,label=l,ls="--" if n=="ms" else "-"); a.plot(*p[-1],"o",color=c,ms=8)
a.set(xlim=(-.05,1.1),ylim=(-.1,.5),xlabel="Đi được bao nhiêu phần quãng đường về phía $x_{k+1}$",ylabel="Lệch khỏi đường thẳng (so với độ dài đoạn)",title="1. Đi trong một block bằng 32 bước rất nhỏ"); a.legend(frameon=False,loc="upper right",bbox_to_anchor=(1.02,1.0))
a=ax[0,1]; u=np.arange(16)/16
for n,l,c in ST: a.plot(u,z["nerr_"+n].mean((0,2)),color=c,lw=2.4,label=l,ls="--" if n=="ms" else "-",marker="o",ms=4)
a.axhline(0,color="#1f2a33",lw=2); a.text(.98,.03,"hoàn hảo = 0",ha="right")
a.set(xlabel="u: vị trí giữa block k (u = 0) và block k+1 (u = 1)",ylabel="Sai số của hướng đi (so với độ dài d)",title="2. Hướng đi sai bao nhiêu tại từng vị trí",ylim=(-.05,1.45)); a.legend(frameon=False,loc="upper left")
a=ax[1,0]; v=z["full_vit"]
a.plot(v[:,0],v[:,1],"-o",color="#1f2a33",lw=2.5,ms=8,label="ViT gốc (13 trạng thái)",zorder=3)
for n,l,c in ST:
    if n=="10k": continue
    q=z["full_"+n]; a.plot(q[:,0],q[:,1],color=c,lw=2,label=l,ls="--" if n=="ms" else "-"); a.plot(q[::4,0],q[::4,1],"o",color=c,ms=4.5)
a.annotate("$x_0$",v[0],xytext=(-6,12),textcoords="offset points"); a.annotate("$x_{12}$",v[-1],xytext=(8,4),textcoords="offset points")
a.set(xlabel="Thành phần chính 1",ylabel="Thành phần chính 2",title="3. Cả đường đi của một ảnh, chạy 48 bước Euler"); a.legend(frameon=False)
a=ax[1,1]; k=np.arange(1,13)
for n,l,c in ST: a.plot(k,z["roll48_"+n].mean(1),color=c,lw=2.4,label=l,ls="--" if n=="ms" else "-",marker="o",ms=5)
a.plot(k,z["roll12_30k"].mean(1),color="#1585a5",lw=1.6,ls=":",label="CoDeS 30k khi chạy 12 bước")
a.set(xticks=k,ylim=(0,1.45),xlabel="Mốc so sánh $x_i$ (i = 1 … 12)",ylabel="Lệch khỏi trạng thái của ViT (độ lệch chuẩn)",title="4. Chạy 48 bước: lệch khỏi ViT bao xa"); a.legend(frameon=False,fontsize=10,loc="upper left",ncol=2)
for a in ax.flat: a.grid(color="#e6eaee",lw=.8); a.set_axisbelow(True)
fig.text(.01,.005,"Đo trên 64 ảnh test ImageNet, trung bình 12 block (hình 1, 2) hoặc theo mốc (hình 4). Hình 3: một ảnh, hai trục chứa 97.6% phương sai của 13 trạng thái ViT.",fontsize=10,color="#4a5568")
fig.tight_layout(rect=(0,.025,1,1),h_pad=2.5,w_pad=2.5); fig.savefig("results/viz_learning.png",dpi=130)
for n,_,_ in ST: print(n, z["path_"+n][:,-1].mean((0,2)).round(2), z["full_"+n][-1])
print(v[-1])
