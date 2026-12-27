"""Render the run A comparison using the audited table, with no plotting dependencies."""
import csv
from pathlib import Path

def render():
    folder = Path(__file__).resolve().parents[1]/"results"
    with (folder/"metrics.csv").open(encoding="utf-8-sig") as f:
        data = {(r["model"], r["batch"]):r for r in csv.DictReader(f) if r["run"]=="A"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 510" width="1060" height="510">',
           '<rect width="1060" height="510" fill="#f6f9f8"/>',
           '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif" fill="#173b39">']
    def label(x,y,t,size=16,bold=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{t}</text>')
    label(26,40,"共享子图在三种批量下的推理开销",25,700)
    label(26,72,"A 轮  /  GPT-2 small  ·  双 token IOI  ·  RTX 4080 SUPER  ·  FP32  ·  数值越低越好")
    models=[("full","完整模型","#486685"),("masked","直接掩码","#d59148"),("routed","路由子图","#087968")]
    for i,(k,title,color) in enumerate(models):
        x=26+155*i
        svg.append(f'<rect x="{x}" y="95" width="16" height="16" rx="3" fill="{color}"/>')
        label(x+23,109,title)
    for x,key,caption,fmt in [(26,"ms","两步延迟中位数（毫秒 / 批）",".2f"),(548,"joules","单题板卡能耗（焦耳 / 题）",".4f")]:
        label(x,152,caption,19,600)
        peak=max(float(data[k,b][key]) for k,_,_ in models for b in ["1","8","32"])
        for i,b in enumerate(["1","8","32"]):
            y=175+i*100
            label(x,y+40,"B = "+b)
            for j,(k,title,color) in enumerate(models):
                value=float(data[k,b][key])
                width=340*value/peak
                svg.append(f'<rect x="{x+67}" y="{y+j*26}" width="{width}" height="17" rx="3" fill="{color}"/>')
                label(x+75+width,y+j*26+14,format(value,fmt),15)
    label(26,491,"B 表示批量大小。两种子图执行方式使用同一张掩码，256 题预测全部一致。",15)
    (folder/"comparison.svg").write_text("\n".join(svg+["</g></svg>"]),encoding="utf-8")

if __name__=="__main__":
    render()
