from pathlib import Path
from tkinter import Tk, filedialog, messagebox
import json

root=Tk()
root.withdraw()
use_pt=messagebox.askyesnocancel("GreenCircuit","使用已导出的 OASR .pt 权重吗？\n是：选择可信的 .pt 文件。\n否：选择标准 GPT-2 small 权重目录。")
if use_pt is None:
    raise SystemExit()
selected=(filedialog.askopenfilename(filetypes=[("OASR weights","*.pt")])
          if use_pt else filedialog.askdirectory(title="选择 GPT-2 small 目录"))
if selected:
    path=Path(selected)
    try:
        if not use_pt:
            cfg=json.loads((path/"config.json").read_text(encoding="utf-8-sig"))
            if [cfg.get(k) for k in ["n_layer","n_head","n_embd","vocab_size"]]!=[12,12,768,50257]:
                raise ValueError("需要 GPT-2 small 配置。")
            if not any((path/f).is_file() for f in ("model.safetensors","model.safetensors.index.json","pytorch_model.bin")):
                raise ValueError("未找到模型权重。")
        elif not path.is_file() or path.suffix.lower()!=".pt":
            raise ValueError("请选择 .pt 文件。")
        Path(__file__).with_name("model-dir.txt").write_text(str(path.resolve()),encoding="utf-8")
        messagebox.showinfo("GreenCircuit","已保存选择。首次使用请运行 setup.bat，已安装时重启 start.bat。")
    except Exception as exc:
        messagebox.showerror("未保存",str(exc))
