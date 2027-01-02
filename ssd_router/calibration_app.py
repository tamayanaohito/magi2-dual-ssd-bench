"""Desktop front end for calibrate.py. Run with desktop Python and Tk."""
import json
import locale
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent


def main():
    root = tk.Tk()
    ja = (locale.getlocale()[0] or "").lower().startswith(("ja", "japanese"))
    def tr(en, jp):
        return jp if ja else en
    root.title("MAGI-2   /   SSD calibration")
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    ttk.Label(frame, text=tr("Measure both drives", "2台のSSDを測定"), font=("TkDefaultFont", 15, "bold")).grid(row=0,column=0,columnspan=3,sticky="w")
    ttk.Label(frame, text=tr("Use a verified full mirror. Pause renders first. The originals stay unchanged.",
        "完全複製を用意し、動画生成を休止して測定します。原本の変更はありません。")).grid(row=1,column=0,columnspan=3,sticky="w",pady=(6,18))
    fields = [tk.StringVar(value=sys.executable if i==0 else "") for i in range(5)]
    labels = [tr("Engine Python","エンジンのPython"),tr("Upstream checkout","上流コードのフォルダー"),
              tr("Original shards","重みのフォルダー"),tr("Full mirror","完全複製のフォルダー"),tr("Save profile","設定の保存先")]
    def browse(i):
        if i == 4:
            selected = filedialog.asksaveasfilename(defaultextension=".json", initialfile="ssd-profile.json")
        elif i == 0:
            selected = filedialog.askopenfilename(title=labels[i])
        else:
            selected = filedialog.askdirectory(title=labels[i])
        if selected:
            fields[i].set(selected)
    for i, label in enumerate(labels):
        ttk.Label(frame,text=label).grid(row=i+2,column=0,sticky="w",padx=(0,12))
        ttk.Entry(frame,textvariable=fields[i],width=56).grid(row=i+2,column=1,sticky="ew",pady=4)
        ttk.Button(frame,text=tr("Browse","選択"),command=lambda i=i:browse(i)).grid(row=i+2,column=2,padx=(8,0))
    log = tk.Text(frame,width=80,height=13,wrap="word",state="disabled")
    log.grid(row=8,column=0,columnspan=3,sticky="nsew")
    frame.rowconfigure(8,weight=1)
    messages = queue.Queue()
    def worker(args):
        python, up, source, target, out = args
        try:
            with subprocess.Popen([python,"-B","-u","-X","utf8",str(HERE/"calibrate.py"),source,target,up,out],
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8",errors="replace",
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)) as proc:
                for line in proc.stdout:
                    messages.put(line)
                if proc.wait():
                    raise RuntimeError(tr("Calibration failed","測定に失敗しました"))
            cfg = json.loads(Path(out).read_text(encoding="utf8"))
            text = tr("Native only","原本のみ") if not cfg["workers"] else tr("Adaptive","自動配分")+f'  {cfg["workers"]} workers  /  {cfg["deadline_ms"]} ms'
            if cfg["status"]=="inconclusive":
                text = tr("Device reads unconfirmed. Native fallback saved. Retest later.",
                          "SSDの実読量を確認できず、暫定で原本のみを保存しました。時間を置いて再測定してください。")
            messages.put("\n"+text+"\n"+tr("Use before -- in dual_ssd.py run", "dual_ssd.py run の -- の前に追加")+f'\n--profile "{out}"\n')
        except Exception as exc:
            messages.put(str(exc)+"\n")
        finally:
            messages.put(None)
    def pump():
        while not messages.empty():
            line = messages.get()
            if line is None:
                button.config(state="normal")
                return
            log.config(state="normal")
            log.insert("end",line)
            log.see("end")
            log.config(state="disabled")
        root.after(100,pump)
    def start():
        args = [x.get().strip() for x in fields]
        if not all(args) or Path(args[-1]).exists():
            messagebox.showerror("MAGI-2",tr("Fill all fields and choose a new output file.","全項目を入力し、新しい設定ファイル名を指定してください。"))
            return
        button.config(state="disabled")
        threading.Thread(target=worker,args=(args,),daemon=True).start()
        pump()
    button = ttk.Button(frame,text=tr("Measure and save","測定して設定を保存"),command=start)
    button.grid(row=7,column=0,columnspan=3,sticky="w",pady=12)
    root.protocol("WM_DELETE_WINDOW",lambda: root.destroy() if str(button["state"])=="normal" else root.bell())
    root.mainloop()


if __name__=="__main__":
    main()
