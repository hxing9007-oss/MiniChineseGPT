"""桌面组件：本机字体、矢量装饰、卡片与真实指标曲线，不使用网页。"""
import math
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

BG = '#F3F5F9'
WHITE = '#FFFFFF'
INK = '#17253C'
MUTED = '#728099'
BORDER = '#E5EAF2'
BLUE = '#3267E3'
PALE = '#EDF3FF'
GREEN = '#25846A'
RED = '#C54C5C'
FONT = 'Microsoft YaHei UI'


def prepare_tk():
    """优先使用与当前 Python 的 Tcl/Tk 动态库配套的脚本。"""
    if os.name == 'nt':
        # 部分 IDE/任务启动器会裁剪进程环境，Windows DLL 仍需正确的系统目录。
        windows = Path(os.environ.get('COMSPEC',r'C:\Windows\System32\cmd.exe')).parent.parent
        if (windows/'System32').is_dir():
            os.environ.setdefault('SystemRoot',str(windows))
            os.environ.setdefault('WINDIR',str(windows))
    # Python 补丁版本升级后，旧虚拟环境里的脚本可能仍要求旧版 Tcl。
    for runtime in (Path(sys.base_prefix) / 'tcl', Path(sys.prefix) / 'tk-runtime'):
        tcl = runtime / f'tcl{tk.TclVersion}'
        tk_dir = runtime / f'tk{tk.TkVersion}'
        if (tcl / 'init.tcl').is_file() and (tk_dir / 'tk.tcl').is_file():
            os.environ['TCL_LIBRARY'] = tcl.as_posix()
            os.environ['TK_LIBRARY'] = tk_dir.as_posix()
            break


def label(parent, text='', size=10, color=INK, bold=False, bg=None, **options):
    options.setdefault('anchor','w')
    return tk.Label(parent, text=text, font=(FONT, size, 'bold' if bold else 'normal'),
                    bg=bg or parent.cget('bg'), fg=color, **options)


def round_rect(canvas, x1, y1, x2, y2, radius=12, **options):
    return canvas.create_polygon(x1+radius,y1,x2-radius,y1,x2,y1,x2,y1+radius,
        x2,y2-radius,x2,y2,x2-radius,y2,x1+radius,y2,x1,y2,x1,y2-radius,
        x1,y1+radius,x1,y1, smooth=True, splinesteps=16, **options)


class Button(tk.Canvas):
    """可用鼠标、Tab、空格和 Enter 操作的圆角按钮。"""
    def __init__(self, parent, text, command, kind='primary', width=150, height=40):
        super().__init__(parent, width=width, height=height, bg=parent.cget('bg'),
                         highlightthickness=0, bd=0, cursor='hand2', takefocus=1)
        self.text, self.command, self.kind = text, command, kind
        self.enabled, self.hovered = True, False
        self.bind('<Configure>', lambda _: self.draw())
        self.bind('<Enter>', lambda _: self.hover(True))
        self.bind('<Leave>', lambda _: self.hover(False))
        self.bind('<Button-1>', lambda _: self.invoke())
        self.bind('<Return>', lambda _: self.invoke())
        self.bind('<space>', lambda _: self.invoke())
        self.bind('<FocusIn>', lambda _: self.draw())
        self.bind('<FocusOut>', lambda _: self.draw())
        self.draw()

    def hover(self, value):
        self.hovered = value
        self.draw()

    def set_enabled(self, value):
        self.enabled = value
        self.configure(cursor='hand2' if value else 'arrow')
        self.draw()

    def invoke(self):
        if self.enabled:
            self.focus_set()
            return self.command()

    def draw(self):
        self.delete('all')
        width, height = max(self.winfo_width(), int(self.cget('width'))), int(self.cget('height'))
        colors = {'primary': (BLUE, '#2858C7', WHITE),
                  'secondary': (WHITE, PALE, INK), 'danger': ('#FFF0F2', '#FFE2E7', RED),
                  'nav': ('#142238', '#20334F', '#BAC7DB'),
                  'selected': ('#253E60', '#253E60', WHITE)}
        base, hover, text = colors[self.kind]
        fill = hover if self.hovered else base
        if not self.enabled:
            fill, text = '#E9EDF4', '#9AA5B7'
        edge = BLUE if self.focus_get() == self else (BORDER if self.kind == 'secondary' else fill)
        round_rect(self, 1, 1, width-1, height-1, 10, fill=fill, outline=edge, width=1)
        self.create_text(width/2, height/2, text=self.text, fill=text, font=(FONT, 10, 'bold'))


class Card(tk.Frame):
    def __init__(self, parent, title=None, subtitle=None, **options):
        super().__init__(parent, bg=WHITE, highlightthickness=1, highlightbackground=BORDER, **options)
        self.inner = tk.Frame(self, bg=WHITE)
        self.inner.pack(fill='both', expand=True, padx=20, pady=18)
        if title:
            label(self.inner, title, size=12, bold=True).pack(anchor='w', pady=(0, 5))
        if subtitle:
            label(self.inner, subtitle, size=9, color=MUTED, wraplength=800).pack(anchor='w', pady=(0, 12))


class Metric(Card):
    def __init__(self, parent, title, note='', color=INK):
        super().__init__(parent)
        label(self.inner, title, size=9, color=MUTED).pack(anchor='w')
        self.value = label(self.inner, '—', size=23, bold=True, color=color)
        self.value.pack(anchor='w', pady=(7, 4))
        self.note = label(self.inner, note, size=9, color=MUTED)
        self.note.pack(anchor='w')


class ScrollPage(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0)
        bar = ttk.Scrollbar(self, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)
        self.body = tk.Frame(self.canvas, bg=BG)
        self.window = self.canvas.create_window(0, 0, anchor='nw', window=self.body)
        self.body.bind('<Configure>', lambda _: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>', lambda e: self.canvas.itemconfigure(self.window, width=e.width))

    def wheel(self, event):
        self.canvas.yview_scroll(-int(event.delta/120), 'units')


def table(parent, columns, height=8):
    wrap = tk.Frame(parent, bg=WHITE)
    wrap.pack(fill='both', expand=True)
    tree = ttk.Treeview(wrap, columns=[c[0] for c in columns], show='headings', height=height,
                        selectmode='extended', style='Studio.Treeview')
    vertical = ttk.Scrollbar(wrap, orient='vertical', command=tree.yview)
    horizontal = ttk.Scrollbar(wrap, orient='horizontal', command=tree.xview)
    tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    tree.grid(row=0, column=0, sticky='nsew')
    vertical.grid(row=0, column=1, sticky='ns')
    horizontal.grid(row=1, column=0, sticky='ew')
    wrap.rowconfigure(0, weight=1)
    wrap.columnconfigure(0, weight=1)
    for key, title, width in columns:
        tree.heading(key, text=title)
        tree.column(key, width=width, minwidth=70, stretch=(key == columns[0][0]))
    tree.tag_configure('odd', background='#F8FAFD')
    return tree


def text_box(parent, height=9, dark=False):
    wrap = tk.Frame(parent, bg=parent.cget('bg'))
    wrap.pack(fill='both', expand=True)
    text = tk.Text(wrap, height=height, wrap='word', bd=0, relief='flat', padx=14, pady=12,
                   bg='#142238' if dark else '#F8FAFD', fg='#D8E3F5' if dark else INK,
                   insertbackground=INK, font=('Consolas' if dark else FONT, 10),
                   selectbackground='#CFE0FF', state='disabled')
    bar = ttk.Scrollbar(wrap, command=text.yview)
    text.configure(yscrollcommand=bar.set)
    bar.pack(side='right', fill='y')
    text.pack(side='left', fill='both', expand=True)
    return text


def set_text(widget, value, follow=False):
    widget.configure(state='normal')
    widget.delete('1.0', 'end')
    widget.insert('1.0', value)
    widget.configure(state='disabled')
    if follow:
        widget.see('end')


class LineChart(tk.Canvas):
    """Canvas 绘制实际日志点；无数据时显示空状态，不补造点。"""
    def __init__(self, parent, fields, height=220):
        super().__init__(parent, height=height, bg=WHITE, highlightthickness=0)
        self.fields, self.rows = fields, []
        self.bind('<Configure>', lambda _: self.draw())

    def update_rows(self, rows):
        self.rows = rows
        self.draw()

    def draw(self):
        self.delete('all')
        width, height = self.winfo_width(), int(self.cget('height'))
        if width < 100:
            return
        series = []
        for field, title, color in self.fields:
            points = []
            for row in self.rows:
                if row.get(field):
                    x, y = float(row['step']), float(row[field])
                    if math.isfinite(x) and math.isfinite(y):
                        points.append((x,y))
            series.append((title, color, points))
        all_points = [p for _,_,points in series for p in points]
        if not all_points:
            self.create_text(width/2,height/2,text='暂无真实指标 · 训练后自动显示',fill=MUTED,font=(FONT,10))
            return
        left, top, right, bottom = 66, 35, width-20, height-34
        xmin, xmax = min(p[0] for p in all_points), max(p[0] for p in all_points)
        ymin, ymax = min(p[1] for p in all_points), max(p[1] for p in all_points)
        pad = max((ymax-ymin)*.12, abs(ymax)*.025, 1e-8)
        ymin, ymax = ymin-pad, ymax+pad
        for i in range(5):
            y = top+(bottom-top)*i/4
            value = ymax-(ymax-ymin)*i/4
            self.create_line(left,y,right,y,fill=BORDER)
            self.create_text(left-9,y,text=f'{value:.3g}',anchor='e',fill=MUTED,font=('Consolas',9))
        for i in range(5):
            x = left+(right-left)*i/4
            value = xmin+(xmax-xmin)*i/4
            self.create_text(x,bottom+17,text=str(round(value)),fill=MUTED,font=('Consolas',9))
        legend_x = left
        for title, color, points in series:
            self.create_line(legend_x,15,legend_x+16,15,fill=color,width=3)
            self.create_text(legend_x+23,15,text=title,anchor='w',fill=MUTED,font=(FONT,9))
            legend_x += 120
            # 只对画面抽样，原始日志仍完整保存；横坐标使用实际步数。
            visible = points[::max(1,len(points)//1200)]
            if points and visible[-1] != points[-1]:
                visible.append(points[-1])
            coords = [n for x,y in visible for n in
                      (left+(x-xmin)/max(1,xmax-xmin)*(right-left),bottom-(y-ymin)/(ymax-ymin)*(bottom-top))]
            if len(coords) >= 4:
                self.create_line(*coords,fill=color,width=2)
            elif coords:
                x,y = coords
                self.create_oval(x-3,y-3,x+3,y+3,fill=color,outline=color)
