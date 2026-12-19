"""Tkinter 图形窗口：训练、文件选择和推理复用现有本地管理层。"""
import json
import queue
import shutil
import threading
import time
import tkinter as tk
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import config as C
from gui_backend import Manager, inspect_checkpoint, model_catalog, raw_table, training_rows
from gui_datasets import (LEGACY_LABEL, checkpoint_dataset, dataset_catalog, dataset_info, safe_name)
from gui_common import BOOL_KEYS, INT_KEYS, MODEL_ROOT, TRAIN_KEYS, inside, read_json, resume_options, train_options
from gui_widgets import (BG, BLUE, BORDER, FONT, GREEN, INK, MUTED, PALE, RED, WHITE,
                         Button, Card, LineChart, Metric, ScrollPage, label, round_rect,
                         set_text, table, text_box, prepare_tk)

PAGES = [('overview','项目概览','模型、数据与实验的真实状态'),
         ('data','训练资料','这里准备预训练文本。已有底座时，可以直接到「模型训练」导入问答。'),
         ('training','模型训练','选择预训练或指令微调。每次训练都保存为可追溯的独立实验。'),
         ('models','模型管理','选择保存点，查看详情，继续训练或移入回收站'),
         ('chat','模型对话','根据保存点自动切换原文续写与单轮问答。对话仅保留在本窗口。'),
         ('evaluation','测试与评估','运行真实功能测试，查看损失、困惑度与评估报告')]
STATES = {'queued':'等待启动','running':'正在执行','stopping':'正在安全停止',
          'stopped':'已安全停止','completed':'已完成','failed':'执行失败'}
OPS = {'clean':'清洗资料','tokenizer':'训练词表','cache':'生成缓存','prepare':'准备训练数据',
       'train':'模型训练','evaluate':'模型评估','test':'功能测试'}
FIELD_LABELS = {'MAX_STEPS':'训练总步数','LEARNING_RATE':'学习率','MIN_LEARNING_RATE':'最小学习率',
    'MICRO_BATCH_SIZE':'小批量大小','GRAD_ACCUM_STEPS':'梯度累积次数','SEQ_LENGTH':'训练序列长度',
    'WEIGHT_DECAY':'权重衰减','MAX_GRAD_NORM':'最大梯度范数','EVAL_INTERVAL':'验证间隔',
    'SAVE_INTERVAL':'保存间隔','USE_FP16':'使用 FP16 混合精度','RESUME_TRAINING':'允许断点恢复',
    'WARMUP_STEPS':'预热步数','EVAL_BATCH_SIZE':'验证批量大小','EVAL_BATCHES':'训练内验证批次数',
    'SEED':'随机种子','TRAIN_ALLOW_DEMO':'明确允许使用教学样例训练'}


def pretty_size(size):
    return f'{size/1024**2:.2f} MB' if size >= 1024**2 else f'{size/1024:.1f} KB'


def number(value, digits=4):
    return '—' if value is None else (f'{value:,.0f}' if isinstance(value,int) else f'{value:.{digits}g}')


class DesktopApp(tk.Tk):
    """所有 Tk 操作在主线程；耗时工作及轮询通过队列返回结果。"""
    def __init__(self, manager=None, dialogs=True):
        prepare_tk()
        super().__init__()
        self.title('MiniChineseGPT · 中文模型训练工作台')
        self.configure(bg=BG)
        width, height = min(1400,self.winfo_screenwidth()-70), min(940,self.winfo_screenheight()-85)
        self.geometry(f'{width}x{height}+{max(10,(self.winfo_screenwidth()-width)//2)}+20')
        self.minsize(min(1100,width),min(720,height))
        self.option_add('*Font',(FONT,10))
        self.manager = manager or Manager()
        self.dialogs = dialogs
        self.errors = []
        self.messages = queue.Queue()
        self.pool = ThreadPoolExecutor(max_workers=3,thread_name_prefix='mini-gui')
        self.alive = True
        self.polling = False
        self.ui_ready = False
        self.wait_to_close = False
        self.snapshot = {}
        self.active_page = 'overview'
        self.model_choice = tk.StringVar(self)
        self.model_paths = {}
        self.model_boxes = []
        self.dataset_choice = tk.StringVar(self)
        self.dataset_name = tk.StringVar(self,'自选语料')
        self.experiment_name = tk.StringVar(self,'中文模型')
        self.train_mode = tk.StringVar(self, 'pretrain')
        self.active_mode = 'pretrain'
        self.mode_values = {}
        self.sft_name = tk.StringVar(self, '中文问答')
        self.sft_choice = tk.StringVar(self)
        self.sft_sets = {}
        self.sft_importing = False
        self.pending_selection = None
        self.dataset_paths = {}
        self.dataset_boxes = []
        self.chosen_dataset_path = None
        self.training_files = set()
        self.last_catalog = None
        self.last_raw = None
        self.last_log = None
        self.last_curve = None
        self.history = []
        self.chat_epoch = 0
        self.chat_running = False
        self.chat_cancel = threading.Event()
        self.chat_session = uuid.uuid4().hex
        self.log_window = None
        self._style()
        self._build()
        self.protocol('WM_DELETE_WINDOW',self.close_window)
        self.bind_all('<MouseWheel>',self._wheel,add='+')
        self.after(75,self._drain)
        self.after(120,self.refresh)

    def _style(self):
        style = ttk.Style(self)
        style.theme_use('clam')
        style.configure('.',font=(FONT,10),background=WHITE,foreground=INK)
        style.configure('TEntry',padding=8,fieldbackground='#F8FAFD',bordercolor=BORDER,lightcolor=BORDER,darkcolor=BORDER)
        style.configure('TCombobox',padding=7,fieldbackground=WHITE,bordercolor=BORDER,arrowsize=13)
        style.map('TCombobox',fieldbackground=[('readonly',WHITE)],foreground=[('readonly',INK)])
        style.configure('TCheckbutton',background=WHITE,foreground=INK)
        style.configure('TRadiobutton',background=WHITE,foreground=INK,font=(FONT,10,'bold'))
        style.map('TCheckbutton',background=[('active',WHITE)])
        style.configure('TNotebook',background=BG,borderwidth=0)
        style.configure('TNotebook.Tab',padding=(18,10),background='#E9EEF7',foreground=MUTED)
        style.map('TNotebook.Tab',background=[('selected',WHITE)],foreground=[('selected',BLUE)])
        style.configure('Studio.Treeview',background=WHITE,fieldbackground=WHITE,rowheight=37,borderwidth=0,font=(FONT,9))
        style.configure('Studio.Treeview.Heading',background='#F2F5FA',foreground=MUTED,padding=(10,10),font=(FONT,9,'bold'),relief='flat')
        style.map('Studio.Treeview',background=[('selected','#E5EEFF')],foreground=[('selected','#244D9B')])
        style.configure('Horizontal.TProgressbar',background=BLUE,troughcolor='#E7EDF7',borderwidth=0,thickness=7)

    def _build(self):
        sidebar = tk.Frame(self,bg='#142238',width=214)
        sidebar.pack(side='left',fill='y')
        sidebar.pack_propagate(False)
        logo = tk.Canvas(sidebar,width=46,height=46,bg='#142238',highlightthickness=0)
        logo.pack(anchor='w',padx=24,pady=(30,15))
        round_rect(logo,0,0,46,46,12,fill='#4577EC',outline='')
        logo.create_text(23,23,text='M',font=('Segoe UI',23,'bold'),fill=WHITE)
        label(sidebar,'MiniChineseGPT',size=13,bold=True,color=WHITE).pack(anchor='w',padx=24)
        label(sidebar,'中文模型训练工作台',size=9,color='#8296B4').pack(anchor='w',padx=24,pady=(5,30))
        self.nav = {}
        for i,(key,title,_) in enumerate(PAGES):
            button = Button(sidebar,f'{i+1:02d}    {title}',lambda k=key:self.show_page(k),kind='nav',width=182,height=46)
            button.pack(fill='x',padx=15,pady=4)
            self.nav[key] = button
        bottom = tk.Frame(sidebar,bg='#1D2E47')
        bottom.pack(side='bottom',fill='x',padx=16,pady=22)
        label(bottom,'●  本机运行',color='#8FDEC5',bold=True).pack(anchor='w',padx=13,pady=(13,7))
        label(bottom,'语料与模型留在本机\n独立实验 · 默认保留旧模型',size=8,color='#95A8C3',justify='left').pack(anchor='w',padx=13,pady=(0,13))
        workspace = tk.Frame(self,bg=BG)
        workspace.pack(side='left',fill='both',expand=True)
        header = tk.Frame(workspace,bg=WHITE,height=103,highlightthickness=1,highlightbackground=BORDER)
        header.pack(fill='x')
        header.pack_propagate(False)
        self.header_status = label(header,'●  正在读取项目',size=9,color=GREEN)
        self.header_status.pack(side='right',padx=28)
        title_area = tk.Frame(header,bg=WHITE)
        title_area.pack(side='left',padx=28,pady=17)
        label(title_area,'MiniChineseGPT  /  本地工作台',size=8,color=MUTED).pack(anchor='w')
        self.heading = label(title_area,'项目概览',size=20,bold=True)
        self.heading.pack(anchor='w',pady=(5,0))
        self.page_host = tk.Frame(workspace,bg=BG)
        self.page_host.pack(fill='both',expand=True,padx=25,pady=(18,10))
        self.page_host.rowconfigure(0,weight=1)
        self.page_host.columnconfigure(0,weight=1)
        self.pages = {}
        for key,_,description in PAGES:
            page = ScrollPage(self.page_host)
            page.grid(row=0,column=0,sticky='nsew')
            label(page.body,description,size=9,color=MUTED).pack(anchor='w',pady=(0,17))
            self.pages[key] = page
        self._overview(self.pages['overview'].body)
        self._data(self.pages['data'].body)
        self._training(self.pages['training'].body)
        self._models(self.pages['models'].body)
        self._chat(self.pages['chat'].body)
        self._evaluation(self.pages['evaluation'].body)
        footer = tk.Frame(workspace,bg=WHITE,height=43,highlightthickness=1,highlightbackground=BORDER)
        footer.pack(fill='x')
        self.feedback = label(footer,'正在读取本机配置、资料和保存点…',size=9,color=MUTED)
        self.feedback.pack(side='left',fill='x',expand=True,padx=18,pady=10)
        ttk.Button(footer,text='查看后台日志',command=self.show_logs).pack(side='right',padx=12,pady=5)
        self.show_page('overview')

    def show_page(self,key):
        self.active_page = key
        self.pages[key].tkraise()
        self.heading.configure(text=next(title for k,title,_ in PAGES if k==key))
        for item,button in self.nav.items():
            button.kind = 'selected' if item==key else 'nav'
            button.draw()

    def _wheel(self,event):
        # 树表、文本和对话区保留自己的滚动行为，避免整页一起移动。
        if str(event.widget).startswith(str(self.chat_body)):
            self.conversation.yview_scroll(-int(event.delta/120),'units')
            return
        if event.widget.winfo_class() not in ('Text','Treeview','TCombobox'):
            name = str(event.widget)
            if name.startswith(str(self.pages[self.active_page])):
                self.pages[self.active_page].wheel(event)

    def _overview(self,parent):
        hero = tk.Frame(parent,bg='#E8F0FF',highlightthickness=1,highlightbackground='#D6E3FD')
        hero.pack(fill='x',pady=(0,18))
        art = tk.Canvas(hero,width=220,height=178,bg='#E8F0FF',highlightthickness=0)
        art.pack(side='right',padx=15)
        nodes = [(35,45),(35,90),(35,135),(105,30),(105,74),(105,118),(105,160),(175,58),(175,113)]
        for a in nodes[:3]:
            for b in nodes[3:7]:art.create_line(*a,*b,fill='#BECEF5',width=1)
        for a in nodes[3:7]:
            for b in nodes[7:]:art.create_line(*a,*b,fill='#BECEF5',width=1)
        for i,(x,y) in enumerate(nodes):
            art.create_oval(x-7,y-7,x+7,y+7,fill=BLUE if i in (1,4,7) else WHITE,outline='#94B0EE',width=2)
        copy = tk.Frame(hero,bg='#E8F0FF')
        copy.pack(side='left',fill='both',expand=True,padx=24,pady=23)
        label(copy,'从一份中文语料开始',size=9,color='#5571A6',bold=True).pack(anchor='w')
        label(copy,'训练中文 GPT 与问答模型',size=21,bold=True,color='#183F86').pack(anchor='w',pady=(9,6))
        label(copy,'先用文本训练底座，再用成对的问题和回答进行指令微调。',size=10,color='#58729C').pack(anchor='w')
        actions = tk.Frame(copy,bg='#E8F0FF')
        actions.pack(anchor='w',pady=(19,0))
        Button(actions,'＋  导入训练 TXT',self.import_txt,width=165).pack(side='left',padx=(0,10))
        Button(actions,'问答微调 SFT',self.open_sft,kind='secondary',width=145).pack(side='left')
        metrics = tk.Frame(parent,bg=BG)
        metrics.pack(fill='x',pady=(0,18))
        self.overview_metrics = []
        for i,(title,note) in enumerate([('训练资料','已导入的文本文件'),('缓存 Token','训练集与验证集合计'),('模型保存点','包含初始权重'),('模型参数量','当前选择的保存点')]):
            metrics.columnconfigure(i,weight=1,uniform='metric')
            metric = Metric(metrics,title,note,color=BLUE if i==0 else INK)
            metric.grid(row=0,column=i,sticky='nsew',padx=(0,12 if i<3 else 0))
            self.overview_metrics.append(metric)
        row = tk.Frame(parent,bg=BG)
        row.pack(fill='x',pady=(0,18))
        row.columnconfigure(0,weight=1,uniform='home')
        row.columnconfigure(1,weight=1,uniform='home')
        steps = Card(row,'开始一次训练','训练会新建独立实验，默认保留以前的权重。')
        steps.grid(row=0,column=0,sticky='nsew',padx=(0,14))
        for i,(title,desc) in enumerate([('导入 TXT','通过系统文件选择框，多选你的训练资料'),('一键准备数据','清洗文本、训练词表、生成 Token 缓存'),('创建新实验','检查训练参数，启动后台训练并查看曲线')]):
            frame = tk.Frame(steps.inner,bg=WHITE)
            frame.pack(fill='x',pady=9)
            label(frame,f'0{i+1}',size=15,bold=True,color=BLUE).pack(side='left',padx=(0,15))
            words = tk.Frame(frame,bg=WHITE)
            words.pack(side='left')
            label(words,title,bold=True).pack(anchor='w')
            label(words,desc,size=9,color=MUTED).pack(anchor='w',pady=(3,0))
        selected = Card(row,'当前模型','只有明确选择或生成时才加载推理模型。')
        selected.grid(row=0,column=1,sticky='nsew')
        self.home_model = label(selected.inner,'正在读取保存点…',size=13,bold=True,color=BLUE,wraplength=390)
        self.home_model.pack(anchor='w',pady=(10,12))
        self.home_details = label(selected.inner,'',size=10,color=MUTED,justify='left',wraplength=400)
        self.home_details.pack(anchor='w',pady=(0,15))
        Button(selected.inner,'前往模型管理',lambda:self.show_page('models'),kind='secondary').pack(anchor='w')
        self.project_line = label(parent,str(C.ROOT),size=8,color=MUTED)
        self.project_line.pack(anchor='w',pady=(0,12))

    def _data(self,parent):
        import_card = Card(parent)
        import_card.pack(fill='x',pady=(0,16))
        top = tk.Frame(import_card.inner,bg=WHITE)
        top.pack(fill='x')
        words = tk.Frame(top,bg=WHITE)
        words.pack(side='left',fill='x',expand=True)
        label(words,'导入预训练文本',size=15,bold=True).pack(anchor='w')
        label(words,'TXT 每行一篇，JSONL 使用 text 或 content 字段。问答集请单独导入。',
              size=9,color=MUTED,wraplength=390,justify='left').pack(anchor='w',pady=(6,0))
        self.import_button = Button(top,'＋  选择并导入 TXT',self.import_txt,width=190,height=44)
        self.import_button.pack(side='right',padx=(12,0))
        Button(top,'去导入问答',self.open_sft,kind='secondary',width=125,height=44).pack(side='right')
        self.overwrite = tk.BooleanVar(self,False)
        ttk.Checkbutton(import_card.inner,text='允许替换同名文件（替换前再次确认，旧文件保留在回收站）',variable=self.overwrite).pack(anchor='w',pady=(16,0))
        files = Card(parent,'勾选本次训练所用的资料','点击“用于训练”列切换勾选。未勾选文件不会加入新数据集。')
        files.pack(fill='x',pady=(0,16))
        actions = tk.Frame(files.inner,bg=WHITE)
        actions.pack(fill='x',pady=(4,12))
        self.data_count = label(actions,'正在读取资料…',size=9,color=MUTED)
        self.data_count.pack(side='left')
        Button(actions,'移除所选',lambda:self.delete_selected('data'),kind='danger',width=110,height=34).pack(side='right')
        Button(actions,'预览文本',self.preview_data,kind='secondary',width=110,height=34).pack(side='right',padx=8)
        Button(actions,'刷新列表',self.refresh,kind='secondary',width=110,height=34).pack(side='right')
        Button(actions,'全选 / 取消',self.toggle_all_files,kind='secondary',width=110,height=34).pack(side='right',padx=8)
        self.data_tree = table(files.inner,[('use','用于训练',80),('name','文件名称',300),('type','格式',80),('size','文件大小',110),('time','修改时间',180)],height=7)
        self.data_tree.bind('<Button-1>',self.toggle_training_file)
        self.data_tree.column('use',stretch=False)
        self.data_tree.column('name',stretch=True)
        self.data_tree.bind('<Double-1>',lambda _:self.preview_data())
        self.data_notice = label(files.inner,'导入后，请点击下方“一键准备训练数据”。',size=9,color=MUTED,wraplength=900)
        self.data_notice.pack(anchor='w',pady=(12,0))
        selection = tk.Frame(files.inner,bg=WHITE)
        selection.pack(fill='x',pady=(14,0))
        label(selection,'数据集名称',size=9,color=MUTED).pack(side='left',padx=(0,10))
        ttk.Entry(selection,textvariable=self.dataset_name,width=22).pack(side='left',fill='x',expand=True,padx=(0,12))
        Button(selection,'用勾选文件创建数据集',self.create_dataset,width=210).pack(side='right')
        prepare = Card(parent,'选择并准备训练数据集','每份数据集只包含所勾选的文件，拥有独立的词表和缓存；修改资料后可新建另一份。')
        prepare.pack(fill='x',pady=(0,16))
        self.dataset_combo(prepare.inner).pack(fill='x',pady=(0,12))
        self.dataset_status = label(prepare.inner,'请先创建或选择数据集。',size=9,color=MUTED,wraplength=900)
        self.dataset_status.pack(anchor='w',pady=(0,12))
        row = tk.Frame(prepare.inner,bg=WHITE)
        row.pack(fill='x',pady=(5,15))
        for i,(title,desc,operation) in enumerate([('01  清洗资料','清洗文本并划分训练 / 验证集','clean'),('02  训练词表','为你的语料训练 BPE Tokenizer','tokenizer'),('03  生成缓存','将文本编码成可训练的 Token ID','cache')]):
            row.columnconfigure(i,weight=1,uniform='prepare')
            part = tk.Frame(row,bg='#F8FAFD',padx=16,pady=13)
            part.grid(row=0,column=i,sticky='nsew',padx=(0,8))
            label(part,title,size=11,bold=True).pack(anchor='w')
            label(part,desc,size=8,color=MUTED,wraplength=200).pack(anchor='w',pady=(5,9))
            ttk.Button(part,text='单独运行',command=lambda op=operation:self.start_task(op)).pack(anchor='w')
        Button(prepare.inner,'一键准备训练数据',lambda:self.start_task('prepare'),width=205).pack(anchor='w')

    def model_combo(self,parent,width=50):
        combo = ttk.Combobox(parent,textvariable=self.model_choice,state='readonly',width=width)
        combo.bind('<<ComboboxSelected>>',lambda _:self.model_changed())
        self.model_boxes.append(combo)
        return combo

    def dataset_combo(self,parent):
        combo = ttk.Combobox(parent,textvariable=self.dataset_choice,state='readonly')
        combo.bind('<<ComboboxSelected>>',lambda _:self.dataset_changed())
        self.dataset_boxes.append(combo)
        return combo

    @staticmethod
    def dataset_title(info):
        if info['id']=='legacy':return LEGACY_LABEL
        return f"{info['name']} · {len(info.get('files',[]))} 个文件 · "+('缓存已生成' if info['ready'] else '待准备')+' · '+info['id'][-6:]

    @staticmethod
    def model_title(info):
        kind = '问答' if info.get('task') == 'sft' else '续写'
        path = Path(info['path'])
        stage = path.stem.rsplit('_',1)[-1]
        label = {'initial':'初始','latest':'最新','best':'最佳'}.get(stage,'保存点')
        return f"[{kind} · {label}] {info.get('step', '—')} 步  ·  {info['relative']}"

    def selected_dataset(self):
        value = self.dataset_paths.get(self.dataset_choice.get())
        if not value:raise ValueError('请先创建或选择本次训练的数据集')
        return value

    def dataset_changed(self):
        self.chosen_dataset_path = self.selected_dataset()
        self.refresh()

    def toggle_training_file(self,event):
        item = self.data_tree.identify_row(event.y)
        if item and self.data_tree.identify_column(event.x)=='#1':
            if item in self.training_files:self.training_files.remove(item)
            else:self.training_files.add(item)
            self.update_file_selection()
            return 'break'

    def toggle_all_files(self):
        items = set(self.data_tree.get_children())
        self.training_files = set() if items and items.issubset(self.training_files) else items
        self.update_file_selection()

    def update_file_selection(self):
        for item in self.data_tree.get_children():
            self.data_tree.set(item,'use','✓' if item in self.training_files else '')
        raw = self.snapshot.get('raw',[])
        self.data_count.configure(text=f'共 {len(raw)} 个文件 · 已勾选 {len(self.training_files)} 个 · {pretty_size(sum(r[1] for r in raw))}')

    def create_dataset(self):
        files,name = sorted(self.training_files),safe_name(self.dataset_name.get(),default='自选语料')
        if not files:raise ValueError('请在“用于训练”列至少勾选一个 TXT 或 JSONL 文件')
        def done(info):
            self.chosen_dataset_path = info['path']
            title = self.dataset_title(info)
            self.dataset_paths[title] = info['path']
            self.dataset_choice.set(title)
            for combo in self.dataset_boxes:combo.configure(values=list(self.dataset_paths))
            self.say(f"已创建“{info['name']}”，仅包含 {len(info['files'])} 个勾选文件；请一键准备后训练。")
            self.refresh()
        self.submit(lambda:self.manager.create_dataset(files,name),done,'正在为勾选资料创建独立数据集快照…')

    def _training(self,parent):
        controls = Card(parent)
        controls.pack(fill='x',pady=(0,14))
        modes = tk.Frame(controls.inner, bg=WHITE)
        modes.pack(fill='x', pady=(0, 12))
        label(modes,'训练方式', size=9, color=MUTED).pack(side='left', padx=(0, 22))
        for key, title in [('pretrain','文本预训练'), ('sft','问答微调 SFT')]:
            ttk.Radiobutton(modes, text=title, value=key, variable=self.train_mode,
                            command=self.switch_mode).pack(side='left', padx=(0, 24))
        self.mode_hint = label(controls.inner,'从随机权重开始，请先在「训练资料」准备数据集。',
                               color=BLUE, size=9, wraplength=790, justify='left')
        self.mode_hint.pack(anchor='w', pady=(0,12))
        self.source_title = label(controls.inner,'续训保存点（新建预训练时忽略）',size=9,color=MUTED)
        self.source_title.pack(anchor='w')
        self.model_combo(controls.inner).pack(fill='x',pady=(7,12))
        self.data_area = tk.Frame(controls.inner, bg=WHITE)
        self.data_area.pack(fill='x')
        self.pretrain_area = tk.Frame(self.data_area, bg=WHITE)
        self.pretrain_area.pack(fill='x')
        label(self.pretrain_area,'本次预训练的数据集',size=9,color=MUTED).pack(anchor='w')
        self.dataset_combo(self.pretrain_area).pack(fill='x',pady=(7,12))
        self.sft_area = tk.Frame(self.data_area,bg=WHITE)
        row = tk.Frame(self.sft_area,bg=WHITE)
        row.pack(fill='x',pady=(0,8))
        label(row,'问答集名称',size=9,color=MUTED).pack(side='left',padx=(0,12))
        ttk.Entry(row,textvariable=self.sft_name,width=18).pack(side='left',fill='x',expand=True)
        self.sft_import = Button(row,'＋ 导入问答文件',self.import_sft,width=165,height=36)
        self.sft_import.pack(side='left',padx=10)
        Button(row,'查看格式示例',self.show_sft_example,kind='secondary',width=135,height=36).pack(side='left')
        label(self.sft_area,'支持多选 UTF-8 JSONL（instruction、response）或 TXT（问题与回答用 Tab 分隔）。至少两个不同问题。',
              size=9,color=MUTED,wraplength=790,justify='left').pack(anchor='w',pady=(0,8))
        self.sft_combo = ttk.Combobox(self.sft_area, textvariable=self.sft_choice, state='readonly')
        self.sft_combo.pack(fill='x',pady=(0,6))
        self.sft_combo.bind('<<ComboboxSelected>>',lambda _:self.update_sft_status())
        self.sft_status = label(self.sft_area,'请选择底座并导入问答，或选择已有问答集。',
                                size=9,color=BLUE,wraplength=790,justify='left')
        self.sft_status.pack(anchor='w',pady=(0,14))
        naming = tk.Frame(controls.inner,bg=WHITE)
        naming.pack(fill='x',pady=(0,14))
        label(naming,'模型 / 实验名称',size=9,color=MUTED).pack(side='left',padx=(0,14))
        ttk.Entry(naming,textvariable=self.experiment_name).pack(side='left',fill='x',expand=True)
        label(controls.inner,'保存文件自动加上数据集名、时间与唯一编号，重复名称也不会覆盖旧模型。',size=8,color=MUTED).pack(anchor='w',pady=(0,14))
        row = tk.Frame(controls.inner,bg=WHITE)
        row.pack(fill='x')
        self.start_button = Button(row,'开始新训练',self.start_new,width=145)
        self.start_button.pack(side='left',padx=(0,9))
        self.resume_button = Button(row,'继续所选模型',self.resume_selected,kind='secondary',width=145)
        self.resume_button.pack(side='left',padx=(0,9))
        self.stop_button = Button(row,'安全停止训练',self.stop_training,kind='danger',width=145)
        self.stop_button.pack(side='left')
        Button(row,'读取续训参数',self.read_resume,kind='secondary',width=145).pack(side='right')
        self.policy = tk.StringVar(self,'保留所有旧模型')
        self.policy_area = tk.Frame(controls.inner,bg=WHITE)
        self.policy_area.pack(fill='x')
        policy = ttk.Combobox(self.policy_area,textvariable=self.policy,state='readonly',
            values=['保留所有旧模型','删除指定旧模型后新建','从所选模型续训'])
        policy.pack(fill='x',pady=(14,5))
        label(self.policy_area,'续训会复制保存点到新分支，并恢复原训练参数和数据。',size=9,color=MUTED).pack(anchor='w')
        row = tk.Frame(parent,bg=BG)
        row.pack(fill='x',pady=(0,14))
        self.train_metrics = []
        for i,title in enumerate(['当前更新步数','训练损失','验证损失','当前学习率']):
            row.columnconfigure(i,weight=1,uniform='trainmetric')
            metric = Metric(row,title)
            metric.grid(row=0,column=i,sticky='nsew',padx=(0,10 if i<3 else 0))
            self.train_metrics.append(metric)
        self.train_progress = ttk.Progressbar(parent,mode='determinate',maximum=1)
        self.train_progress.pack(fill='x',pady=(0,14))
        self.train_status = label(parent,'尚无后台训练任务',size=9,color=MUTED)
        self.train_status.pack(anchor='w',pady=(0,12))
        notebook = ttk.Notebook(parent)
        notebook.pack(fill='both',expand=True,pady=(0,15))
        options = tk.Frame(notebook,bg=WHITE,padx=20,pady=18)
        curves = tk.Frame(notebook,bg=WHITE,padx=14,pady=12)
        log = tk.Frame(notebook,bg=WHITE,padx=12,pady=12)
        notebook.add(options,text='训练参数')
        notebook.add(curves,text='真实训练曲线')
        notebook.add(log,text='实时训练日志')
        self.fields = {}
        defaults = train_options()
        numeric = [k for k in TRAIN_KEYS if k not in BOOL_KEYS]
        for i,key in enumerate(numeric):
            options.columnconfigure(i%3,weight=1,uniform='field')
            cell = tk.Frame(options,bg=WHITE)
            cell.grid(row=i//3,column=i%3,sticky='ew',padx=(0,15),pady=(0,14))
            label(cell,FIELD_LABELS[key],size=9,bold=True).pack(anchor='w')
            var = tk.StringVar(self,str(defaults[key]))
            self.fields[key] = var
            ttk.Entry(cell,textvariable=var,width=12).pack(fill='x',pady=(6,3))
            label(cell,key,size=7,color=MUTED).pack(anchor='w')
        checks = tk.Frame(options,bg=WHITE)
        checks.grid(row=(len(numeric)+2)//3,column=0,columnspan=3,sticky='w')
        for key in [k for k in TRAIN_KEYS if k in BOOL_KEYS]:
            self.fields[key] = tk.BooleanVar(self,defaults[key])
            if key == 'RESUME_TRAINING':
                continue  # 新建或续训由两个明确的按钮决定。
            ttk.Checkbutton(checks,text=FIELD_LABELS[key],variable=self.fields[key]).pack(anchor='w',pady=4)
        self.curve_label = label(curves,'仅显示真实 CSV 日志中的指标',size=9,color=MUTED)
        self.curve_label.pack(anchor='w',pady=(0,8))
        self.loss_chart = LineChart(curves,[('train_loss','训练损失',BLUE),('val_loss','验证损失','#DE9351')],height=230)
        self.loss_chart.pack(fill='x')
        self.lr_chart = LineChart(curves,[('lr','学习率',GREEN)],height=185)
        self.lr_chart.pack(fill='x')
        self.train_log = text_box(log,height=19,dark=True)

    def open_sft(self):
        self.show_page('training')
        self.train_mode.set('sft')
        self.switch_mode()
        self.pages['training'].canvas.yview_moveto(0)

    def switch_mode(self):
        """保留两套界面参数，切换模式不会把预训练的高学习率带到微调。"""
        mode = self.train_mode.get()
        if mode == self.active_mode:
            return
        self.mode_values[self.active_mode] = (
            {key: var.get() for key, var in self.fields.items()}, self.experiment_name.get())
        self.active_mode = mode
        sft = mode == 'sft'
        if mode in self.mode_values:
            options, name = self.mode_values[mode]
        else:
            options = train_options(C.SFT_DEFAULTS if sft else None)
            name = '问答模型' if sft else '中文模型'
        self._put_options(options)
        self.experiment_name.set(name)
        self.start_button.text = '开始问答微调' if sft else '开始新训练'
        self.start_button.draw()
        if sft:
            self.pretrain_area.pack_forget()
            self.policy_area.pack_forget()
            self.sft_area.pack(fill='x')
            self.source_title.configure(text='底座模型（请选择已训练的 best 或 latest）')
            self.mode_hint.configure(text='沿用底座的词表和权重，重置优化器与步数。仅对回答和结束符计算损失。')
            self.update_sft_status()
        else:
            self.sft_area.pack_forget()
            self.pretrain_area.pack(fill='x')
            self.policy_area.pack(fill='x')
            self.source_title.configure(text='续训保存点（新建预训练时忽略）')
            self.mode_hint.configure(text='从随机权重开始，请先在「训练资料」准备数据集。')

    def update_sft_status(self):
        item = self.sft_sets.get(self.sft_choice.get())
        model = self.current_model()
        if not model or not model.get('step') or not model.get('compatible'):
            text = '需要已训练的底座。可到「模型管理」从回收站恢复 best.pt，或先完成文本预训练。'
        elif not item:
            text = '请导入问答文件或选择已有问答集。导入后自动完成去重、划分和编码。'
        else:
            meta = item['cache']
            if model['tokenizer_sha256'] != meta['tokenizer_sha256']:
                text = '所选底座的词表与问答集不同，请选回原底座或重新导入文件。'
            else:
                splits = meta['splits']
                text = (f"训练 {splits['train']['samples']:,} 条  ·  验证 {splits['val']['samples']:,} 条  ·  "
                        f"去重 {meta['duplicates']:,} 条  ·  最长 {meta['max_length']} Token  ·  "
                        f"训练回答与 EOS 共 {splits['train']['supervised_tokens']:,} Token")
        self.sft_status.configure(text=text)

    def show_sft_example(self):
        example = C.ROOT / 'examples' / 'sft_zh.jsonl'
        window = tk.Toplevel(self)
        window.title('问答文件格式 · UTF-8')
        window.geometry('760x460')
        window.configure(bg=WHITE,padx=20,pady=18)
        label(window,'每行一组问答',size=14,bold=True).pack(anchor='w')
        label(window,'示例只用于验证流程。实际微调请准备足够多、经过核对的问答。',color=MUTED,
              size=9).pack(anchor='w',pady=(6,14))
        if example.is_file():
            lines = example.read_text(encoding='utf-8').splitlines()[:3]
        else:
            lines = ['{"instruction":"一加一等于几？","response":"二。"}']
        body = text_box(window,height=14)
        set_text(body,'JSONL 示例\n\n'+'\n'.join(lines)+'\n\nTXT 示例（用 Tab 键分隔两列）\n\n'
                 '一加一等于几？\t二。\n太阳从哪边升起？\t东方。\n\n示例文件\n'+str(example))

    def import_sft(self):
        if self.sft_importing:
            return
        base = self.sft_base_path()
        name = safe_name(self.sft_name.get(),default='问答集')
        seed = self.options()['SEED']
        files = filedialog.askopenfilenames(parent=self, title='选择问答文件（可多选）',
            initialdir=str(C.ROOT/'examples'),filetypes=[('问答资料','*.jsonl *.txt'),('JSONL','*.jsonl'),('TXT','*.txt')])
        if not files:
            return
        self.sft_importing = True
        self.sft_import.set_enabled(False)
        def done(item):
            self.sft_importing = False
            self.sft_import.set_enabled(True)
            title = self.dataset_title(item)
            self.sft_sets[title] = item
            self.sft_choice.set(title)
            self.sft_combo.configure(values=list(self.sft_sets))
            self.update_sft_status()
            self.say('已完成问答集校验和编码，请检查训练参数后点击「开始问答微调」。')
            self.refresh()
        def failed(text):
            self.sft_importing = False
            self.sft_import.set_enabled(True)
            self.show_error(text)
        self.submit(lambda:self.manager.create_sft_dataset(files,base,name,seed),done,
                    '正在使用底座词表准备独立问答集…',on_error=failed)

    def sft_base_path(self):
        model = self.current_model()
        if not model or not model.get('step'):
            raise ValueError('请先选择训练过的模型。没有可用模型时，可在「模型管理」恢复 best.pt 或先完成预训练。')
        return self.selected_path()

    def _models(self,parent):
        card = Card(parent,'已保存的权重','包括原有保存点与新的独立实验；初始权重会明确标注。')
        card.pack(fill='x',pady=(0,14))
        row = tk.Frame(card.inner,bg=WHITE)
        row.pack(fill='x',pady=(0,13))
        Button(row,'刷新模型',self.refresh,kind='secondary',width=125,height=35).pack(side='left')
        Button(row,'选择为对话模型',self.load_selected,width=160,height=35).pack(side='left',padx=9)
        Button(row,'继续训练',self.resume_selected,kind='secondary',width=125,height=35).pack(side='left')
        Button(row,'用作微调底座',self.open_sft,kind='secondary',width=145,height=35).pack(side='left',padx=9)
        Button(row,'移入回收站',lambda:self.delete_selected('model'),kind='danger',width=130,height=35).pack(side='right')
        self.model_tree = table(card.inner,[('label','模型名称',150),('task','任务',105),('dataset','训练数据集',160),('name','实验 / 权重路径',285),('size','大小',100),('step','步数',70),
            ('loss','最佳验证损失',110),('saved','保存时间',170),('resume','恢复说明',220),('compatible','词表兼容性',170)],height=8)
        self.model_tree.configure(selectmode='browse')
        self.model_tree.bind('<<TreeviewSelect>>',self.tree_model_changed)
        details = Card(parent,'保存点详情')
        details.pack(fill='x',pady=(0,14))
        self.model_details = text_box(details.inner,height=9)
        trash = Card(parent,'可恢复回收站','只移动已确认的模型或原始资料文件，不删除源码、词表或 Token 缓存。')
        trash.pack(fill='x',pady=(0,15))
        self.trash_choice = tk.StringVar(self)
        self.trash_paths = {}
        self.trash_combo = ttk.Combobox(trash.inner,textvariable=self.trash_choice,state='readonly')
        self.trash_combo.pack(fill='x',pady=(0,10))
        Button(trash.inner,'恢复所选文件',self.restore_selected,kind='secondary',width=160).pack(anchor='w')

    def _chat(self,parent):
        settings = Card(parent)
        settings.pack(fill='x',pady=(0,12))
        top = tk.Frame(settings.inner,bg=WHITE)
        top.pack(fill='x')
        label(top,'对话模型',size=9,color=MUTED).pack(side='left',padx=(0,12))
        self.model_combo(top,width=50).pack(side='left',fill='x',expand=True)
        self.device = tk.StringVar(self,'自动')
        ttk.Combobox(top,textvariable=self.device,values=['自动','显卡 CUDA','CPU'],state='readonly',width=12).pack(side='right',padx=(12,0))
        self.chat_hint = label(settings.inner,'请选择保存点。',size=9,color=MUTED,wraplength=800)
        self.chat_hint.pack(anchor='w',pady=(12,0))
        chat = Card(parent)
        chat.pack(fill='both',expand=True,pady=(0,12))
        header = tk.Frame(chat.inner,bg=WHITE)
        header.pack(fill='x',pady=(0,9))
        label(header,'与自己的模型对话',size=12,bold=True).pack(side='left')
        ttk.Button(header,text='清空当前会话',command=self.clear_chat).pack(side='right')
        viewport = tk.Frame(chat.inner,bg=WHITE)
        viewport.pack(fill='both',expand=True)
        self.conversation = tk.Canvas(viewport,bg=WHITE,height=300,highlightthickness=0)
        conversation_bar = ttk.Scrollbar(viewport,orient='vertical',command=self.conversation.yview)
        self.conversation.configure(yscrollcommand=conversation_bar.set)
        conversation_bar.pack(side='right',fill='y')
        self.conversation.pack(side='left',fill='both',expand=True)
        self.chat_body = tk.Frame(self.conversation,bg=WHITE)
        self.chat_body_window = self.conversation.create_window(0,0,anchor='nw',window=self.chat_body)
        self.conversation.bind('<Configure>',lambda e:self.conversation.itemconfigure(self.chat_body_window,width=e.width))
        self.chat_body.bind('<Configure>',lambda _:self.conversation.configure(scrollregion=self.conversation.bbox('all')))
        self.conversation.bind('<MouseWheel>',self.conversation_wheel)
        self.chat_empty = label(self.chat_body,'从一个续写开头开始\n例如：人工智能是',size=16,color='#9BA9BF',justify='center',anchor='center')
        self.chat_empty.pack(fill='x',pady=85)
        self.message = tk.Text(chat.inner,height=3,bg='#F6F8FC',fg=INK,insertbackground=INK,bd=0,
                               font=(FONT,11),padx=13,pady=11,wrap='word')
        self.message.pack(fill='x',pady=(10,9))
        self.message.bind('<Control-Return>',lambda _:self.send_chat())
        actions = tk.Frame(chat.inner,bg=WHITE)
        actions.pack(fill='x')
        self.chat_status = label(actions,'Ctrl + Enter 发送 · Enter 换行',size=9,color=MUTED)
        self.chat_status.pack(side='left',fill='x',expand=True)
        self.send_button = Button(actions,'发送',self.send_chat,width=100,height=36)
        self.send_button.pack(side='right')
        self.chat_stop_button = Button(actions,'停止生成',self.stop_chat,kind='danger',width=110,height=36)
        self.chat_stop_button.pack(side='right',padx=9)
        parameters = Card(parent,'生成参数')
        parameters.pack(fill='x',pady=(0,15))
        row = tk.Frame(parameters.inner,bg=WHITE)
        row.pack(fill='x')
        self.generation = {}
        for i,(key,title,value) in enumerate([('temp','温度',C.GEN_TEMPERATURE),('k','Top-K',C.GEN_TOP_K),
            ('p','Top-P',C.GEN_TOP_P),('maximum','最大新增 Token',C.GEN_MAX_NEW_TOKENS),('seed','种子（可留空）','')]):
            row.columnconfigure(i,weight=1,uniform='gen')
            cell = tk.Frame(row,bg=WHITE)
            cell.grid(row=0,column=i,sticky='ew',padx=(0,10))
            label(cell,title,size=9,color=MUTED).pack(anchor='w')
            var = tk.StringVar(self,str(value))
            self.generation[key] = var
            ttk.Entry(cell,textvariable=var,width=8).pack(fill='x',pady=(7,0))
        label(parameters.inner,'对话不写入本机文件。问答模型允许短回答在结束符处停止。',
              size=9,color=MUTED,wraplength=900).pack(anchor='w',pady=(13,0))

    def _evaluation(self,parent):
        card = Card(parent,'测试与评估','功能测试包含因果掩码、参数更新、保存恢复及问答微调。评估会读取所选模型和原验证集。')
        card.pack(fill='x',pady=(0,15))
        self.model_combo(card.inner).pack(fill='x',pady=(0,15))
        row = tk.Frame(card.inner,bg=WHITE)
        row.pack(fill='x')
        Button(row,'评估所选模型',self.evaluate_selected,width=170).pack(side='left',padx=(0,10))
        Button(row,'运行功能测试',lambda:self.start_task('test'),kind='secondary',width=170).pack(side='left')
        Button(row,'保存评估报告',self.export_report,kind='secondary',width=150).pack(side='right')
        result = Card(parent,'评估 / 测试结果','任务失败会显示实际错误；报告中的损失和 PPL 均来自真实计算。')
        result.pack(fill='x',pady=(0,15))
        self.eval_summary = label(result.inner,'等待评估',size=10,bold=True,color=BLUE,wraplength=760,justify='left')
        self.eval_summary.pack(anchor='w',pady=(0,12))
        self.evaluation_text = text_box(result.inner,height=22)

    def submit(self,work,done=None,text='',quiet=False,on_error=None):
        """工作线程只投递消息，绝不调用 Tk；界面在 _drain 中更新。"""
        if text:
            self.feedback.configure(text=text,fg=MUTED)
        def run():
            try:
                result = work()
                self.messages.put(('done',done,result))
            except Exception as exc:
                self.messages.put(('error',on_error,(str(exc),quiet)))
        self.pool.submit(run)

    def _drain(self):
        if not self.alive:
            return
        started = time.monotonic()
        while time.monotonic()-started < .035:
            try:
                kind,callback,value = self.messages.get_nowait()
            except queue.Empty:
                break
            try:
                if kind=='done':
                    if callback:callback(value)
                elif kind=='error':
                    text,quiet = value
                    if callback:callback(text)
                    else:self.show_error(text,modal=not quiet)
                elif kind=='chat':
                    epoch,widget,body = value
                    if epoch==self.chat_epoch and widget.winfo_exists():
                        widget.configure(text=body or '正在计算下一个 Token…',fg=INK)
                        self.conversation.update_idletasks()
                        self.conversation.yview_moveto(1)
            except Exception as exc:
                self.show_error(str(exc),modal=False)
        self.after(60,self._drain)

    def report_callback_exception(self,exc_type,value,traceback):
        self.show_error(str(value))

    def show_error(self,text,modal=True):
        self.errors.append(text)
        self.feedback.configure(text=text.replace('\n',' ')[:135],fg=RED)
        if self.dialogs and modal:
            messagebox.showerror('操作未完成',text,parent=self)

    def say(self,text):
        self.feedback.configure(text=str(text).replace('\n',' ')[:145],fg=GREEN)

    def refresh(self):
        if not self.alive or self.polling:
            return
        self.polling = True
        self.submit(self.collect_snapshot,self.apply_snapshot,quiet=True,on_error=self._poll_error)

    def _poll_error(self,text):
        self.polling = False
        self.show_error(text,modal=False)
        self.after(2000,self.refresh)

    def collect_snapshot(self):
        job = self.manager.job
        state = self.manager.status()
        models = model_catalog()
        raw = raw_table()
        selected_dataset = self.chosen_dataset_path
        data = dataset_info(selected_dataset)
        cache = data['cache']
        trash = {}
        for base in (MODEL_ROOT/'trash',C.DATA_DIR/'trash'):
            for path in sorted(base.glob('*/receipt.json'),key=lambda p:p.stat().st_mtime,reverse=True):
                receipt = read_json(path,{})
                if (path.parent/receipt.get('filename','')).is_file():
                    prefix = '模型' if receipt.get('kind')=='model' else '资料'
                    trash[f"{prefix} / {receipt.get('original','')} / {path.parent.name[:6]}"] = str(path)
        return dict(state=state,job=job,models=models,raw=raw,cache=cache,trash=trash,
                    logs=self.manager.logs(),rows=training_rows(self.manager),
                    dirty=(C.DATA_DIR/'gui_dirty.json').exists(),datasets=dataset_catalog(),dataset=data,selected_dataset=selected_dataset)

    @staticmethod
    def fill_tree(tree,rows):
        selected = tree.selection()
        tree.delete(*tree.get_children())
        for i,(key,values) in enumerate(rows):
            tree.insert('', 'end',iid=key,values=values,tags=('odd',) if i%2 else ())
        for item in selected:
            if tree.exists(item):tree.selection_add(item)

    def apply_snapshot(self,snapshot):
        self.polling = False
        self.snapshot = snapshot
        models,raw,cache,state = (snapshot[k] for k in ('models','raw','cache','state'))
        self.dataset_paths = {self.dataset_title(d):d['path'] or 'legacy' for d in snapshot['datasets']
                              if d['task']=='pretrain'}
        self.sft_sets = {self.dataset_title(d):d for d in snapshot['datasets'] if d['task']=='sft' and d['ready']}
        self.sft_combo.configure(values=list(self.sft_sets))
        for combo in self.dataset_boxes:combo.configure(values=list(self.dataset_paths))
        if self.chosen_dataset_path:
            key = next((k for k,v in self.dataset_paths.items() if v==self.chosen_dataset_path),None)
            if key:self.dataset_choice.set(key)
        status = STATES.get(state.get('state'),'空闲')
        busy = state.get('state') in ('queued','running','stopping')
        self.header_status.configure(text='●  '+status,fg=RED if state.get('state')=='failed' else (BLUE if busy else GREEN))
        catalog_signature = [(m['path'],m.get('mtime_ns'),m.get('size'),m.get('compatibility'),m.get('error'),m.get('resume_note')) for m in models]
        if self.last_catalog != catalog_signature:
            self.last_catalog = catalog_signature
            self.model_paths = {self.model_title(m):m['path'] for m in models}
            for box in self.model_boxes:box.configure(values=list(self.model_paths))
            if self.model_choice.get() not in self.model_paths:
                default = next((self.model_title(m) for m in models if m.get('compatible') and (Path(m['path']).name=='best.pt' or Path(m['path']).name.endswith('_best.pt'))),None)
                self.model_choice.set(default or (self.model_title(models[0]) if models else ''))
                self.manager.selected = self.model_paths.get(self.model_choice.get())
            self.fill_tree(self.model_tree,[(m['path'],[(m.get('gui_experiment') or {}).get('name',Path(m['path']).stem),
                '问答 SFT' if m.get('task')=='sft' else '预训练',
                (m.get('gui_experiment') or {}).get('dataset_name','原项目数据'),m['relative'],pretty_size(m.get('size',0)),
                m.get('step','—'),number(m.get('best_val_loss')),m.get('saved_at',''),
                ('微调前底座' if m.get('task')=='sft' else '初始随机权重') if m.get('step')==0 and not m.get('resumable') else m.get('resume_note','无有效恢复状态'),
                m.get('compatibility',m.get('error',''))]) for m in models])
            self.update_model_details()
        if self.pending_selection and self.pending_selection == snapshot['job'] and not busy:
            self.pending_selection = None
            if state.get('state') == 'completed':
                for field in ('best_checkpoint','latest_checkpoint'):
                    target = state.get(field)
                    title = next((k for k,v in self.model_paths.items() if v == target),None)
                    if title:
                        self.model_choice.set(title)
                        self.model_tree.selection_set(target)
                        self.model_changed()
                        self.say('训练完成，已选中本次实验保存点。可前往「模型对话」或「测试与评估」。')
                        break
        if self.last_raw != raw:
            self.last_raw = raw
            self.training_files.intersection_update(str(C.RAW_DIR/r[0]) for r in raw)
            self.fill_tree(self.data_tree,[(str(C.RAW_DIR/r[0]),['✓' if str(C.RAW_DIR/r[0]) in self.training_files else '',r[0],Path(r[0]).suffix[1:].upper(),pretty_size(r[1]),r[2]]) for r in raw])
        total_tokens = sum(s.get('tokens',0) for s in cache.get('splits',{}).values())
        selected = next((m for m in models if m['path']==self.model_paths.get(self.model_choice.get())),None)
        metrics = [f'{len(raw):,}',f'{total_tokens:,}' if cache else '未准备',f'{len(models):,}',
                   f"{selected['parameters']/1e6:.2f} M" if selected and 'parameters' in selected else '—']
        for widget,value in zip(self.overview_metrics,metrics):widget.value.configure(text=value)
        if selected:
            cfg = selected.get('model_config',{})
            self.home_model.configure(text=selected['relative'])
            self.home_details.configure(text=f"更新步数  {number(selected.get('step'))}    最佳验证损失  {number(selected.get('best_val_loss'))}\n\n"
                f"词表  {cfg.get('vocab_size','—')}    维度  {cfg.get('d_model','—')}\n\n"
                f"Transformer  {cfg.get('n_layers','—')} 层    注意力  {cfg.get('n_heads','—')} 头\n\n"
                f"最大上下文  {cfg.get('max_seq_len','—')} Token")
        else:
            self.home_model.configure(text='尚无可用模型')
            self.home_details.configure(text='可先训练新模型。已有模型在回收站时，前往「模型管理」选择并恢复保存点。')
        self.update_sft_status()
        self.update_file_selection()
        self.data_notice.configure(text='勾选文件后，输入数据集名称，再点击“用勾选文件创建数据集”。',fg=MUTED)
        data = snapshot['dataset']
        self.dataset_status.configure(text=('当前数据集：'+data['name']+f" · {len(data.get('files',[]))} 个快照文件 · "+
            (f"训练 {cache.get('splits',{}).get('train',{}).get('tokens',0):,} / 验证 {cache.get('splits',{}).get('val',{}).get('tokens',0):,} Token" if data['ready'] else '尚未准备词表和缓存'))
            if self.chosen_dataset_path else '尚未选择训练数据集，请先在资料列表勾选文件并创建。')
        self.trash_paths = snapshot['trash']
        self.trash_combo.configure(values=list(self.trash_paths))
        if self.trash_choice.get() not in self.trash_paths:self.trash_choice.set('')
        metric = state.get('metrics',{})
        step = metric.get('step',state.get('step'))
        total = metric.get('total_steps')
        values = [number(step),number(metric.get('train_loss')),number(metric.get('val_loss')),number(metric.get('lr'),3)]
        for widget,value in zip(self.train_metrics,values):widget.value.configure(text=value)
        self.train_metrics[0].note.configure(text=f'计划更新 {total:,} 步' if total else '尚无当前训练指标')
        self.train_metrics[1].note.configure(text='当前任务的真实指标')
        self.train_metrics[2].note.configure(text='最近一次真实验证结果')
        self.train_metrics[3].note.configure(text='梯度范数  '+number(metric.get('grad_norm'),3))
        self.train_progress.configure(maximum=total or 1,value=step or 0)
        operation = OPS.get(state.get('operation'),'后台任务')
        if (state.get('gui_experiment') or {}).get('task') == 'sft':
            operation = '问答微调 SFT'
        self.train_status.configure(text=f"{operation} · {status}"+
            (' · '+state['error'] if state.get('error') else ''),fg=RED if state.get('error') else MUTED)
        self.start_button.set_enabled(not busy and not self.chat_running and not self.sft_importing)
        self.sft_import.set_enabled(not busy and not self.sft_importing and not self.chat_running)
        self.resume_button.set_enabled(not busy and not self.chat_running)
        self.stop_button.set_enabled(busy and state.get('operation')=='train')
        self.import_button.set_enabled(not busy and not getattr(self,'importing',False))
        if self.last_log != snapshot['logs']:
            self.last_log = snapshot['logs']
            set_text(self.train_log,self.last_log,follow=True)
            if self.log_window and self.log_window.winfo_exists():set_text(self.popup_log,self.last_log,follow=True)
        signature = (self.manager.selected,state.get('experiment'),len(snapshot['rows']),str(snapshot['rows'][-1:]))
        if self.last_curve != signature:
            self.last_curve = signature
            self.loss_chart.update_rows(snapshot['rows'])
            self.lr_chart.update_rows(snapshot['rows'])
            self.curve_label.configure(text='曲线来源：'+str(state.get('experiment') if state.get('operation')=='train' and state.get('experiment') else self.manager.selected or '尚无所选实验'))
        result = state.get('result')
        report = result if state.get('operation') in ('evaluate','test') else None
        if report and 'perplexity' in report:
            scope = report.get('loss_scope','下一 Token')
            ppl = report['perplexity']
            value = number(ppl,5) if isinstance(ppl,(int,float)) else '超出范围'
            line = f"{scope}  ·  验证 Loss {number(report['val_loss'],5)}  ·  PPL {value}"
            if report.get('before_sft_val_loss') is not None:
                line += f"\n微调前 Loss {report['before_sft_val_loss']:.4f}  ·  变化 {report['val_loss_change']:+.4f}（负值表示下降）"
        elif report and report.get('passed'):
            count = report.get('sft',{}).get('tests_run')
            line = '功能测试通过' + (f'  ·  含 {count} 项问答微调测试' if count else '')
        else:
            line = '等待评估'
        self.eval_summary.configure(text=line)
        set_text(self.evaluation_text,json.dumps(report,ensure_ascii=False,indent=2) if report else
                 ('评估 / 测试失败：'+state['error'] if state.get('error') else '选择模型后点击“评估所选模型”，或运行现有功能测试。'))
        if not self.ui_ready:
            self.ui_ready = True
            self.say('项目已就绪，点击“导入训练 TXT”选择你的资料。')
        if self.wait_to_close and not busy:
            self.destroy_app()
            return
        self.after(1800,self.refresh)

    def selected_path(self):
        path = self.model_paths.get(self.model_choice.get())
        if not path:raise ValueError('请先选择一个模型保存点')
        return path

    def model_changed(self):
        self.pending_selection = None  # 用户手动选择优先于训练完成后的自动选择。
        if self.chat_running or self.history:
            self.clear_chat()
        self.manager.selected = self.model_paths.get(self.model_choice.get())
        self.update_model_details()

    def tree_model_changed(self,event=None):
        selected = self.model_tree.selection()
        if not selected:return
        name = next((key for key,value in self.model_paths.items() if value==selected[0]),None)
        if name and name!=self.model_choice.get():
            self.model_choice.set(name)
            self.model_changed()

    def current_model(self):
        path = self.model_paths.get(self.model_choice.get())
        return next((m for m in self.snapshot.get('models',[]) if m['path']==path),None)

    def update_model_details(self):
        info = self.current_model()
        is_sft = (info or {}).get('task') == 'sft'
        self.chat_hint.configure(text='单轮问答 · 自动套用训练模板，只输入本次问题。回答质量取决于微调数据。'
                                 if is_sft else '文本续写 · 将历史和当前输入拼接后截取最近上下文，未进行指令微调。')
        if self.chat_empty.winfo_exists():
            self.chat_empty.configure(text='输入一个问题\n例如：什么是学习率？' if is_sft else '从一个续写开头开始\n例如：人工智能是')
        self.update_sft_status()
        set_text(self.model_details,json.dumps(info,ensure_ascii=False,indent=2) if info else '尚未选择模型')

    def import_txt(self):
        self.show_page('data')
        if getattr(self,'importing',False):return
        files = filedialog.askopenfilenames(parent=self,title='选择要训练的 TXT（按 Ctrl 或 Shift 多选）',
            filetypes=[('训练文本（TXT / JSONL）','*.txt *.jsonl'),('TXT 文本','*.txt'),('JSONL 数据','*.jsonl')])
        if not files:return
        overwrite = self.overwrite.get()
        existing = [str(C.RAW_DIR/Path(p).name) for p in files if (C.RAW_DIR/Path(p).name).exists()]
        if existing and overwrite:
            if not messagebox.askyesno('确认替换指定资料','以下原文件将移入回收站，再导入新文件：\n\n'+'\n'.join(existing),parent=self):return
        self.importing = True
        self.import_button.set_enabled(False)
        def done(result):
            self.importing = False
            self.overwrite.set(False)
            self.import_button.set_enabled(True)
            self.training_files.update(str(C.RAW_DIR/Path(p).resolve().name) for p in files)
            self.last_raw = None
            self.say(result)
            self.refresh()
        def failed(text):
            self.importing = False
            self.import_button.set_enabled(True)
            self.show_error(text)
        self.submit(lambda:self.manager.import_local_files(files,overwrite),done,'正在复制所选文本文件…',on_error=failed)

    def preview_data(self):
        selected = self.data_tree.selection()
        if len(selected)!=1:raise ValueError('请选择一个要预览的文本文件')
        path = inside(selected[0],C.RAW_DIR,{'.txt','.jsonl'})
        with path.open('r',encoding=C.TEXT_ENCODING,errors='replace') as source:
            text = source.read(16000)
            truncated = bool(source.read(1))
        window = tk.Toplevel(self)
        window.title('资料预览 · '+path.name)
        window.geometry('850x600')
        window.configure(bg=WHITE)
        label(window,path.name,size=14,bold=True).pack(anchor='w',padx=20,pady=(18,6))
        label(window,str(path),size=8,color=MUTED,wraplength=800).pack(anchor='w',padx=20,pady=(0,12))
        content = text_box(window,height=22)
        set_text(content,text+('\n\n……预览仅显示前 16000 个字符，训练会读取完整文件。' if truncated else ''))

    def start_task(self,operation):
        dataset = self.selected_dataset() if operation in ('clean','tokenizer','cache','prepare') else None
        options = self.options() if operation in ('clean','tokenizer','cache','prepare') else None
        self.submit(lambda:self.manager.start(operation,options=options,dataset=dataset),self.task_started,'正在提交'+OPS[operation]+'任务…')

    def task_started(self,result):
        state = self.manager.status()
        if state.get('operation') == 'train' and state.get('state') in ('queued','running'):
            self.pending_selection = self.manager.job
        self.say(result)
        self.refresh()

    def options(self):
        values = {}
        for key in TRAIN_KEYS:
            raw = self.fields[key].get()
            try:
                values[key] = raw if key in BOOL_KEYS else (int(raw) if key in INT_KEYS else float(raw))
            except ValueError as exc:
                raise ValueError(FIELD_LABELS[key]+' 的格式不正确') from exc
        return train_options(values)

    def start_new(self):
        if self.train_mode.get() == 'sft':
            item = self.sft_sets.get(self.sft_choice.get())
            base = self.sft_base_path()
            if not item:
                raise ValueError('请先导入问答文件，或选择一个已准备好的问答集')
            options = self.options()
            name = safe_name(self.experiment_name.get(),default='问答模型')
            self.submit(lambda:self.manager.start('train',options,dataset=item['path'],
                        experiment_name=name,base_checkpoint=base),self.task_started,'正在创建独立问答微调实验…')
            return
        if self.policy.get()=='从所选模型续训':
            self.resume_selected()
            return
        options = self.options()
        dataset = self.selected_dataset()
        name = safe_name(self.experiment_name.get())
        options['RESUME_TRAINING'] = False
        def start():
            self.show_page('training')
            self.submit(lambda:self.manager.start('train',options,dataset=dataset,experiment_name=name),self.task_started,'正在创建新的独立训练实验…')
        if self.policy.get()=='删除指定旧模型后新建':
            from gui_worker import ensure_fresh_data
            target = self.selected_path()
            def prepare():
                ensure_fresh_data(dataset)
                return self.manager.prepare_delete('model',target)
            self.submit(prepare,lambda ticket:self.confirm_ticket(ticket,after=start),'正在检查指定旧模型与训练资料…')
        else:start()

    resume_options = staticmethod(resume_options)

    def _put_options(self,options):
        for key,value in options.items():self.fields[key].set(value if key in BOOL_KEYS else str(value))

    def read_resume(self):
        path = self.selected_path()
        def done(info):
            self.set_resume_context(info)
            self.say('已读取原训练参数；严格续训会保留原始优化轨迹与数据要求。')
        self.submit(lambda:inspect_checkpoint(path,use_cache=False),done,'正在读取完整恢复参数…')

    def set_resume_context(self,info):
        options = self.resume_options(info)
        data = checkpoint_dataset(info)
        self.train_mode.set(info.get('task','pretrain'))
        self.switch_mode()
        self._put_options(options)
        if self.train_mode.get() == 'sft':
            self.sft_choice.set(self.dataset_title(dataset_info(data)))
            self.update_sft_status()
        else:
            self.chosen_dataset_path = str(data) if data else 'legacy'
            self.dataset_choice.set(self.dataset_title(dataset_info(data)))
        return options

    def resume_selected(self):
        path = self.selected_path()
        self.show_page('training')
        def checked(info):
            options = self.set_resume_context(info)
            name = safe_name(self.experiment_name.get())
            self.say('续训将沿用该保存点的原始数据集；不同语料请创建新训练。')
            self.submit(lambda:self.manager.start('train',options,path,experiment_name=name),self.task_started,'正在创建独立续训分支…')
        self.submit(lambda:inspect_checkpoint(path,use_cache=False),checked,'正在核对保存点与恢复参数…')

    def stop_training(self):
        self.submit(self.manager.stop_training,self.say,'正在请求安全停止…')

    def delete_selected(self,kind):
        if kind=='model':target=self.selected_path()
        else:
            selected = self.data_tree.selection()
            if len(selected)!=1:raise ValueError('请一次选择一个文件，逐个核对后移入回收站')
            target = selected[0]
        self.submit(lambda:self.manager.prepare_delete(kind,target),self.confirm_ticket,'正在读取删除目标的实际文件信息…')

    def confirm_ticket(self,ticket,after=None):
        dialog = tk.Toplevel(self)
        dialog.title('核对文件并二次确认')
        dialog.configure(bg=WHITE)
        dialog.geometry('730x370')
        dialog.transient(self)
        dialog.grab_set()
        label(dialog,'将指定文件移入可恢复回收站',size=15,bold=True).pack(anchor='w',padx=24,pady=(23,15))
        label(dialog,ticket['path'],size=10,wraplength=675,justify='left').pack(anchor='w',padx=24)
        label(dialog,'大小：'+pretty_size(ticket['size'])+'\n\nSHA256：'+ticket['sha256'],size=9,color=MUTED,wraplength=675,justify='left').pack(anchor='w',padx=24,pady=16)
        confirmed = tk.BooleanVar(self,False)
        def accept():
            if not confirmed.get():return
            dialog.destroy()
            def finished(result):
                self.say(result)
                self.refresh()
                if after:after()
            self.submit(lambda:self.manager.trash(ticket,True),finished,'正在移入回收站…')
        confirm = Button(dialog,'确认移入回收站',accept,kind='danger',width=180)
        confirm.set_enabled(False)
        ttk.Checkbutton(dialog,text='我已核对完整路径，确认只移动上述文件',variable=confirmed,
            command=lambda:confirm.set_enabled(confirmed.get())).pack(anchor='w',padx=24,pady=(0,15))
        confirm.pack(anchor='e',padx=24)

    def restore_selected(self):
        receipt = self.trash_paths.get(self.trash_choice.get())
        if not receipt:raise ValueError('请先选择回收站记录')
        self.submit(lambda:self.manager.restore(receipt),self.task_started,'正在恢复文件…')

    def load_selected(self):
        path = self.selected_path()
        device = self.device_value()
        def done(info):
            self.say('已加载模型：'+info['relative'])
            self.show_page('chat')
        self.submit(lambda:self.manager.select(path,device),done,'正在加载所选权重，窗口可以继续操作…')

    def device_value(self):
        return {'自动':'auto','显卡 CUDA':'cuda','CPU':'cpu'}[self.device.get()]

    def bubble(self,role,text):
        row = tk.Frame(self.chat_body,bg=WHITE)
        row.pack(fill='x',pady=9)
        right = role=='user'
        frame = tk.Frame(row,bg=PALE if right else '#F4F6FA',padx=15,pady=12)
        frame.pack(side='right' if right else 'left',padx=(70,3) if right else (3,70))
        label(frame,'你' if right else 'MiniChineseGPT',size=8,bold=True,color=BLUE if right else MUTED).pack(anchor='w',pady=(0,6))
        body = label(frame,text,size=11,color=INK,wraplength=650,justify='left')
        body.pack(anchor='w')
        self.conversation.update_idletasks()
        self.conversation.yview_moveto(1)
        return body

    def conversation_wheel(self,event):
        self.conversation.yview_scroll(-int(event.delta/120),'units')
        return 'break'

    def send_chat(self):
        if self.chat_running:return 'break'
        message = self.message.get('1.0','end-1c').strip()
        if not message:raise ValueError('请输入问题或续写提示词')
        path = self.selected_path()
        values = {k:v.get().strip() for k,v in self.generation.items()}
        try:
            params = (float(values['temp']),int(values['k']),float(values['p']),int(values['maximum']),
                      int(values['seed']) if values['seed'] else None)
        except ValueError as exc:raise ValueError('请检查生成参数的数字格式') from exc
        target = self.device_value()
        past,epoch,session = list(self.history),self.chat_epoch,self.chat_session
        if self.chat_empty.winfo_exists():self.chat_empty.destroy()
        self.bubble('user',message)
        body = self.bubble('assistant','正在加载模型并计算…')
        self.message.delete('1.0','end')
        self.chat_running = True
        self.chat_cancel = threading.Event()
        cancellation = self.chat_cancel
        self.send_button.set_enabled(False)
        self.chat_status.configure(text='正在逐 Token 生成…',fg=BLUE)
        def work():
            answer = ''
            if cancellation.is_set():return answer
            stream = self.manager.chat(path,past,message,params,session,target,False)
            try:
                for answer in stream:
                    self.messages.put(('chat',None,(epoch,body,answer)))
                    if cancellation.is_set():
                        self.manager.stop_chat(session)
                        break
            finally:
                stream.close()
            return answer
        def finished(answer):
            self.chat_running = False
            self.send_button.set_enabled(True)
            if epoch!=self.chat_epoch:return
            self.history.extend([{'role':'user','content':message},{'role':'assistant','content':answer}])
            empty_notice = '已停止，尚未生成正文。' if cancellation.is_set() else '当前 Token 预算未形成可见文字，请增大最大新增 Token 数。'
            if body.winfo_exists():body.configure(text=answer if answer.strip() else empty_notice,fg=INK if answer.strip() else MUTED)
            self.chat_status.configure(text='生成结束 · 仅保留窗口内的本轮上下文',fg=GREEN)
        def failed(text):
            self.chat_running = False
            self.send_button.set_enabled(True)
            if epoch==self.chat_epoch:
                if body.winfo_exists():body.configure(text='本次生成失败：'+text,fg=RED)
                self.chat_status.configure(text='生成失败，请检查权重和参数',fg=RED)
            self.show_error(text)
        self.submit(work,finished,on_error=failed)
        return 'break'

    def stop_chat(self):
        self.chat_cancel.set()
        self.manager.stop_chat(self.chat_session)
        self.chat_status.configure(text='已请求停止，等待当前 Token 计算结束…',fg=MUTED)

    def clear_chat(self):
        self.chat_cancel.set()
        self.manager.stop_chat(self.chat_session)
        self.chat_epoch += 1
        self.chat_session = uuid.uuid4().hex
        self.history = []
        for child in self.chat_body.winfo_children():child.destroy()
        self.message.delete('1.0','end')
        self.chat_status.configure(text='已清空当前会话上下文',fg=MUTED)

    def evaluate_selected(self):
        path,target = self.selected_path(),self.device_value()
        self.submit(lambda:self.manager.start('evaluate',checkpoint=path,device=target),self.task_started,'正在提交真实评估任务…')

    def export_report(self):
        if not self.manager.job or self.snapshot.get('state',{}).get('state')!='completed':
            raise ValueError('请先完成一次真实模型评估')
        source = self.manager.job/'evaluation.json'
        if not source.is_file():raise ValueError('当前任务没有生成评估报告，请先运行模型评估')
        target = filedialog.asksaveasfilename(parent=self,title='保存本次评估报告',
            initialfile='MiniChineseGPT_评估报告.json',defaultextension='.json',filetypes=[('JSON 评估报告','*.json')])
        if target:self.submit(lambda:shutil.copyfile(source,target),lambda _:self.say('报告已保存到：'+target))

    def show_logs(self):
        if self.log_window and self.log_window.winfo_exists():
            self.log_window.lift()
            return
        self.log_window = tk.Toplevel(self)
        self.log_window.title('MiniChineseGPT · 真实后台日志')
        self.log_window.configure(bg=WHITE)
        self.log_window.geometry('1000x620')
        label(self.log_window,'后台任务日志',size=15,bold=True).pack(anchor='w',padx=20,pady=(18,5))
        label(self.log_window,'任务在独立进程执行，日志与异常均来自实际运行结果。',size=9,color=MUTED).pack(anchor='w',padx=20,pady=(0,12))
        self.popup_log = text_box(self.log_window,height=25,dark=True)
        set_text(self.popup_log,self.last_log or '尚无后台任务。',follow=True)

    def close_window(self):
        if self.manager.busy() and self.dialogs:
            state = self.manager.status()
            if state.get('operation')=='train':
                answer = messagebox.askyesnocancel('后台训练正在运行','是否安全停止并保存后关闭？\n\n是：等待当前更新保存后关闭。\n否：只关闭窗口，后台训练继续。\n取消：返回窗口。',parent=self)
                if answer is None:return
                if answer:
                    self.wait_to_close = True
                    self.stop_training()
                    return
            elif not messagebox.askyesno('后台任务仍在运行','关闭窗口后，后台任务会继续运行。是否只关闭窗口？',parent=self):return
        self.destroy_app()

    def destroy_app(self):
        self.chat_cancel.set()
        self.manager.stop_chat(self.chat_session)
        self.alive = False
        self.pool.shutdown(wait=True,cancel_futures=True)
        if self.manager.cache.model is not None:
            self.manager.cache.unload()
        self.destroy()
