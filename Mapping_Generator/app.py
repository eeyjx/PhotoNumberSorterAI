"""AI Mapping Generator: bilingual desktop review and export application."""
from __future__ import annotations
import os, sys, queue, threading, traceback, json, time, uuid
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from PIL import Image, ImageTk, ImageDraw
from mapping_core import valid_identifier as code, ocr_code, conflict_locations, conflict_peers, group_code, sources, read_image, inventory_from_csv, pairs_from_csv, rank, export, evaluate, conflicts, write_csv
from project import Project
from engines import Engines, cloud_read
from recognition_flow import import_and_recognize, recognize_rows, row_ocr_state, pending_unread

VERSION='1.5.0'


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.geometry('1250x820'); self.minsize(980,680)
        self.configure(bg='#edf1f7')
        self.lang='zh';self.project=None;self.busy=False;self.cancel=threading.Event();self.events=queue.Queue()
        self.page_filter=tk.StringVar(value='');self.pending=tk.BooleanVar(value=False)
        self.paddle=tk.BooleanVar(value=True);self.trocr=tk.BooleanVar(value=True);self.auto_ocr=tk.BooleanVar(value=True);self.task_error=False
        self.ocr_stats=tk.StringVar(value="")
        self.code_input=tk.StringVar();self.group_input=tk.StringVar();self.progress=tk.DoubleVar(value=0)
        self.status=tk.StringVar(value='');self.stats=tk.StringVar(value='');self.selected=None
        self.source_input=tk.StringVar(value='');self.task_stage='idle';self._preview_id=None;self._preview_signature=None;self._baseline=('', '');self._logs=[];self._last_refresh=0.;self._needs_refresh=False
        self.styles();self.build();self.after(80,self.poll)
        self.protocol('WM_DELETE_WINDOW',self.close)

    def t(self,zh,en): return zh if self.lang=='zh' else en

    def styles(self):
        st=ttk.Style(self);st.theme_use('clam')
        st.configure('.',font=('Segoe UI',10),background='#edf1f7',foreground='#23354a')
        st.configure('TFrame',background='#edf1f7');st.configure('Card.TFrame',background='white')
        st.configure('Card.TLabel',background='white');st.configure('Heading.TLabel',font=('Segoe UI',19,'bold'),foreground='#153452')
        st.configure('Sub.TLabel',foreground='#61748b',font=('Segoe UI',10))
        st.configure('Stat.TLabel',font=('Segoe UI',11,'bold'),foreground='#194b82',background='white')
        st.configure('TButton',padding=(9,7),background='#ffffff');st.map('TButton',background=[('active','#dbe8f7')])
        st.configure('Primary.TButton',background='#175a9c',foreground='white',font=('Segoe UI',10,'bold'));st.map('Primary.TButton',background=[('active','#104779'),('disabled','#91a5b9')])
        st.configure('Treeview',background='white',fieldbackground='white',rowheight=28,borderwidth=0)
        st.configure('Treeview.Heading',background='#e2eaf4',font=('Segoe UI',10,'bold'))
        st.map('Treeview',background=[('selected','#d0e5fc')],foreground=[('selected','#173554')])
        st.configure('Horizontal.TProgressbar',background='#2375ba',troughcolor='#dfe7f0')

    def button(self,parent,zh,en,cmd,primary=False):
        b=ttk.Button(parent,text=self.t(zh,en),command=cmd,style='Primary.TButton' if primary else 'TButton');b.pack(side='left',padx=(0,6),pady=3);return b

    def build(self):
        for w in self.winfo_children(): w.destroy()
        self._preview_id=None;self._preview_signature=None
        self.title(self.t('AI Mapping Generator · 智能编号映射生成器','AI Mapping Generator')+'  '+VERSION)
        root=ttk.Frame(self,padding=16);root.pack(fill='both',expand=True)
        top=ttk.Frame(root);top.pack(fill='x')
        ttk.Label(top,text='AI Mapping Generator',style='Heading.TLabel').pack(side='left')
        ttk.Button(top,text='English' if self.lang=='zh' else '中文',command=self.switch).pack(side='right')
        ttk.Label(root,text=self.t('表格裁剪 · 本地手写 OCR · 实拍编号校验 · 人工复核','Table crops · local handwriting OCR · photo inventory · human review'),style='Sub.TLabel').pack(anchor='w',pady=(0,10))
        # A minimal task bar; diagnostic and setup controls remain in Advanced.
        actions=ttk.Frame(root,style='Card.TFrame',padding=10);actions.pack(fill='x')
        self.button(actions,'导入照片目录','Import table folder',self.choose_source)
        self.button(actions,'开始分析','Start analysis',self.start_analysis,True)
        self.button(actions,'导出正式 CSV','Export verified CSV',self.do_export,True)
        adv=ttk.Menubutton(actions,text=self.t('更多','More'));adv.pack(side='right',padx=4)
        menu=tk.Menu(adv,tearoff=False);adv.configure(menu=menu)
        for zh,en,fn in [ ('打开项目','Open project',self.open),('新建项目','New project',self.new),('导入 ZIP / 图片','Import ZIP / image',self.import_zip),('导入已裁剪编号','Import cropped cells',self.import_cells),('扫描实拍挂牌','Scan equipment photos',self.scan_photos),('导入候选 CSV','Import inventory CSV',self.import_inventory),('评估准确率','Evaluate accuracy',self.benchmark),('导出 AI 草稿','Export AI draft',self.draft),('查看冲突详情','Conflict details',self.show_conflicts),('查看日志','View log',self.show_log) ]:
            menu.add_command(label=self.t(zh,en),command=fn)
        menu.add_separator();menu.add_checkbutton(label=self.t('TrOCR 自动复核','TrOCR automatic review'),variable=self.trocr);menu.add_checkbutton(label=self.t('Paddle 自动复核','Paddle automatic review'),variable=self.paddle)
        menu.add_command(label=self.t('重新识别待复核行','Retry pending rows'),command=self.recognize)
        ttk.Label(root,textvariable=self.source_input,style='Sub.TLabel',wraplength=1050).pack(anchor='w',pady=(6,0))
        self.workspace_label=ttk.Label(root,text='',style='Sub.TLabel',wraplength=1050);self.workspace_label.pack(anchor='w')
        bar=ttk.Frame(root,style='Card.TFrame',padding=(10,8));bar.pack(fill='x',pady=8)
        ttk.Label(bar,textvariable=self.stats,style='Stat.TLabel').pack(anchor='w')
        ttk.Label(bar,textvariable=self.ocr_stats,style='Card.TLabel').pack(anchor='w',pady=(3,0))
        work=ttk.Panedwindow(root,orient='horizontal');work.pack(fill='both',expand=True)
        left=ttk.Frame(work,padding=(0,0,6,0));right=ttk.Frame(work,padding=(8,0,0,0));work.add(left,weight=3);work.add(right,weight=2)
        filters=ttk.Frame(left);filters.pack(fill='x')
        ttk.Label(filters,text=self.t('页面','Page')).pack(side='left')
        self.page_combo=ttk.Combobox(filters,state='readonly',width=36);self.page_combo.pack(side='left',padx=6,fill='x',expand=True);self.page_combo.bind('<<ComboboxSelected>>',lambda e:self.select_page())
        ttk.Checkbutton(filters,text=self.t('仅待复核','Pending only'),variable=self.pending,command=self.refresh_rows).pack(side='right')
        tools=ttk.Frame(left);tools.pack(fill='x')
        self.button(tools,'查看整页','View page',lambda:self.grid_dialog('view'))
        self.button(tools,'查看恢复裁剪','View recovery crop',self.view_recovery)
        self.button(tools,'冲突详情','Conflicts',self.show_conflicts)
        extra=ttk.Menubutton(tools,text=self.t('修正页面','Page tools'));extra.pack(side='left',padx=3)
        pm=tk.Menu(extra,tearoff=False);extra.configure(menu=pm)
        for zh,en,fn in [('调整表格 / 分组','Adjust grid / group',lambda:self.grid_dialog('grid')),('补一行','Add cell',lambda:self.grid_dialog('add')),('重裁选中行','Recrop row',lambda:self.grid_dialog('replace')),('确认页面完整','Mark page checked',self.check_page),('重新识别此行','Recognize this row',self.recognize_one),('恢复待复核','Reset row',self.reset_row),('云端复核此裁剪','Cloud review cell',self.cloud)]:pm.add_command(label=self.t(zh,en),command=fn)
        treebox=ttk.Frame(left);treebox.pack(fill='both',expand=True)
        cols=('group','row','suggested','value','status','evidence')
        self.tree=ttk.Treeview(treebox,columns=cols,show='headings',selectmode='browse')
        for c,zh,en,w in zip(cols,['组','行','AI 候选','确认值','状态','校验证据'],['Group','Row','AI suggestion','Verified','Status','Evidence'],[48,42,105,105,90,215]):
            self.tree.heading(c,text=self.t(zh,en));self.tree.column(c,width=w,minwidth=35,stretch=c=='evidence')
        sy=ttk.Scrollbar(treebox,orient='vertical',command=self.tree.yview);self.tree.configure(yscrollcommand=sy.set);sy.pack(side='right',fill='y');self.tree.pack(fill='both',expand=True)
        self.tree.tag_configure('confirmed',foreground='#19703e');self.tree.tag_configure('skipped',foreground='#7a8696');self.tree.tag_configure('conflict',foreground='#b45309')
        self.tree.bind('<<TreeviewSelect>>',self.select_row)
        ttk.Label(right,text=self.t('编号复核工作台','Review workspace'),font=('Segoe UI',13,'bold')).pack(anchor='w')
        self.context=ttk.Label(right,text='',wraplength=450);self.context.pack(anchor='w',pady=4)
        self.preview=tk.Label(right,bg='white',relief='flat',height=1);self.preview.pack(fill='x',pady=5)
        self.detail=tk.Text(right,height=7,wrap='word',font=('Consolas',10),bg='#f8fafc',fg='#23354a',relief='flat',padx=8,pady=6);self.detail.pack(fill='both',expand=True);self.detail.configure(state='disabled')
        form=ttk.Frame(right);form.pack(fill='x',pady=6)
        ttk.Label(form,text=self.t('分组','Group')).grid(row=0,column=0,sticky='w');ttk.Entry(form,textvariable=self.group_input,width=8).grid(row=1,column=0,sticky='ew',padx=(0,10))
        ttk.Label(form,text=self.t('核查后的完整编号','Verified full code')).grid(row=0,column=1,sticky='w');e=ttk.Entry(form,textvariable=self.code_input,font=('Consolas',15));e.grid(row=1,column=1,sticky='ew');form.columnconfigure(1,weight=1);e.bind('<Return>',lambda ev:self.confirm_row())
        buttons=ttk.Frame(right);buttons.pack(fill='x')
        self.button(buttons,'确认并下一行','Confirm & next',self.confirm_row,True);self.button(buttons,'空行 / 非编号','Skip non-code',self.skip_row)
        foot=ttk.Frame(root);foot.pack(fill='x',pady=(8,0));ttk.Progressbar(foot,variable=self.progress,maximum=100).pack(side='left',fill='x',expand=True,padx=(0,8));ttk.Button(foot,text=self.t('停止任务','Stop task'),command=self.cancel.set).pack(side='right');ttk.Label(foot,textvariable=self.status).pack(side='right',padx=8)
        # Keep a compact footer; the diagnostic log is available on demand.
        self.refresh()

    def switch(self):
        # Language changes are UI-only, so they are safe during recognition.
        selected=self.selected;draft=(self.group_input.get(),self.code_input.get());dirty=draft!=self._baseline
        self.lang='en' if self.lang=='zh' else 'zh';self.build()
        if dirty and selected and self.selected==selected:self.group_input.set(draft[0]);self.code_input.set(draft[1])

    def ready(self,need=True):
        if self.busy:
            self.status.set(self.t('识别中：此操作需等待或停止任务；可继续查看与复核。','Working: stop or wait for this action; browsing remains available.'));return False
        if need and self.project is None:
            messagebox.showinfo('Mapping Generator',self.t('请先新建或打开项目。','Create or open a project first.'));return False
        return True

    def choose_source(self):
        if not self.ready(False):return
        path=filedialog.askdirectory(title=self.t('选择手写要求表照片目录','Select handwritten table photo folder'))
        if path:self.source_input.set(path)

    def start_analysis(self):
        if not self.ready(False):return
        path=self.source_input.get().strip()
        if not path:
            if self.project and self.project.rows:self.recognize();return
            self.choose_source();path=self.source_input.get().strip()
        if not path:return
        # Store a new run outside the input tree, with no mandatory project dialog.
        src=Path(path).resolve()
        try:
            base=Path.home()/'Documents'/'AI Mapping Generator Projects';base.mkdir(parents=True,exist_ok=True)
            if self.project and self.project.rows and not messagebox.askyesno('Mapping Generator',self.t('新建任务？当前项目已保存。','Start a new task? The current project is saved.')):return
            dest=base/(time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5]);self.project=Project(dest);self.project.save()
            self.page_filter.set('');self.selected=None;self._preview_id=None;self.source_input.set('');self.refresh();self.run_import(str(src))
        except Exception as ex:messagebox.showerror('Mapping Generator',str(ex))

    def show_log(self):
        win=tk.Toplevel(self);win.title(self.t('运行日志','Run log'));win.geometry('850x500')
        txt=tk.Text(win,wrap='word',font=('Consolas',10));txt.pack(fill='both',expand=True)
        def update_log():
            if not win.winfo_exists():return
            txt.configure(state='normal');txt.delete('1.0','end');txt.insert('end','\n'.join(self._logs[-250:]));txt.configure(state='disabled');txt.see('end')
            win.after(1500,update_log)
        update_log()

    def view_recovery(self):
        r=self.current()
        if not r or not r.rescue_crop:
            self.status.set(self.t('当前行尚无恢复裁剪。','No recovery crop for this row.'));return
        try:
            with Image.open(self.project.file(r.rescue_crop)) as im:
                im=im.convert('RGB');im.thumbnail((850,350));pic=ImageTk.PhotoImage(im)
            win=tk.Toplevel(self);win.title(self.t('原始页面扩大裁剪','Expanded source crop'));label=tk.Label(win,image=pic,bg='white');label.image=pic;label.pack(padx=12,pady=12)
        except OSError as ex:self.status.set(str(ex))

    def log(self,s):
        # Workers persist logs; Tk only receives a small event, never performs per-line disk IO.
        text=str(s)
        if self.project:
            try:
                with self.project.file('run_log.txt').open('a',encoding='utf8') as f:f.write(text+'\n')
            except OSError:pass
        self.events.put(('log',text))

    def run(self,fn):
        if not self.ready():return
        self.busy=True;self.task_stage='working';self.task_error=False;self.cancel.clear();self.progress.set(0);self.status.set(self.t('处理中…','Working…'))
        def worker():
            try:fn()
            except Exception:
                err=traceback.format_exc();self.log(err);self.events.put(('error',err))
            finally:self.events.put(('done',None))
        threading.Thread(target=worker,daemon=True,name='mapping-worker').start()

    def poll(self):
        # Drain bounded work per tick; never let a burst of OCR messages starve Tk.
        end=time.monotonic()+.012
        for _ in range(60):
            if time.monotonic()>end:break
            try:kind,v=self.events.get_nowait()
            except queue.Empty:break
            if kind in ('log','error'):
                self._logs.append(v);self._logs=self._logs[-500:]
                if kind=='error':self.task_error=True;self.status.set(self.t('任务异常，查看日志','Task failed; see log'))
            elif kind=='progress':self.progress.set(v)
            elif kind=='stage':
                self.task_stage=v;self.progress.set(0);self._needs_refresh=True
                self.status.set(self.t('正在导入并裁剪…','Importing and cropping…') if v=='import' else self.t('正在识别编号…','Recognizing codes…'))
            elif kind=='ocr_progress':
                n,total=v;self.progress.set(100*n/max(1,total));self.status.set(self.t(f'编号识别 {n}/{total}',f'OCR {n}/{total}'));self._needs_refresh=True
            elif kind=='done':
                self.busy=False;self.task_stage='idle';self._needs_refresh=True
                self.status.set(self.t('任务异常，查看日志','Task failed; see log') if self.task_error else self.t('已停止' if self.cancel.is_set() else '就绪','Stopped' if self.cancel.is_set() else 'Ready'))
        now=time.monotonic()
        # During import show completed pages periodically; preserve the selected cell and editor.
        if self.task_stage=='import' and now-self._last_refresh>1.2:self._needs_refresh=True
        if self._needs_refresh and (not self.busy or now-self._last_refresh>.35):
            self._needs_refresh=False;self._last_refresh=now;self.refresh()
        self.after(70,self.poll)

    def new(self):
        if not self.ready(False):return
        p=filedialog.askdirectory(title=self.t('选择空项目目录','Choose an empty project folder'))
        if not p:return
        if any(Path(p).iterdir()):messagebox.showerror('Mapping Generator',self.t('请选择空目录，避免覆盖已有项目。','Use an empty folder to avoid overwriting a project.'));return
        self.source_input.set('');self.project=Project(p);self.project.save();self.page_filter.set('');self.selected=None;self.refresh()

    def open(self):
        if not self.ready(False):return
        p=filedialog.askopenfilename(filetypes=[('Project JSON','project.json'),('JSON','*.json')])
        if not p:return
        try:
            self.source_input.set('');self.project=Project.load(p);self.page_filter.set('');self.selected=None;self.refresh()
            unread=pending_unread(self.project)
            if self.auto_ocr.get() and unread:
                self.run_ocr(unread)
        except Exception as ex:messagebox.showerror('Mapping Generator',str(ex))

    def import_zip(self):
        if not self.ready(False):return
        p=filedialog.askopenfilename(filetypes=[('ZIP / image','*.zip *.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp'),('All files','*.*')])
        if p:self.source_input.set(p)
    def import_folder(self):
        if self.ready():self.import_path(filedialog.askdirectory())
    def import_path(self,p):
        if p:self.run_import(p)

    def run_import(self,p,importer=None):
        # Read Tk variables on the UI thread, before starting the worker.
        auto,paddle,trocr=self.auto_ocr.get(),self.paddle.get(),self.trocr.get()
        self.run(lambda:import_and_recognize(self.project,p,auto=auto,use_paddle=paddle,use_trocr=trocr,
            log=self.log,stop=self.cancel.is_set,stage=lambda s:self.events.put(('stage',s)),
            progress=lambda n,t:self.events.put(('ocr_progress',(n,t))),importer=importer))

    def import_cells(self):
        if not self.ready():return
        p=filedialog.askdirectory(title=self.t('已裁剪编号目录（按 004 等分组）','Cropped cells (group subfolders such as 004)'))
        if not p:return
        def task():
            import uuid
            for name,ref in sources(p):
                if self.cancel.is_set():break
                from mapping_core import identify,Row
                g,side=identify(name);pid=uuid.uuid4().hex[:12];rel=f'pages/{pid}.png'
                im=read_image(ref);im.save(self.project.file(rel))
                self.project.pages.append(dict(id=pid,group=g,side=side,source=name,image=rel,box=None,count=0,quality=0,checked=False))
                self.project.set_grid(pid,(0,0,im.width,im.height),1,g,side)
                self.log(name)
            self.project.save()
        self.run_import(p,task)

    def import_inventory(self):
        if not self.ready():return
        p=filedialog.askopenfilename(filetypes=[('CSV','*.csv')]);
        if not p:return
        try:self.project.inventory.update(inventory_from_csv(p));self.project.rerank();self.refresh();self.log(f'Inventory: {len(self.project.inventory)} codes; group assignments not imported.')
        except Exception as ex:messagebox.showerror('Mapping Generator',str(ex))

    def scan_photos(self):
        if not self.ready():return
        p=filedialog.askdirectory(title=self.t('选择实际设备照片文件夹','Choose actual equipment photo folder'))
        if not p:return
        def task():
            eng=Engines(self.log);files=sources(p)
            for i,(name,ref) in enumerate(files,1):
                if self.cancel.is_set():break
                try:
                    hits,ev=eng.read_photo(read_image(ref));status='unique' if len(hits)==1 else 'ambiguous' if hits else 'no code'
                    if len(hits)==1:self.project.inventory.add(hits[0])
                    self.project.photo_audit.append(dict(source=name,status=status,candidates=' / '.join(hits),raw=json.dumps(ev,ensure_ascii=False)))
                    self.log(f'{i}/{len(files)} {name}: {hits} [{status}]')
                except Exception as ex:
                    self.project.photo_audit.append(dict(source=name,status='error',candidates='',raw=str(ex)));self.log(str(ex))
                    if 'RapidOCR' in eng.failed:break
                self.events.put(('progress',100*i/max(1,len(files))))
                if i%10==0:self.project.save()
            self.project.rerank();write_csv(self.project.file('photo_inventory.csv'),['code'],[{'code':c} for c in sorted(self.project.inventory)])
            write_csv(self.project.file('photo_inventory_audit.csv'),['source','status','candidates','raw'],self.project.photo_audit)
        self.run(task)

    def recognize(self):
        if self.ready():self.run_ocr([r for r in self.project.rows if r.status=='pending'])
    def recognize_one(self):
        if self.ready():
            r=self.current()
            if r and r.status=='pending':self.run_ocr([r])
    def run_ocr(self,rows):
        if not rows: return
        paddle,trocr=self.paddle.get(),self.trocr.get()
        def task():
            self.events.put(('stage','ocr'))
            recognize_rows(self.project,rows,paddle,trocr,log=self.log,stop=self.cancel.is_set,
                progress=lambda n,t:self.events.put(('ocr_progress',(n,t))))
        self.run(task)

    def cloud(self):
        if not self.ready():return
        r=self.current()
        if not r or r.status!='pending':return
        if not messagebox.askyesno('Cloud review',self.t('仅将当前裁剪图发送到 OpenAI API，可能收费。确认已取得资料上传授权？','Send only this crop to OpenAI API (charges may apply). Do you have authorization to upload it?')):return
        model=simpledialog.askstring('Model',self.t('输入账户可用的视觉模型名称','Enter a vision-capable model available to your API account'),initialvalue='gpt-4.1-mini',parent=self)
        if not model:return
        def task():
            with Image.open(self.project.file(r.crop)) as im: c=cloud_read(im,model.strip())
            r.candidates.append(c);rank(r,self.project.inventory)
            if r.suggested:r.ocr_state='done';r.ocr_error=''
            self.project.save();self.log('Cloud review: '+c['raw'])
        self.run(task)

    def current(self):return next((r for r in self.project.rows if r.id==self.selected),None) if self.project else None
    def select_page(self):
        idx=self.page_combo.current();self.page_filter.set(self.page_ids[idx] if idx>=0 else '');self.refresh_rows()
    def refresh(self):
        self.workspace_label.configure(text=(self.t('工作目录：','Workspace: ')+str(self.project.folder)) if self.project else '')
        self.page_ids=[''];names=[self.t('全部页面','All pages')]
        if self.project:
            for p in self.project.pages:
                self.page_ids.append(p['id']);names.append(('✓ ' if p.get('checked') else '')+p['group']+' / '+p['source'][-50:])
            self.page_combo['values']=names
            self.page_combo.current(self.page_ids.index(self.page_filter.get()) if self.page_filter.get() in self.page_ids else 0)
        else:self.page_combo['values']=names;self.page_combo.current(0)
        self.refresh_rows()

    def refresh_rows(self):
        existing=set(self.tree.get_children());visible=set()
        if not self.project:
            for item in existing:self.tree.delete(item)
            self.clear_preview()
            self.stats.set(self.t('请新建或打开项目','Create or open a project'));self.ocr_stats.set('');return
        rows=list(self.project.rows);self._conflict_index=conflict_locations(rows)
        bad={k:rs for k,rs in self._conflict_index.items() if len({r.group for r in rs})>1}
        checked=sum(bool(p.get('checked')) for p in self.project.pages);confirmed=sum(r.status=='confirmed' for r in rows);pending=sum(r.status=='pending' for r in rows)
        self.stats.set(self.t(f'页面 {checked}/{len(self.project.pages)} 已核查  ·  编号候选库 {len(self.project.inventory)}  ·  已确认 {confirmed}  ·  待复核 {pending}  ·  冲突 {len(bad)}',f'Pages checked {checked}/{len(self.project.pages)}  ·  Inventory {len(self.project.inventory)}  ·  Confirmed {confirmed}  ·  Pending {pending}  ·  Conflicts {len(bad)}'))
        suggested=sum(bool(r.suggested) for r in rows)
        new=sum(row_ocr_state(r)=='new' and r.status=='pending' for r in rows)
        empty=sum(row_ocr_state(r)=='done' and not r.suggested and r.status=='pending' for r in rows)
        errors=sum(row_ocr_state(r)=='error' for r in rows)
        self.ocr_stats.set(self.t(f'AI候选 {suggested}  ·  未识别 {new}  ·  无有效编号 {empty}  ·  异常 {errors}',f'AI suggestions {suggested}  ·  Unread {new}  ·  No code {empty}  ·  Errors {errors}'))
        pages={p['id']:i for i,p in enumerate(self.project.pages)}
        for r in sorted(rows,key=lambda r:(pages.get(r.page_id,0),r.row)):
            if self.page_filter.get() and r.page_id!=self.page_filter.get():continue
            if self.pending.get() and r.status!='pending':continue
            state={'pending':self.t('待复核','Pending'),'confirmed':self.t('已确认','Confirmed'),'skipped':self.t('已跳过','Skipped')}[r.status]
            if r.status=='pending':
                state=self.t('引擎/裁剪异常','OCR error') if row_ocr_state(r)=='error' else self.t('AI待核查','AI to review') if r.suggested else self.t('无有效编号','No valid code') if row_ocr_state(r)=='done' else self.t('尚未识别','Not recognized yet')
            if r.warning and r.status=='pending' and r.suggested:state=self.t('疑难 / 请复核','Review required')
            peers=conflict_peers(r,self._conflict_index)
            tag='conflict' if peers else r.status
            if peers:state+=' / '+self.t('冲突','Conflict') if any(x.group!=r.group for x in peers) else ' / '+self.t('组内重复','Duplicate')
            display=r.suggested if code(r.suggested) else self.t('待人工录入','Manual entry required') if row_ocr_state(r) in ('done','error') and r.status=='pending' else '—'
            evidence=r.evidence+(' | '+self.t('关联：','Related: ')+', '.join(f'{x.group}/{Path(x.source).name} #{x.row}' for x in peers) if peers else '')
            values=(r.group,r.row,display,r.value,state,evidence);visible.add(r.id)
            if r.id in existing:
                if tuple(map(str,self.tree.item(r.id,'values')))!=tuple(map(str,values)) or tuple(self.tree.item(r.id,'tags'))!=(tag,):self.tree.item(r.id,values=values,tags=(tag,))
            else:self.tree.insert('','end',iid=r.id,values=values,tags=(tag,))
        for item in existing-visible:self.tree.delete(item)
        if self.selected and self.tree.exists(self.selected):
            if self.tree.selection()!=(self.selected,):self.tree.selection_set(self.selected)
            self.show_row(preserve=True)
        else:
            items=self.tree.get_children()
            self.selected=items[0] if items else None
            if self.selected:self.tree.selection_set(self.selected);self.show_row()
            else:self.clear_preview()

    def clear_preview(self):
        self.preview.configure(image='',text=self.t('选择一个编号行','Select a code row'),height=5);self.context.configure(text='');self.code_input.set('');self.group_input.set('');self.detail.configure(state='normal');self.detail.delete('1.0','end');self.detail.configure(state='disabled')
    def select_row(self,event=None):
        sel=self.tree.selection()
        if sel and sel[0]!=self.selected:self.selected=sel[0];self.show_row()
    def show_row(self,preserve=False):
        r=self.current()
        if not r:return
        same=self._preview_id==r.id
        peers=conflict_peers(r,getattr(self,'_conflict_index',{}))
        signature=(r.id,r.crop,r.rescue_crop,r.suggested,r.value,r.status,r.evidence,r.ocr_error,len(r.candidates),tuple((x.id,x.group,x.status) for x in peers))
        if preserve and same and signature==self._preview_signature:return
        dirty=preserve and same and (self.group_input.get(),self.code_input.get())!=self._baseline
        self._preview_id=r.id;self._preview_signature=signature
        self.context.configure(text=f'{r.source}  |  {self.t("裁剪行","Crop row")} {r.row}  |  {r.side}')
        try:
            with Image.open(self.project.file(r.crop)) as im:
                im=im.convert('RGB');im=im.resize((max(1,int(im.width*min(2.5,430/im.width,155/im.height))),max(1,int(im.height*min(2.5,430/im.width,155/im.height)))),Image.Resampling.LANCZOS)
                self.preview_img=ImageTk.PhotoImage(im)
            self.preview.configure(image=self.preview_img,text='',height=0)
        except OSError:
            self.preview.configure(image='',text=self.t('无法打开裁剪图','Cannot open crop image'),height=5)
        if not dirty:
            self.group_input.set(r.group);self.code_input.set(r.value or code(r.suggested));self._baseline=(r.group,r.value or code(r.suggested))
        details=[self.t('候选（仅供参考）','Candidates (suggestions only)')+': '+', '.join(r.alternatives),r.evidence,r.ocr_error]
        if peers:
            details.append(self.t('冲突 / 重复对应项：','Conflicting / duplicate entries:'))
            details.extend(f'{x.group} | {x.source} | {self.t("裁剪行","Crop row")} {x.row} | {x.value if x.status=="confirmed" else x.suggested}' for x in peers)
        if r.status=='pending' and row_ocr_state(r) in ('done','error') and not code(r.suggested):details.append(self.t('未得到合法编号，请查看原图并录入。','No legal identifier. Inspect the source image and enter the code.'))
        details.extend(f"{c['engine']}: {c['raw']} → {ocr_code(c['raw']) or self.t('无效','INVALID')}  [{c['score']:.3f}]" for c in r.candidates)
        self.detail.configure(state='normal');self.detail.delete('1.0','end');self.detail.insert('1.0','\n'.join(details));self.detail.configure(state='disabled')
    def advance(self):
        ids=self.tree.get_children();nextid=None
        if self.selected in ids:
            i=ids.index(self.selected);nextid=ids[i+1] if i+1<len(ids) else None
        self.selected=nextid;self.project.save();self.refresh_rows()
        if self.selected and self.tree.exists(self.selected):self.tree.see(self.selected)
    def review_ready(self):
        return self.project is not None and (not self.busy or self.task_stage=='ocr')

    def confirm_row(self):
        if not self.review_ready():return
        r=self.current();g=group_code(self.group_input.get());c=code(self.code_input.get())
        if not r:return
        if not g or not c:messagebox.showerror('Mapping Generator',self.t('请输入三位分组及完整编号（纯数字或首位 D，其余为数字）。','Enter a three-digit group and a valid code (digits or D followed by digits).'));return
        if len(c)<4 and c not in self.project.inventory and not messagebox.askyesno('Mapping Generator',self.t('该编号少于四字符，请核对整页是否有数字被裁掉。确认仍然保存？','This code is shorter than four characters. Check the full page for clipped digits. Confirm anyway?')):return
        with self.project.lock:
            r.group=g;r.value=c;r.status='confirmed';self.project.page(r.page_id)['checked']=False
        self.advance()
    def skip_row(self):
        if self.review_ready() and self.current():
            with self.project.lock:
                r=self.current();r.status='skipped';r.value='';self.project.page(r.page_id)['checked']=False
            self.advance()
    def reset_row(self):
        if self.ready() and self.current():
            r=self.current();r.status='pending';r.value='';self.project.page(r.page_id)['checked']=False;self.project.save();self.refresh_rows()

    def chosen_page(self):
        pid=self.page_filter.get() or (self.current().page_id if self.current() else '')
        return self.project.page(pid) if pid else None
    def check_page(self):
        if not self.ready():return
        p=self.chosen_page()
        if not p:return
        if not p['group'] and any(not r.group for r in self.project.rows if r.page_id==p['id']):
            messagebox.showerror('Mapping Generator',self.t('先指定页面分组。','Assign the page group first.'));return
        if any(r.status=='pending' for r in self.project.rows if r.page_id==p['id']):
            messagebox.showinfo('Mapping Generator',self.t('该页仍有待复核行。','This page still has pending rows.'));return
        if messagebox.askyesno('Mapping Generator',self.t('确认已对照原图检查所有编号，无漏行？','Have you checked the full original page for missing or clipped codes?')):
            p['checked']=True;self.project.save();self.refresh()

    def grid_dialog(self,mode):
        if mode=='view':
            if not self.project:return
        elif not self.ready():return
        p=self.chosen_page();r=self.current()
        if not p or (mode=='replace' and (not r or r.page_id!=p['id'])):return
        win=tk.Toplevel(self);win.title(self.t('调整页面区域','Edit page region'));win.transient(self)
        if mode!='view':win.grab_set()
        im=Image.open(self.project.file(p['image'])).convert('RGB')
        factor=min(1.,(self.winfo_screenwidth()-160)/im.width,(self.winfo_screenheight()-250)/im.height,800/im.height)
        sw,sh=max(1,round(im.width*factor)),max(1,round(im.height*factor));tkimg=ImageTk.PhotoImage(im.resize((sw,sh),Image.Resampling.LANCZOS));win.img=tkimg
        ttk.Label(win,text=self.t('拖拽框选完整编号区域；检查全部行，不要包含日期/印刷编号。','Drag the full handwritten-code band; exclude dates and printed identifiers.')).pack(pady=5)
        canvas=tk.Canvas(win,width=sw,height=sh,highlightthickness=0,cursor='crosshair');canvas.pack();canvas.create_image(0,0,image=tkimg,anchor='nw')
        g=tk.StringVar(value=p['group']);n=tk.StringVar(value=str(p['count'] or 1));side=tk.StringVar(value=p['side']);box=list(p['box']) if mode in ('grid','view') and p['box'] else None;start=None
        def draw():
            canvas.delete('box')
            if box:
                x1,y1,x2,y2=[a*factor for a in box];canvas.create_rectangle(x1,y1,x2,y2,outline='#16b3ed',width=2,tags='box')
                try:
                    count=int(n.get()) if mode in ('grid','view') else 1
                    for i in range(1,min(200,count)):
                        y=p['boundaries'][i]*factor if mode=='view' and p.get('boundaries') else y1+(y2-y1)*i/count
                        canvas.create_line(x1,y,x2,y,fill='#16b3ed',tags='box')
                except ValueError:pass
        def down(e):
            nonlocal start;start=(e.x,e.y)
        def drag(e):
            nonlocal box
            if start:
                x1,x2=sorted([max(0,min(sw,start[0])),max(0,min(sw,e.x))]);y1,y2=sorted([max(0,min(sh,start[1])),max(0,min(sh,e.y))]);box=[min(im.width,round(x1/factor)),min(im.height,round(y1/factor)),min(im.width,round(x2/factor)),min(im.height,round(y2/factor))];draw()
        if mode=='view':
            draw();ttk.Button(win,text=self.t('关闭','Close'),command=win.destroy).pack(pady=8);return
        canvas.bind('<Button-1>',down);canvas.bind('<B1-Motion>',drag);canvas.bind('<ButtonRelease-1>',drag);n.trace_add('write',lambda *_:draw());draw()
        bar=ttk.Frame(win,padding=8);bar.pack(fill='x');ttk.Label(bar,text=self.t('分组','Group')).pack(side='left');ttk.Entry(bar,textvariable=g,width=7).pack(side='left',padx=5)
        if mode=='grid':
            ttk.Label(bar,text=self.t('行数','Rows')).pack(side='left');ttk.Entry(bar,textvariable=n,width=6).pack(side='left',padx=5);ttk.Combobox(bar,textvariable=side,values=['front','back','unknown'],state='readonly',width=9).pack(side='left')
        def commit():
            try:
                group=group_code(g.get())
                if not box or not group:raise ValueError('Select a region and a valid group')
                if mode=='grid':
                    if any(x.status!='pending' for x in self.project.rows if x.page_id==p['id']) and not messagebox.askyesno('Mapping Generator',self.t('重新切分会清除该页已有复核，继续？','Re-splitting resets all reviews for this page. Continue?'),parent=win):return
                    self.project.set_grid(p['id'],box,int(n.get()),group,side.get())
                else:
                    if mode=='replace' and r.status!='pending' and not messagebox.askyesno('Mapping Generator',self.t('重裁会清除该行核查结果，继续？','Recropping resets this row. Continue?'),parent=win):return
                    self.project.add_crop(p['id'],box,r.id if mode=='replace' else None)
                    target=r if mode=='replace' else self.project.rows[-1];target.group=group;self.project.save()
                self.page_filter.set(p['id']);win.destroy();self.refresh()
                if self.auto_ocr.get():
                    unread=[x for x in pending_unread(self.project) if x.page_id==p['id']]
                    if unread:self.run_ocr(unread)
            except Exception as ex:messagebox.showerror('Mapping Generator',str(ex),parent=win)
        ttk.Button(bar,text=self.t('应用','Apply'),command=commit,style='Primary.TButton').pack(side='right')

    def show_conflicts(self):
        """List exact source rows and jump to a counterpart even during OCR."""
        if not self.project:return
        win=tk.Toplevel(self);win.title(self.t('编号冲突与重复详情','Code conflicts and duplicates'));win.geometry('920x430')
        ttk.Label(win,text=self.t('双击任意记录跳转到对应原图编号行；AI 候选与已确认记录均纳入检查。','Double-click an entry to jump to its crop. AI suggestions and confirmed records are included.'),wraplength=860).pack(anchor='w',padx=12,pady=8)
        cols=('code','group','source','row','status','kind')
        frame=ttk.Frame(win);frame.pack(fill='both',expand=True,padx=12,pady=4)
        tree=ttk.Treeview(frame,columns=cols,show='headings')
        for col,zh,en,w in zip(cols,['编号','组','来源图片','裁剪行','状态','类型'],['Code','Group','Source image','Crop row','Status','Type'],[90,60,320,75,95,140]):
            tree.heading(col,text=self.t(zh,en));tree.column(col,width=w,stretch=col=='source')
        sb=ttk.Scrollbar(frame,orient='vertical',command=tree.yview);tree.configure(yscrollcommand=sb.set)
        tree.pack(side='left',fill='both',expand=True);sb.pack(side='right',fill='y')
        def reload():
            tree.delete(*tree.get_children())
            for k,rs in sorted(conflict_locations(list(self.project.rows)).items()):
                cross=len({r.group for r in rs})>1
                for r in rs:tree.insert('','end',iid=r.id,values=(k,r.group,r.source,r.row,self.t('已确认','Confirmed') if r.status=='confirmed' else self.t('AI候选','AI suggestion'),self.t('跨组冲突','Cross-group') if cross else self.t('组内重复','Same group')))
        def jump(event=None):
            sel=tree.selection()
            if not sel:return
            self.page_filter.set('');self.pending.set(False);self.selected=sel[0];self.refresh()
            if self.tree.exists(self.selected):self.tree.see(self.selected)
            win.destroy()
        tree.bind('<Double-1>',jump);reload()
        bar=ttk.Frame(win);bar.pack(fill='x',padx=12,pady=8)
        self.button(bar,'刷新','Refresh',reload);self.button(bar,'跳转到选中项','Go to selected',jump,True)
        ttk.Label(bar,text=self.t('无记录表示当前没有冲突或重复。','An empty list means no current duplicates or conflicts.')).pack(side='left')

    def draft(self):
        if not self.ready():return
        p=filedialog.asksaveasfilename(defaultextension='.csv',initialfile='AI_draft_UNVERIFIED.csv',filetypes=[('CSV','*.csv')])
        if not p:return
        write_csv(p,['group','code','source','row','review_required','enabled','recognition_status','raw_candidates'],[dict(group=r.group,code=code(r.suggested),source=r.source,row=r.row,review_required='Y',enabled='N',recognition_status='candidate' if code(r.suggested) else 'manual_entry_required',raw_candidates=json.dumps(r.candidates,ensure_ascii=False)) for r in self.project.rows])
        messagebox.showinfo('Mapping Generator',self.t('草稿未核查，不应用于正式分类。','Draft is unverified; do not use it for production sorting.'))

    def benchmark(self):
        if not self.ready():return
        p=filedialog.askopenfilename(filetypes=[('CSV','*.csv')]);
        if not p:return
        try:
            result=evaluate(self.project.rows,pairs_from_csv(p));self.project.file('evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
            s=result['suggested'];v=result['confirmed'];messagebox.showinfo('Evaluation',f"AI suggestions: {s['correct']}/{s['truth']} recall = {s['recall']:.1%}, precision = {s['precision']:.1%}\nVerified: {v['correct']}/{v['truth']} recall = {v['recall']:.1%}, precision = {v['precision']:.1%}\nDetails: evaluation.json")
        except Exception as ex:messagebox.showerror('Mapping Generator',str(ex))
    def do_export(self):
        if not self.ready():return
        unresolved=[r for r in self.project.rows if (r.status=='pending' and not code(r.suggested)) or (r.status=='confirmed' and (not r.value or code(r.value)!=r.value))]
        if unresolved:
            r=unresolved[0];self.page_filter.set('');self.pending.set(False);self.selected=r.id;self.refresh();self.tree.see(r.id)
            messagebox.showwarning('Mapping Generator',self.t(f'仍有 {len(unresolved)} 行无合法编号或历史确认值不符合新规则。请核对原图并修正（确无编号才可跳过）。已定位第一项。',f'{len(unresolved)} rows need a valid code or correction of a legacy value. Review the source; skip only actual non-code rows. First row selected.'));return
        pending=sum(r.status=='pending' for r in self.project.rows);unchecked=sum(not p.get('checked') for p in self.project.pages)
        if not any(r.status=='confirmed' for r in self.project.rows):messagebox.showerror('Mapping Generator',self.t('没有已人工确认的编号。','No manually confirmed codes.'));return
        if (pending or unchecked) and not messagebox.askyesno('Mapping Generator',self.t(f'还有 {pending} 行待复核、{unchecked} 页未确认完整。仅导出已确认编号，可能不完整。继续？',f'{pending} pending rows and {unchecked} unchecked pages. Export confirmed entries only (may be incomplete)?')):return
        p=filedialog.askdirectory(title=self.t('选择导出目录','Choose export directory'))
        if not p:return
        if any((Path(p)/n).exists() for n in ('编号映射.csv','conflicts.csv','review_audit.csv')) and not messagebox.askyesno('Mapping Generator',self.t('目标目录已存在导出文件，确认覆盖？','Export files already exist. Overwrite them?')):return
        try:
            count,bad=export(p,self.project.rows);messagebox.showinfo('Mapping Generator',self.t(f'已导出 {count} 条；{len(bad)} 个跨组冲突已排除。\n{p}',f'Exported {count} mappings; {len(bad)} conflicting codes excluded.\n{p}'))
        except Exception as ex:messagebox.showerror('Mapping Generator',str(ex))
    def close(self):
        if self.busy:messagebox.showinfo('Mapping Generator',self.t('请先停止任务并等当前批次完成。','Stop the task and let the current batch finish first.'));return
        self.destroy()


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    App().mainloop()
