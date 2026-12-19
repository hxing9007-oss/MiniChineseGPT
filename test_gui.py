"""自动化集成测试：直接运行。本机临时项目真实计算，绝不覆盖用户语料和权重。"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ORIGINAL = Path(__file__).resolve().parent


class GuiIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project = Path(sys.argv[sys.argv.index('--project')+1])
        sys.path.insert(0,str(cls.project))
        import config as C
        import torch
        torch.set_num_threads(2)
        os.environ['OMP_NUM_THREADS']='2'
        os.environ['MKL_NUM_THREADS']='2'
        import gui_backend as B
        import gui_common as G
        cls.C, cls.B, cls.G = C, B, G
        cls.manager = B.Manager()
        cls.options = G.train_options()
        cls.original_config = (cls.project/'config.py').read_bytes()

    def wait(self, timeout=240):
        end = time.monotonic()+timeout
        while time.monotonic()<end:
            state = self.manager.status()
            if state.get('state') in ('completed','failed','stopped') and self.manager.process.poll() is not None:
                self.assertNotEqual(state['state'],'failed',self.manager.logs())
                return state
            time.sleep(.025)
        self.fail('后台任务未在测试期限内退出：'+self.manager.logs())

    def test_01_import_validation_and_lock(self):
        B,G = self.B,self.G
        from unittest.mock import patch
        with patch.object(Path,'read_text',side_effect=[PermissionError(),PermissionError(),'{"state":"running"}']):
            self.assertEqual(G.read_json('transient-status.json'),{'state':'running'})
        from prepare_data import make_demo
        source = make_demo()
        upload = G.UPLOAD_ROOT/'中文样例.txt'
        upload.write_text(source.read_text(encoding='utf-8'),encoding='utf-8')
        self.manager.import_files([str(upload)])
        with self.assertRaises(ValueError):
            self.manager.import_files([str(upload)])
        for name in ('../bad.txt','..\\bad.txt','CON.txt','evil.py','a:b.txt'):
            with self.assertRaises(ValueError): G.filename(name)
        with self.assertRaises(ValueError): self.manager.import_files([str(source)])
        second = G.UPLOAD_ROOT/'补充.jsonl'
        second.write_text(json.dumps({'text':'在真实的训练过程中，程序需要保存参数、优化器和随机状态，才能在中断后正确继续。'},ensure_ascii=False)+'\n',encoding='utf-8')
        self.manager.import_files([str(second)])
        self.assertEqual(len(B.raw_table()),2)
        with G.project_lock():
            blocked = subprocess.run([sys.executable,'-B','-X','utf8','-c','from gui_common import project_lock;\nwith project_lock(): print("unexpected")'],cwd=self.project,capture_output=True)
            self.assertNotEqual(blocked.returncode,0)
            self.assertIn('项目已有'.encode(),blocked.stderr)
            cli=subprocess.run([sys.executable,'-B','-X','utf8',str(self.project/'prepare_data.py')],cwd=self.project,capture_output=True)
            self.assertNotEqual(cli.returncode,0)
            self.assertIn('项目已有'.encode(),cli.stderr)

    def test_02_real_data_pipeline(self):
        self.manager.start('prepare')
        with self.assertRaises(RuntimeError): self.manager.start('prepare')
        with self.assertRaises(RuntimeError): self.manager.import_files([str(self.G.UPLOAD_ROOT/'中文样例.txt')])
        state=self.wait()
        self.assertEqual(state['state'],'completed')
        from prepare_data import load_cache_meta
        meta=load_cache_meta()
        self.assertFalse(meta['demo'])
        self.assertGreater(meta['splits']['train']['tokens'],16)
        self.assertGreater(meta['splits']['val']['tokens'],16)

    def test_03_train_safe_stop_and_resume(self):
        import torch
        if not torch.cuda.is_available(): self.skipTest('CUDA 不可用，不能实际验证正式训练流程')
        self.manager.start('train',self.options)
        end=time.monotonic()+240
        while time.monotonic()<end:
            state=self.manager.status()
            if state.get('state')=='failed':self.fail(self.manager.logs())
            if state.get('metrics',{}).get('step',0)>=1:
                self.manager.stop_training()
                break
            time.sleep(.005)
        stopped=self.wait()
        self.assertEqual(stopped['state'],'stopped',self.manager.logs())
        self.assertGreaterEqual(stopped['step'],1)
        self.assertLess(stopped['step'],self.options['MAX_STEPS'])
        checkpoint=Path(stopped['latest_checkpoint'])
        old_best=Path(stopped['best_checkpoint'])
        old_best_hash=self.B.digest(old_best)
        cls=type(self)
        cls.stopped_checkpoint=checkpoint
        cls.stopped_hash=self.B.digest(checkpoint)
        state=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.assertEqual(state['step'],stopped['step'])
        self.assertTrue(state['optimizer']['state'])
        self.assertEqual(stopped['saved_step'],stopped['step'])
        self.manager.start('train',self.options,str(checkpoint))
        resumed=self.wait()
        self.assertEqual(resumed['state'],'completed')
        self.assertEqual(resumed['step'],self.options['MAX_STEPS'])
        self.assertNotEqual(resumed['experiment'],stopped['experiment'])
        self.assertEqual(self.B.digest(checkpoint),cls.stopped_hash)
        self.assertEqual(self.B.digest(old_best),old_best_hash)
        resumed_best=torch.load(Path(resumed['best_checkpoint']),map_location='cpu',weights_only=True)
        with (Path(resumed['experiment'])/'logs'/f"{resumed_best['run_id']}.csv").open(encoding='utf-8',newline='') as stream:
            best_row=next(row for row in csv.DictReader(stream) if int(row['step'])==resumed_best['step'])
        self.assertAlmostEqual(float(best_row['val_loss']),resumed_best['best_val_loss'])
        cls.completed_checkpoint=Path(resumed['latest_checkpoint'])
        original=self.B.digest(cls.completed_checkpoint)
        new_options=dict(self.options,MAX_STEPS=1,WARMUP_STEPS=0)
        self.manager.start('train',new_options)
        fresh=self.wait()
        self.assertNotEqual(fresh['experiment'],resumed['experiment'])
        self.assertEqual(self.B.digest(cls.completed_checkpoint),original)

    def test_04_inference_cache_switch_stream_and_stop(self):
        if not hasattr(self,'completed_checkpoint'):self.skipTest('没有已实际训练的测试权重')
        import torch
        self.manager.select(str(self.stopped_checkpoint),'cpu')
        first=self.manager.cache.model
        saved=first.embedding.token.weight.detach().clone()
        self.manager.select(str(self.stopped_checkpoint),'cpu')
        self.assertIs(first,self.manager.cache.model)
        self.manager.select(str(self.completed_checkpoint),'cpu')
        self.assertIsNot(first,self.manager.cache.model)
        self.assertFalse(torch.equal(saved,self.manager.cache.model.embedding.token.weight))
        replies=list(self.manager.chat(str(self.completed_checkpoint),[],'今天天气很好',(.8,20,.9,12,42),'automated-chat','cpu',True))
        self.assertGreaterEqual(len(replies),1)
        self.assertIsInstance(replies[-1],str)
        self.assertTrue(replies[-1].replace('\ufffd','').strip())
        prompt=self.B.conversation_prompt(self.manager.cache.tokenizer,[{'role':'user','content':'历史'*300}],'新的问题'*100,32)
        self.assertLessEqual(len(self.manager.cache.tokenizer.encode(prompt).ids),32)
        self.assertEqual(self.B.conversation_prompt(self.manager.cache.tokenizer,[],'今天天气很好',32),'今天天气很好')
        stream=self.manager.chat(str(self.completed_checkpoint),[],'学习',(.8,20,.9,100,42),'stop-chat','cpu')
        next(stream)
        self.manager.stop_chat('stop-chat')
        self.assertEqual(list(stream),[])
        self.assertTrue(self.manager.inference.acquire(blocking=False))
        self.manager.inference.release()
        self.assertFalse(list((self.G.GUI_ROOT/'chats').glob('*.jsonl')))
        corrupt=self.C.CHECKPOINT_DIR/'corrupt.pt'
        corrupt.write_bytes(b'invalid checkpoint')
        with self.assertRaises(Exception):self.manager.select(str(corrupt),'cpu')
        corrupt.unlink()

    def test_05_recoverable_deletion_and_boundaries(self):
        if not hasattr(self,'stopped_checkpoint'):self.skipTest('没有已实际训练的测试权重')
        ticket=self.manager.prepare_delete('model',str(self.stopped_checkpoint))
        with self.assertRaises(ValueError):self.manager.trash(ticket,False)
        self.assertTrue(self.stopped_checkpoint.exists())
        with self.assertRaises(ValueError):self.manager.prepare_delete('model',str(self.project/'gpt.py'))
        changed=dict(ticket,size=ticket['size']+1)
        with self.assertRaises(ValueError):self.manager.trash(changed,True)
        self.manager.trash(ticket,True)
        self.assertFalse(self.stopped_checkpoint.exists())
        receipt=next((self.C.CHECKPOINT_DIR/'trash').glob('*/receipt.json'))
        self.manager.restore(str(receipt))
        self.assertEqual(self.B.digest(self.stopped_checkpoint),self.stopped_hash)
        with self.assertRaises((ValueError,FileNotFoundError)):self.manager.restore(str(receipt))
        self.assertEqual((self.project/'config.py').read_bytes(),self.original_config)
        self.assertTrue(self.C.TOKENIZER_PATH.exists())
        self.assertTrue((self.C.CACHE_DIR/'train.bin').exists())

    def test_06_evaluation_and_existing_tests(self):
        if not hasattr(self,'completed_checkpoint'):self.skipTest('没有实际训练的权重')
        self.manager.start('evaluate',checkpoint=str(self.completed_checkpoint),device='cpu')
        state=self.wait()
        self.assertIn('val_loss',state['result'])
        self.assertIn('perplexity',state['result'])
        self.assertTrue((self.manager.job/'evaluation.json').exists())
        self.assertTrue((self.manager.job/'evaluation.png').exists())
        self.manager.start('test')
        state=self.wait()
        self.assertTrue(state['result']['passed'])
        self.assertTrue(state['result']['sft']['passed'])
        self.assertGreater(state['result']['sft']['tests_run'],0)

    def test_07_native_window_import_and_chat(self):
        import gui
        from unittest.mock import patch
        app=gui.launch(manager=self.manager,run=False)
        app.dialogs=False
        app.withdraw()
        def pump(condition,timeout=30):
            end=time.monotonic()+timeout
            while time.monotonic()<end:
                app.update()
                if condition():return
                time.sleep(.015)
            self.fail('窗口操作超时：'+str(app.errors))
        try:
            pump(lambda:app.ui_ready)
            self.assertEqual(len(app.pages),6)
            self.assertEqual(app.winfo_class(),'Tk')
            for key in app.pages:
                app.show_page(key)
                app.update()
                self.assertEqual(app.active_page,key)
            # 创建只含一个明确勾选文件的数据集，不混入其他已导入资料。
            app.training_files={str(self.C.RAW_DIR/'中文样例.txt')}
            app.update_file_selection()
            app.dataset_name.set('窗口自选集')
            app.create_dataset()
            pump(lambda:app.chosen_dataset_path is not None)
            type(self).selected_dataset=Path(app.chosen_dataset_path)
            manifest=self.G.read_json(self.selected_dataset/'dataset.json')
            self.assertEqual([r['name'] for r in manifest['files']],['中文样例.txt'])
            before_global=self.B.digest(self.C.TOKENIZER_PATH)
            old_job=self.manager.job
            app.start_task('prepare')
            pump(lambda:self.manager.job!=old_job and self.manager.status().get('state') in ('completed','failed')
                 and self.manager.process.poll() is not None,240)
            self.assertEqual(self.manager.status()['state'],'completed',self.manager.logs())
            self.assertEqual(self.B.digest(self.C.TOKENIZER_PATH),before_global)
            app.refresh()
            pump(lambda:app.start_button.enabled)
            if hasattr(self,'stopped_checkpoint'):
                # 点击真正的窗口按钮启动一次隔离训练：默认保留策略必须随机新建。
                options=self.G.train_options(dict(MAX_STEPS=1,WARMUP_STEPS=0,RESUME_TRAINING=True))
                app._put_options(options)
                self.assertEqual(app.policy.get(),'保留所有旧模型')
                app.experiment_name.set('窗口模型')
                old_job=self.manager.job
                original=self.B.digest(self.stopped_checkpoint)
                app.start_button.invoke()
                pump(lambda:self.manager.job!=old_job and self.manager.status().get('state') in ('completed','failed')
                     and self.manager.process.poll() is not None,240)
                self.assertEqual(self.manager.status()['state'],'completed',self.manager.logs())
                self.assertEqual(self.manager.status()['step'],1)
                named=Path(self.manager.status()['latest_checkpoint'])
                self.assertIn('窗口模型_窗口自选集_',named.name)
                self.assertNotEqual(named.name,'latest.pt')
                type(self).named_checkpoint=named
                type(self).named_hash=self.B.digest(named)
                self.assertEqual(self.B.digest(self.stopped_checkpoint),original)
                app.refresh()
                pump(lambda:app.import_button.enabled)
            # 文件选择框只替换测试输入；导入按钮、复制和列表更新走真实桌面代码。
            selected=[self.project/'窗口导入甲.txt',self.project/'窗口导入乙.txt']
            for p in selected:p.write_text('这是通过 Python 图形窗口导入的中文训练资料，原始文件必须保留。',encoding='utf-8')
            fingerprints={p:self.B.digest(p) for p in selected}
            with patch('gui_desktop.filedialog.askopenfilenames',return_value=tuple(map(str,selected))):
                app.import_button.invoke()
            pump(lambda:not getattr(app,'importing',False))
            pump(lambda:all(app.data_tree.exists(str(self.C.RAW_DIR/p.name)) for p in selected))
            for p in selected:
                self.assertEqual(self.B.digest(self.C.RAW_DIR/p.name),fingerprints[p])
                self.assertEqual(self.B.digest(p),fingerprints[p])
            if hasattr(self,'stopped_checkpoint'):
                label=next(k for k,v in app.model_paths.items() if v==str(self.stopped_checkpoint))
                app.model_choice.set(label)
                app.model_changed()
                app.show_page('chat')
                app.device.set('CPU')
                app.generation['maximum'].set('12')
                app.generation['seed'].set('42')
                app.message.insert('1.0','人工智能是')
                app.send_button.invoke()
                pump(lambda:not app.chat_running)
                self.assertEqual(app.history[-2]['content'],'人工智能是')
                self.assertEqual(app.history[-1]['role'],'assistant')
                self.assertIsInstance(app.history[-1]['content'],str)
                self.assertTrue(app.history[-1]['content'].replace('\ufffd','').strip())
                self.assertEqual(self.manager.cache.key[0],str(self.stopped_checkpoint))
                app.clear_chat()
                self.assertEqual(app.history,[])
                self.assertFalse((self.G.GUI_ROOT/'chats').exists())
            self.assertEqual(app.errors,[])
            self.assertEqual((self.project/'config.py').read_bytes(),self.original_config)
        finally:
            app.destroy_app()
            app = None
            import gc
            gc.collect()

    def test_08_legacy_tokenizer_archive_and_dirty_data(self):
        if not hasattr(self,'stopped_checkpoint'):self.skipTest('没有实际训练的权重')
        legacy=self.C.CHECKPOINT_DIR/'legacy.pt'
        shutil.copy2(self.stopped_checkpoint,legacy)
        with self.G.project_lock():self.B.archive_tokenizer()
        original=self.C.TOKENIZER_PATH
        backup=original.with_suffix('.backup')
        original.rename(backup)
        try:
            archived=self.B.tokenizer_for(legacy)
            self.assertIn('tokenizers',str(archived))
            self.assertTrue(self.B.inspect_checkpoint(legacy,use_cache=False)['compatible'])
        finally:backup.rename(original)
        # 上一项通过窗口实际导入了新资料，必须拒绝直接用旧缓存训练。
        from gui_worker import ensure_fresh_data
        with self.assertRaises(ValueError):ensure_fresh_data()

    def test_09_dataset_isolation_named_resume_and_evaluation(self):
        if not hasattr(self,'selected_dataset'):self.skipTest('没有已实际准备的数据集')
        from gui_datasets import dataset_info,checkpoint_dataset
        from gui_worker import ensure_fresh_data
        with self.assertRaises(ValueError):self.manager.start('prepare',dataset=str(self.project))
        with self.assertRaises(ValueError):self.manager.start('train',experiment_name='../bad')
        # 窗口已向原始资料添加新文件，但独立快照仍可继续使用。
        meta=ensure_fresh_data(self.selected_dataset)
        self.assertEqual(dataset_info(self.selected_dataset)['files'][0]['name'],'中文样例.txt')
        options=dict(self.options,MAX_STEPS=30)
        self.manager.start('train',options,dataset=self.selected_dataset,experiment_name='窗口模型')
        end=time.monotonic()+240
        while time.monotonic()<end:
            state=self.manager.status()
            if state.get('state')=='failed':self.fail(self.manager.logs())
            if state.get('metrics',{}).get('step',0)>=1:
                self.manager.stop_training();break
            time.sleep(.005)
        stopped=self.wait()
        self.assertEqual(stopped['state'],'stopped')
        checkpoint=Path(stopped['latest_checkpoint'])
        self.assertNotEqual(checkpoint.name,self.named_checkpoint.name)
        self.assertIn('窗口模型_窗口自选集_',checkpoint.name)
        info=self.B.inspect_checkpoint(checkpoint)
        self.assertEqual(info['gui_experiment']['dataset_id'],self.selected_dataset.name)
        self.assertEqual(checkpoint_dataset(info),self.selected_dataset)
        self.assertEqual(info['data_meta'],meta)
        original=self.B.digest(checkpoint)
        # 自动读取 checkpoint 的原数据集，原目录缓存已变更也不影响断点恢复。
        self.manager.start('train',options,str(checkpoint))
        resumed=self.wait()
        self.assertEqual(resumed['step'],30)
        self.assertEqual(self.B.digest(checkpoint),original)
        self.assertEqual(self.B.digest(self.named_checkpoint),self.named_hash)
        complete=Path(resumed['latest_checkpoint'])
        self.manager.start('evaluate',checkpoint=str(complete),device='cpu')
        state=self.wait()
        self.assertIn('val_loss',state['result'])

    def test_10_eos_visible_output_guard(self):
        """固定 logits 仅用于采样单元测试；真实权重已在 04、07、09 中实际运行。"""
        import torch
        from types import SimpleNamespace
        from generate import generate_stream
        from tokenizer_train import load_tokenizer
        tokenizer=load_tokenizer()
        eos=tokenizer.token_to_id(self.C.EOS_TOKEN)
        letter=tokenizer.token_to_id('a')
        vocab=tokenizer.get_vocab_size()
        class EosFirst(torch.nn.Module):
            cfg=SimpleNamespace(max_seq_len=32)
            def forward(self,x):
                logits=torch.full((*x.shape,vocab),-100.,device=x.device)
                logits[...,eos]=100
                logits[...,letter]=99
                return logits,None
        model=EosFirst()
        old=list(generate_stream(model,tokenizer,'学习',torch.device('cpu'),12,.8,1,.9,completion_only=True))
        self.assertEqual(old[-1],'')
        guarded=list(generate_stream(model,tokenizer,'学习',torch.device('cpu'),12,.8,1,.9,
            completion_only=True,min_new_tokens=8,require_visible=True))
        self.assertEqual(guarded[-1],'a'*8)


    def test_11_sft_native_import_and_train(self):
        """从桌面选择真实已训底座，导入两个问答文件并创建独立微调实验。"""
        if not hasattr(self, 'completed_checkpoint'):
            self.skipTest('缺少真实训练的测试底座')
        import gui
        import torch
        from unittest.mock import patch
        from sft import load_sft_meta
        from gui_datasets import dataset_catalog
        base = self.completed_checkpoint
        before, raw_before = self.B.digest(base), self.B.raw_table()
        first = self.project / '问答.jsonl'
        first.write_text('{"instruction":"你好","response":"你好！"}\n'
                         '{"instruction":"你好","response":"你好！"}\n'
                         '{"instruction":"1+1","response":"2"}\n',encoding='utf-8')
        second = self.project / '补充问答.txt'
        second.write_text('再见\t再见。\n2+2\t4\n3+3\t6\n',encoding='utf-8')
        invalid = self.project / '错误.jsonl'
        invalid.write_text('{"instruction":"空回答"}\n',encoding='utf-8')
        count = len(dataset_catalog())
        with self.assertRaisesRegex(ValueError, '第 1 行'):
            self.manager.create_sft_dataset([invalid],base)
        self.assertEqual(len(dataset_catalog()),count)
        app = gui.launch(manager=self.manager,run=False)
        app.dialogs = False
        app.withdraw()

        def pump(condition):
            end = time.monotonic()+240
            while time.monotonic() < end:
                app.update()
                if app.errors:
                    self.fail(str(app.errors))
                if condition():
                    return
                time.sleep(.025)
            self.fail('问答微调窗口超时：' + self.manager.logs())

        try:
            pump(lambda:app.ui_ready)
            app.model_choice.set(next(k for k,v in app.model_paths.items() if v == str(base)))
            app.model_changed()
            original = app.options()
            app.open_sft()
            self.assertEqual(app.options()['LEARNING_RATE'],self.C.SFT_DEFAULTS['LEARNING_RATE'])
            self.assertEqual(app.start_button.text,'开始问答微调')
            app.train_mode.set('pretrain')
            app.switch_mode()
            self.assertEqual(app.options(),original)
            app.open_sft()
            app.sft_name.set('课堂问答')
            with patch('gui_desktop.filedialog.askopenfilenames',return_value=(str(first),str(second))):
                app.sft_import.invoke()
            pump(lambda:bool(app.sft_choice.get()) and not app.sft_importing)
            dataset = app.sft_sets[app.sft_choice.get()]
            meta = load_sft_meta(dataset['path'])
            self.assertEqual(meta['duplicates'],1)
            self.assertEqual(meta['questions'],5)
            self.assertEqual(meta['tokenizer_sha256'],self.B.inspect_checkpoint(base)['tokenizer_sha256'])
            self.assertNotIn(dataset['path'],app.dataset_paths.values())
            self.assertEqual(raw_before,self.B.raw_table())
            with self.assertRaises(ValueError):
                self.manager.start('prepare',dataset=dataset['path'])
            with self.assertRaises(ValueError):
                self.manager.start('train',dataset=dataset['path'])
            with self.assertRaises(ValueError):
                self.manager.start('train',{'SEQ_LENGTH':1},dataset=dataset['path'],base_checkpoint=base)
            opts = dict(app.options(),MAX_STEPS=3,WARMUP_STEPS=0,SAVE_INTERVAL=1,EVAL_INTERVAL=1)
            app._put_options(opts)
            old = self.manager.job
            pump(lambda:app.start_button.enabled)
            app.start_button.invoke()
            pump(lambda:self.manager.job!=old and self.manager.process.poll() is not None)
            final = self.wait()
            self.assertEqual(final['step'],3)
            path = Path(final['latest_checkpoint'])
            self.assertTrue(path.name.startswith('SFT_'))
            self.assertEqual(before,self.B.digest(base))
            def load(p):
                return torch.load(p,map_location='cpu',weights_only=True)
            state = load(path)
            initial = load(path.parent / (state['run_id']+'_initial.pt'))
            pretrained = load(base)
            self.assertEqual(state['task'],'sft')
            self.assertNotEqual(pretrained['run_id'],state['run_id'])
            self.assertEqual(state['gui_experiment']['base_step'],pretrained['step'])
            self.assertEqual(state['data_meta'],meta)
            self.assertTrue(all(torch.equal(v,initial['model'][k]) for k,v in pretrained['model'].items()))
            self.assertFalse(torch.equal(initial['model']['embedding.token.weight'],state['model']['embedding.token.weight']))
            self.assertEqual(int(next(iter(state['optimizer']['state'].values()))['step']),3)
            type(self).sft_checkpoint = path
            type(self).sft_data = dataset['path']
            app.refresh()
            pump(lambda:str(path) in app.model_paths.values())
            pump(lambda:app.manager.selected == final['best_checkpoint'])
            self.assertEqual(app.current_model()['task'],'sft')
            app.model_choice.set(next(k for k,v in app.model_paths.items() if v==str(path)))
            app.model_changed()
            self.assertIn('单轮问答',app.chat_hint.cget('text'))
            app.device.set('CPU')
            app.generation['maximum'].set('12')
            app.generation['seed'].set('42')
            app.message.insert('1.0','你好')
            app.send_button.invoke()
            pump(lambda:not app.chat_running)
            self.assertTrue(app.history[-1]['content'].strip())
            self.assertFalse((self.G.GUI_ROOT/'chats').exists())
        finally:
            app.destroy_app()
            app = None
            import gc
            gc.collect()

    def test_12_sft_checkpoint_roundtrip_and_eval(self):
        if not hasattr(self,'sft_checkpoint'):
            self.skipTest('没有问答保存点')
        import math
        import torch
        from gui_desktop import DesktopApp
        from gui_datasets import checkpoint_dataset
        base, data = self.completed_checkpoint, self.sft_data
        before = self.B.digest(base)
        opts = dict(self.C.SFT_DEFAULTS,MAX_STEPS=20,WARMUP_STEPS=1,SAVE_INTERVAL=1,EVAL_INTERVAL=1)
        self.manager.start('train',opts,dataset=data,base_checkpoint=base,experiment_name='问答恢复')
        end = time.monotonic()+240
        while time.monotonic()<end:
            state = self.manager.status()
            if state.get('state') == 'failed':
                self.fail(self.manager.logs())
            if state.get('metrics',{}).get('step',0)>=1:
                self.manager.stop_training()
                break
            time.sleep(.005)
        stopped = self.wait()
        self.assertEqual(stopped['state'],'stopped')
        path = Path(stopped['latest_checkpoint'])
        original = self.B.digest(path)
        info = self.B.inspect_checkpoint(path,use_cache=False)
        self.assertEqual(checkpoint_dataset(info), Path(data))
        self.assertEqual(info['task'],'sft')
        self.manager.start('train',DesktopApp.resume_options(info),checkpoint=path)
        final = self.wait()
        self.assertEqual(final['step'],20)
        self.assertNotEqual(final['experiment'],stopped['experiment'])
        self.assertEqual(self.B.digest(path),original)
        self.assertEqual(self.B.digest(base),before)
        target = Path(final['latest_checkpoint'])
        loaded = torch.load(target,weights_only=True,map_location='cpu')
        self.assertEqual(loaded['run_id'],info['run_id'])
        self.assertEqual(loaded['gui_experiment']['base_step'],info['gui_experiment']['base_step'])
        self.assertEqual(int(next(iter(loaded['optimizer']['state'].values()))['step']),20)
        self.manager.start('evaluate',checkpoint=target,device='cpu')
        report = self.wait()['result']
        self.assertEqual(report['task'],'sft')
        self.assertEqual(report['val_scored_tokens'],loaded['data_meta']['splits']['val']['supervised_tokens'])
        self.assertTrue(math.isclose(report['perplexity'],math.exp(report['val_loss'])))
        self.assertTrue(math.isfinite(report['before_sft_val_loss']))
        self.assertTrue(report['generations'])
        self.assertTrue((self.manager.job/'evaluation.png').is_file())
        self.assertFalse((self.G.GUI_ROOT/'chats').exists())


    def test_13_sft_command_line(self):
        """独立进程验证命令行与窗口共用的数据、模型和推理接口。"""
        if not hasattr(self,'sft_checkpoint'):
            self.skipTest('没有已测试的底座')
        def cli(script,*args,text=''):
            result = subprocess.run([sys.executable,'-B','-X','utf8',str(self.project/script),*map(str,args)],
                                    cwd=self.project,input=text,capture_output=True,encoding='utf-8',timeout=300)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            return result.stdout
        before = self.B.digest(self.completed_checkpoint)
        log = cli('sft.py','--base',self.completed_checkpoint,'--data',self.project/'问答.jsonl',
                  '--name','命令行测试','--steps','1')
        self.assertIn('最新保存点',log)
        experiment = next((self.C.CHECKPOINT_DIR/'experiments').glob('SFT_命令行测试_*'))
        target = next(experiment.glob('*_best.pt'))
        self.assertEqual(self.B.inspect_checkpoint(target)['task'],'sft')
        self.assertIn('单轮问答',cli('generate.py','--checkpoint',target,text='你好\n/exit\n'))
        self.assertIn('仅回答与 EOS',cli('evaluate.py','--checkpoint',target,'--device','cpu'))
        self.assertEqual(before,self.B.digest(self.completed_checkpoint))


def main(report_path=None):
    from gui_widgets import prepare_tk
    prepare_tk()
    if '--project' in sys.argv:
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(GuiIntegration)
        result=unittest.TextTestRunner(verbosity=2).run(suite)
        (Path(sys.argv[sys.argv.index('--project')+1])/'gui_test_result.json').write_text(json.dumps({
            'tests_run':result.testsRun,'success':result.wasSuccessful(),'failures':len(result.failures),
            'errors':len(result.errors),'skipped':[reason for _,reason in result.skipped],
            'interface':'Tkinter Python 图形窗口，无 HTTP 服务',
            'real_training':'隔离临时项目的小模型真实 GPU 更新，不修改用户已有权重'} ,ensure_ascii=False,indent=2),encoding='utf-8')
        return 0 if result.wasSuccessful() else 1
    # 整个集成测试使用真实小模型和临时数据目录，不会触碰已有用户权重。
    with tempfile.TemporaryDirectory(prefix='minichinese_gui_test_') as directory:
        fixture=Path(directory)
        for p in ORIGINAL.glob('*.py'):
            shutil.copy2(p,fixture/p.name)
        config=(fixture/'config.py').read_text(encoding='utf-8')
        replacements={'VOCAB_SIZE':512,'D_MODEL':48,'N_LAYERS':2,'N_HEADS':3,'D_FF':192,'MAX_SEQ_LEN':32,
            'MAX_STEPS':20,'WARMUP_STEPS':1,'MICRO_BATCH_SIZE':1,'GRAD_ACCUM_STEPS':1,'SEQ_LENGTH':16,
            'EVAL_INTERVAL':1,'SAVE_INTERVAL':1,'LOG_INTERVAL':1,'EVAL_BATCHES':1,'EVAL_BATCH_SIZE':1,
            'COMPARISON_NEW_TOKENS':2,'TEST_BATCH_SIZE':1,'TEST_SEQ_LENGTH':8,'TEST_SMALL_D_MODEL':24,
            'TEST_SMALL_LAYERS':1,'TEST_SMALL_D_FF':96,'TEST_SMALL_MAX_SEQ':16}
        for key,value in replacements.items():config=re.sub(r'^'+key+r'\s*=.*$',key+' = '+str(value),config,flags=re.M)
        config+='\nVENV_DIR = Path('+repr(str(ORIGINAL/'.venv'))+')\n'
        (fixture/'config.py').write_text(config,encoding='utf-8')
        code=subprocess.call([sys.executable,'-B','-X','utf8',str(Path(__file__).resolve()),'--project',str(fixture)],cwd=fixture)
        report=json.loads((fixture/'gui_test_result.json').read_text(encoding='utf-8'))
    report['temporary_project_removed']=not fixture.exists()
    destination=Path(report_path) if report_path else ORIGINAL/'logs'/'gui'/'test_report.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return code


if __name__=='__main__':
    raise SystemExit(main())
