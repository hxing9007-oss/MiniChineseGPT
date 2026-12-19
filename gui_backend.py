"""本地管理层：安全文件操作、独立后台任务、可信模型目录与推理缓存。"""
import csv
import gc
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

import config as C
from gui_common import (EXPORT_ROOT, JOBS_ROOT, MODEL_ROOT, UPLOAD_ROOT,
                        atomic_json, filename, inside, project_lock, read_json, train_options)
from gui_datasets import (checkpoint_dataset, create_snapshot, dataset_folder,
                          dataset_info, safe_name)
from sft import task_of

RESUME_FIELDS = {'optimizer', 'scaler', 'rng', 'training_signature', 'data_meta', 'best_val_loss', 'step', 'run_id'}
_metadata_cache = {}


def digest(path):
    from prepare_data import sha256_file
    return sha256_file(path)


def validate_checkpoint(value):
    """目录信任边界；回收站权重不能直接当作活动模型。"""
    target = inside(value, MODEL_ROOT, {'.pt'})
    if target.is_relative_to(MODEL_ROOT / 'trash'):
        raise ValueError('请先从回收站恢复模型')
    return target


def checkpoint_metadata(state):
    """只导出真实 checkpoint 元数据，不把张量写进状态 JSON。"""
    cfg = C.ModelConfig(**state['model_config'])
    weights = state['model']
    count = sum(value.numel() for name, value in weights.items()
                if not (cfg.tie_embeddings and name == 'lm_head.weight'))
    return dict(format_version=state.get('format_version'), model_config=cfg.to_dict(),
                task=task_of(state), prompt_template=state.get('prompt_template'),
                step=state.get('step'), run_id=state.get('run_id'), best_val_loss=state.get('best_val_loss'),
                tokenizer_sha256=state.get('tokenizer_sha256'), parameters=count,
                resumable=RESUME_FIELDS.issubset(state), training_signature=state.get('training_signature'),
                data_meta=state.get('data_meta'),gui_experiment=state.get('gui_experiment'))


def tokenizer_for(checkpoint, expected=None):
    """优先实验快照，再查历史词表归档；兼容原目录中的旧权重。"""
    checkpoint = validate_checkpoint(checkpoint)
    if expected is None:
        import torch
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        expected = state.get('tokenizer_sha256')
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('checkpoint 中没有有效的 Tokenizer 指纹')
    candidates = [checkpoint.parent / 'tokenizer.json', MODEL_ROOT / 'tokenizers' / (expected + '.json'), C.TOKENIZER_PATH]
    for token in candidates:
        if token.is_file() and digest(token) == expected:
            return token
    raise ValueError('找不到与权重匹配的 Tokenizer，请恢复该模型原来的词表')


def archive_tokenizer():
    """数据准备前只复制旧词表，不迁移或覆盖用户已有 checkpoint。"""
    if C.TOKENIZER_PATH.exists():
        key = digest(C.TOKENIZER_PATH)
        destination = MODEL_ROOT / 'tokenizers' / (key + '.json')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(C.TOKENIZER_PATH, destination)
        meta = C.TOKENIZER_PATH.with_suffix('.meta.json')
        if meta.exists() and not destination.with_suffix('.meta.json').exists():
            shutil.copy2(meta, destination.with_suffix('.meta.json'))


def inspect_checkpoint(value, use_cache=True):
    """CPU 读取元数据；模型实例只在选中或生成时构造。"""
    target = validate_checkpoint(value)
    stat = target.stat()
    key = (str(target), stat.st_mtime_ns, stat.st_size)
    cached = _metadata_cache.get(key) if use_cache else None
    if cached is None:
        sidecar = read_json(target.with_suffix('.gui.json')) if use_cache else None
        if sidecar and sidecar.get('mtime_ns') == stat.st_mtime_ns and sidecar.get('size') == stat.st_size:
            cached = sidecar
        else:
            import torch
            state = torch.load(target, map_location='cpu', weights_only=True)
            if not isinstance(state, dict) or state.get('format_version') != 1:
                raise ValueError('不支持的 checkpoint 格式')
            cached = checkpoint_metadata(state)
        _metadata_cache[key] = cached
    info = dict(cached, path=str(target), relative=str(target.relative_to(MODEL_ROOT)),
                size=stat.st_size, mtime_ns=stat.st_mtime_ns, saved_at=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(stat.st_mtime)))
    info['task'] = task_of(info)
    try:
        token = tokenizer_for(target, info.get('tokenizer_sha256'))
        from tokenizer_train import load_tokenizer
        if load_tokenizer(path=token).get_vocab_size() != info['model_config']['vocab_size']:
            raise ValueError('词表条目数不同')
        info.update(compatible=True, tokenizer_path=str(token), compatibility='匹配')
    except (ValueError, FileNotFoundError) as exc:
        info.update(compatible=False, compatibility=str(exc))
    try:
        data = checkpoint_dataset(info)
        current_meta = dataset_info(data).get('cache')
    except (ValueError,OSError):
        current_meta = None
    info['resume_note'] = ('缺少完整恢复状态' if not info['resumable'] else
        'Tokenizer 不匹配' if not info['compatible'] else
        '需要恢复相同的训练数据' if info.get('data_meta') != current_meta else
        '已完成原定预算，无剩余更新步数' if info.get('step',0) >= (info.get('training_signature') or {}).get('MAX_STEPS',0) else
        '可恢复；仍需核对训练页参数')
    return info


def sft_base_info(checkpoint, meta=None, seq_length=None):
    """选择一个已训练、且与问答数据共用同一份词表的底座。"""
    if not checkpoint:
        raise ValueError('请先选择已训练的模型作为微调底座')
    info = inspect_checkpoint(checkpoint)
    if not info['compatible']:
        raise ValueError(info['compatibility'])
    if not info.get('step') or info['step'] < 1:
        raise ValueError('请选择已训练的 best 或 latest 保存点，不能使用初始权重')
    if meta is not None:
        if meta.get('task') != 'sft' or info['tokenizer_sha256'] != meta['tokenizer_sha256']:
            raise ValueError('问答集与底座词表不匹配，请选回原底座或重新导入问答')
        maximum = info['model_config']['max_seq_len']
        if not meta['max_length'] <= seq_length <= maximum:
            raise ValueError(f"问答序列长度须介于 {meta['max_length']} 和底座上限 {maximum} 之间")
    return info


def model_catalog():
    """列举旧目录与独立实验目录；损坏文件也显示具体错误，不伪装为有效模型。"""
    result = []
    if not MODEL_ROOT.exists():
        return result
    for file in sorted(MODEL_ROOT.rglob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True):
        if file.is_relative_to(MODEL_ROOT / 'trash'):
            continue
        try:
            result.append(inspect_checkpoint(file))
        except Exception as exc:
            result.append(dict(path=str(file), relative=str(file.relative_to(MODEL_ROOT)), size=file.stat().st_size,
                               saved_at=time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(file.stat().st_mtime)),
                               error=str(exc), compatible=False, resumable=False))
    return result


def process_alive(pid):
    """Windows 只查询退出码，绝不使用可能终止进程的 os.kill(pid,0)。"""
    if not pid:
        return False
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        handle = kernel.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        try:
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class ModelCache:
    """缓存一份独立的推理实例。调用方持有推理锁，切换时释放旧模型。"""
    def __init__(self):
        self.key = None
        self.model = self.tokenizer = self.device = None

    def unload(self):
        self.key = None
        self.model = self.tokenizer = self.device = None
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, value, device='auto'):
        import torch
        from generate import load_trained_model
        info = inspect_checkpoint(value)
        if not info['compatible']:
            raise ValueError(info['compatibility'])
        chosen = 'cuda' if device == 'auto' and torch.cuda.is_available() else ('cpu' if device == 'auto' else device)
        if chosen not in ('cuda', 'cpu'):
            raise ValueError('不支持的推理设备')
        key = (info['path'], info['mtime_ns'], info['size'], info['tokenizer_path'], chosen)
        if key != self.key:
            self.unload()
            model, tokenizer, state = load_trained_model(Path(info['path']), torch.device(chosen), Path(info['tokenizer_path']))
            self.model, self.tokenizer, self.device = model, tokenizer, torch.device(chosen)
            self.key = key
            del state
        return self.model, self.tokenizer, self.device


def conversation_prompt(tokenizer, messages, text, maximum):
    """原文拼接适配预训练模型，不强塞未训练的角色标记；过长时裁掉旧轮次。"""
    history = [dict(m) for m in messages if m.get('role') in ('user', 'assistant') and isinstance(m.get('content'), str)]
    def assemble():
        return '\n'.join([m['content'] for m in history] + [text])
    prompt = assemble()
    while history and len(tokenizer.encode(prompt).ids) > maximum:
        history.pop(0)
        if history and history[0]['role'] == 'assistant':
            history.pop(0)
        prompt = assemble()
    if len(tokenizer.encode(prompt).ids) > maximum:
        low, high, fit = 0, len(prompt), ''
        while low <= high:
            size = (low + high) // 2
            suffix = prompt[-size:] if size else ''
            if len(tokenizer.encode(suffix).ids) <= maximum:
                fit = suffix
                low = size + 1
            else:
                high = size - 1
        prompt = fit
    return prompt


class Manager:
    """后台任务与短操作分开；互斥锁避免同机多个页面产生并发写入。"""
    def __init__(self):
        for folder in (JOBS_ROOT, UPLOAD_ROOT, EXPORT_ROOT):
            folder.mkdir(parents=True, exist_ok=True)
        self.mutex = threading.RLock()
        self.inference = threading.Lock()
        self.cache = ModelCache()
        self.events = {}
        self.process = None
        self.job = None
        self.selected = None
        recent = sorted(JOBS_ROOT.glob('*/status.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        if recent:
            self.job = recent[0].parent

    def status(self):
        with self.mutex:
            state = read_json(self.job / 'status.json', {}) if self.job else {}
            if state.get('state') in ('queued', 'running', 'stopping'):
                alive = self.process.poll() is None if self.process else process_alive(state.get('pid'))
                if not alive and time.time() - state.get('created', state.get('started', 0)) > 20:
                    state.update(state='failed', error='后台进程已退出且未报告完整完成；只能使用已完整保存的 checkpoint')
                    atomic_json(self.job / 'status.json', state)
                elif (self.job / 'stop.request').exists():
                    state['state'] = 'stopping'
            return state

    def busy(self):
        state = self.status()
        return (self.process is not None and self.process.poll() is None) or state.get('state') in ('queued', 'running', 'stopping')

    def require_idle(self):
        if self.busy():
            raise RuntimeError('后台任务正在执行，请等待完成；训练时禁止改动数据和模型')

    def start(self, operation, options=None, checkpoint=None, device='auto', dataset=None,
              experiment_name='', base_checkpoint=None):
        if operation not in ('clean', 'tokenizer', 'cache', 'prepare', 'train', 'evaluate', 'test'):
            raise ValueError('不支持的任务')
        if base_checkpoint is not None:
            if operation != 'train' or checkpoint is not None or not dataset:
                raise ValueError('新建微调需要独立问答集和一个底座，不能同时选择断点续训')
            base_checkpoint = str(validate_checkpoint(base_checkpoint))
            options = {**C.SFT_DEFAULTS, **(options or {}), 'RESUME_TRAINING': False}
        values = train_options(options)
        if checkpoint:
            checkpoint = str(validate_checkpoint(checkpoint))
            if operation in ('train','evaluate'):
                dataset = checkpoint_dataset(inspect_checkpoint(checkpoint))
        dataset = dataset_folder(dataset)
        is_sft = dataset_info(dataset)['task'] == 'sft'
        if is_sft and operation not in ('train', 'evaluate'):
            raise ValueError('问答集使用底座原词表，不能执行预训练数据准备')
        if operation == 'train' and not checkpoint and is_sft != bool(base_checkpoint):
            raise ValueError('问答微调请选择问答数据集和底座，预训练请选择普通文本数据集')
        experiment_name = safe_name(experiment_name)
        with self.mutex:
            self.require_idle()
            if not self.inference.acquire(blocking=False):
                raise RuntimeError('正在生成，请先停止生成')
            try:
                with project_lock():
                    self.cache.unload()
                    if operation == 'train':
                        from gui_worker import ensure_fresh_data
                        meta = ensure_fresh_data(dataset)
                        if base_checkpoint:
                            sft_base_info(base_checkpoint, meta, values['SEQ_LENGTH'])
                        import torch
                        if not torch.cuda.is_available():
                            raise RuntimeError('CUDA 不可用，正式训练不能回退到 CPU')
                    folder = JOBS_ROOT / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:10])
                    folder.mkdir()
                    atomic_json(folder / 'request.json', dict(operation=operation, options=values, checkpoint=checkpoint, device=device,
                        dataset=str(dataset) if dataset else None,experiment_name=experiment_name,
                        base_checkpoint=base_checkpoint))
                    atomic_json(folder / 'status.json', dict(state='queued', operation=operation, created=time.time()))
                python = C.VENV_DIR / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
                if not python.is_file():
                    raise RuntimeError('找不到项目虚拟环境解释器')
                with (folder / 'output.log').open('w', encoding='utf-8') as output:
                    self.process = subprocess.Popen([str(python), '-X', 'utf8', '-u', str(C.ROOT / 'gui_worker.py'), str(folder)],
                        cwd=C.ROOT, stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self.job = folder
                return '任务已提交：' + operation + '；日志将自动刷新。'
            finally:
                self.inference.release()

    def stop_training(self):
        with self.mutex:
            state = self.status()
            if state.get('operation') != 'train' or not self.busy():
                return '当前没有运行中的训练任务'
            (self.job / 'stop.request').write_text('stop', encoding='ascii')
            return '已请求安全停止：等待当前更新完成并保存；请不要强制结束进程。'

    def logs(self):
        if not self.job:
            return ''
        try:
            with (self.job / 'output.log').open('rb') as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - 50000))
                return stream.read().decode('utf-8', errors='replace')
        except FileNotFoundError:
            return ''

    def import_files(self, files, overwrite=False):
        if not files:
            raise ValueError('请先选择 TXT 或 JSONL 文件')
        with self.mutex, project_lock():
            self.require_idle()
            candidates = [inside(str(item), UPLOAD_ROOT, {'.txt', '.jsonl'}) for item in files]
            names = [filename(p.name) for p in candidates]
            if len(set(names)) != len(names):
                raise ValueError('本次上传包含同名文件，请先分别重命名')
            C.RAW_DIR.mkdir(parents=True, exist_ok=True)
            for name in names:
                target = inside(C.RAW_DIR / name, C.RAW_DIR, {'.txt', '.jsonl'}, exists=False)
                if target.exists() and not overwrite:
                    raise ValueError('已有同名文件：' + name + '；如需替换请明确勾选确认')
            for source, name in zip(candidates, names):
                target = C.RAW_DIR / name
                if target.exists():
                    self._move_to_trash(target, 'data')
                temporary = target.with_name(target.name + '.' + uuid.uuid4().hex + '.tmp')
                shutil.copyfile(source, temporary)
                os.replace(temporary, target)
            atomic_json(C.DATA_DIR / 'gui_dirty.json', dict(changed=time.time(), reason='导入资料'))
            return f'已导入 {len(candidates)} 个文件。旧词表与缓存可能已失效，请重新准备数据。'

    def import_local_files(self, files, overwrite=False):
        """原生文件选择器入口：复制用户选择的文件，原文件始终保留。"""
        if not files:
            raise ValueError('请先选择 TXT 或 JSONL 文件')
        self.require_idle()
        sources = [Path(p).resolve(strict=True) for p in files]
        for source in sources:
            filename(source.name)
            if not source.is_file():
                raise ValueError('请选择普通文本文件')
        if len({p.name for p in sources}) != len(sources):
            raise ValueError('所选文件存在同名项，请先分别重命名')
        # 临时副本统一经过已有的导入边界、覆盖确认和项目锁。
        with tempfile.TemporaryDirectory(prefix='desktop_', dir=UPLOAD_ROOT) as directory:
            if not Path(directory).resolve().is_relative_to(UPLOAD_ROOT.resolve()):
                raise ValueError('导入暂存目录越界')
            staged = []
            for source in sources:
                target = Path(directory) / source.name
                shutil.copyfile(source, target)
                staged.append(str(target))
            return self.import_files(staged, overwrite)

    def create_dataset(self,files,name=''):
        with self.mutex,project_lock():
            self.require_idle()
            return create_snapshot(files,name)

    def create_sft_dataset(self, files, checkpoint, name='', seed=None):
        """直接导入选中的问答文件，失败时清理临时目录，不污染预训练资料。"""
        with self.mutex, project_lock():
            self.require_idle()
            info = sft_base_info(checkpoint)
            return create_snapshot(files, name, sft_tokenizer=Path(info['tokenizer_path']),
                                   max_length=info['model_config']['max_seq_len'], seed=seed)

    def prepare_delete(self, kind, value):
        base = MODEL_ROOT if kind == 'model' else C.RAW_DIR
        target = validate_checkpoint(value) if kind == 'model' else inside(value, base, {'.txt', '.jsonl'})
        stat = target.stat()
        return dict(kind=kind, path=str(target), size=stat.st_size, mtime_ns=stat.st_mtime_ns, sha256=digest(target))

    def _move_to_trash(self, target, kind):
        base = MODEL_ROOT if kind == 'model' else C.RAW_DIR
        trash = (MODEL_ROOT if kind == 'model' else C.DATA_DIR) / 'trash' / uuid.uuid4().hex
        trash.mkdir(parents=True)
        receipt = dict(kind=kind, original=str(target.relative_to(base)), sha256=digest(target), filename=target.name, deleted=time.time())
        atomic_json(trash / 'receipt.json', receipt)
        shutil.move(str(target), str(trash / target.name))
        return str(trash / target.name)

    def trash(self, ticket, confirmed):
        if not confirmed or not ticket:
            raise ValueError('请先展示删除目标，再勾选二次确认')
        if ticket.get('kind') not in ('model', 'data'):
            raise ValueError('删除请求类型不合法')
        with self.mutex, project_lock():
            self.require_idle()
            current = self.prepare_delete(ticket['kind'], ticket['path'])
            if current != ticket:
                raise ValueError('文件已改变，请重新检查删除目标并确认')
            if not self.inference.acquire(blocking=False):
                raise RuntimeError('正在生成，请先停止生成')
            try:
                self.cache.unload()
                target = self._move_to_trash(Path(current['path']), current['kind'])
                if current['kind'] == 'data':
                    atomic_json(C.DATA_DIR / 'gui_dirty.json', dict(changed=time.time(), reason='移除资料'))
                if self.selected == current['path']:
                    self.selected = None
                return '已移入可恢复回收站：' + target
            finally:
                self.inference.release()

    def restore(self, receipt_path):
        receipt_path = inside(receipt_path, C.ROOT, {'.json'})
        receipt = read_json(receipt_path)
        base = MODEL_ROOT if receipt.get('kind') == 'model' else C.RAW_DIR
        trash_base = MODEL_ROOT / 'trash' if receipt.get('kind') == 'model' else C.DATA_DIR / 'trash'
        inside(receipt_path, trash_base, {'.json'})
        target = inside(receipt['original'], base, {'.pt'} if receipt['kind'] == 'model' else {'.txt', '.jsonl'}, exists=False)
        source = inside(receipt_path.parent / receipt['filename'], trash_base)
        with self.mutex, project_lock():
            self.require_idle()
            if target.exists() or digest(source) != receipt['sha256']:
                raise ValueError('原位置已有同名文件或回收站文件已改变，未恢复')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            if receipt['kind'] == 'data':
                atomic_json(C.DATA_DIR / 'gui_dirty.json', dict(changed=time.time(), reason='恢复资料'))
            return '已恢复：' + str(target)

    def select(self, value, device='auto'):
        with self.mutex, project_lock():
            self.require_idle()
            if not self.inference.acquire(blocking=False):
                raise RuntimeError('正在生成，请先停止生成再切换模型')
            try:
                self.cache.load(value, device)
                self.selected = str(validate_checkpoint(value))
                return inspect_checkpoint(value)
            finally:
                self.inference.release()

    def stop_chat(self, session):
        with self.mutex:
            event = self.events.get(session)
            if event:
                event.set()
        return '已请求停止生成'

    def chat(self, value, history, message, parameters, session, device='auto', save=False):
        """会话仅驻留内存；兼容旧 save 参数，但不再将任何对话写入磁盘。"""
        if not message or not message.strip():
            raise ValueError('请输入文字')
        temperature, top_k, top_p, maximum, seed = parameters
        if not math.isfinite(temperature) or temperature <= 0 or not isinstance(top_k, int) or top_k < 0 or not 0 < top_p <= 1 or not isinstance(maximum, int) or not 1 <= maximum <= 4096:
            raise ValueError('生成参数不合法')
        with self.mutex:
            self.require_idle()
            if session in self.events or not self.inference.acquire(blocking=False):
                raise RuntimeError('已有生成任务，请等待或停止')
            stop = threading.Event()
            self.events[session] = stop
        answer = ''
        try:
            with project_lock():
                model, tokenizer, target = self.cache.load(value, device)
                is_sft = model.task == 'sft'
                prompt = message if is_sft else conversation_prompt(tokenizer, history, message, model.cfg.max_seq_len)
                import torch
                generator = None
                if seed is not None:
                    if int(seed) != seed or not 0 <= seed <= 2**32-1:
                        raise ValueError('随机种子须为 0..4294967295 的整数，或留空')
                    generator = torch.Generator(device=target).manual_seed(int(seed))
                from generate import generate_stream
                for answer in generate_stream(model, tokenizer, prompt, target, maximum, temperature, top_k, top_p,
                                               stop_event=stop, generator=generator, completion_only=True,
                                               min_new_tokens=0 if is_sft else min(8,maximum),require_visible=True):
                    yield answer
        finally:
            with self.mutex:
                self.events.pop(session, None)
            self.inference.release()



def raw_table():
    return [[str(p.relative_to(C.RAW_DIR)), p.stat().st_size, time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(p.stat().st_mtime))]
            for p in sorted(C.RAW_DIR.rglob('*')) if p.is_file() and p.suffix.lower() in ('.txt', '.jsonl')]


def training_rows(manager):
    state = manager.status()
    experiment = state.get('experiment')
    if experiment and state.get('operation') == 'train':
        run_id = state.get('metrics', {}).get('run_id') or state.get('run_id')
        if run_id:
            file = Path(experiment) / 'logs' / (run_id + '.csv')
        else:
            logs = list((Path(experiment) / 'logs').glob('*.csv'))
            if not logs:
                return []
            file = logs[0]
    elif manager.selected:
        info = inspect_checkpoint(manager.selected)
        base = Path(manager.selected).parent / 'logs'
        file = (base if base.exists() else C.LOG_DIR) / (str(info.get('run_id')) + '.csv')
    else:
        return []
    try:
        with file.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    except FileNotFoundError:
        return []


def charts(rows):
    """真实 CSV 点；空日志只画空坐标，不插入示意训练数据。"""
    from matplotlib.figure import Figure
    loss, rate = Figure(figsize=(7, 3.3)), Figure(figsize=(7, 3.3))
    for fig, columns, ylabel in ((loss, [('train_loss', '训练损失'), ('val_loss', '验证损失')], '交叉熵'),
                                 (rate, [('lr', '学习率')], '学习率')):
        ax = fig.subplots()
        for field, label in columns:
            points = [(int(r['step']), float(r[field])) for r in rows if r.get(field)]
            if points:
                ax.plot([p[0] for p in points], [p[1] for p in points], label=label)
        ax.set_xlabel('训练更新步数', fontfamily='Microsoft YaHei')
        ax.set_ylabel(ylabel, fontfamily='Microsoft YaHei')
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(prop={'family': 'Microsoft YaHei'})
        fig.tight_layout()
    return loss, rate
