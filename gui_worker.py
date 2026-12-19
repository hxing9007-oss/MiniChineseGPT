"""GUI 后台进程入口。只接受任务目录中的受验证参数，不执行任意命令。"""
import os
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

import config as C
from gui_common import JOBS_ROOT, MODEL_ROOT, TRAIN_KEYS, atomic_json, inside, project_lock, read_json, train_options
from gui_datasets import checkpoint_file, dataset_context, dataset_folder, dataset_info, safe_name
from sft import load_sft_meta, task_of


def configure(values):
    """只在本独立进程内应用白名单参数，不修改配置源码或 GUI 进程。"""
    for key, value in train_options(values).items():
        setattr(C, key, value)


def ensure_fresh_data(dataset=None):
    """实际比较原始文件哈希，防止添加资料后继续误用旧缓存。"""
    from prepare_data import sha256_file, load_cache_meta
    folder = dataset_folder(dataset) if dataset else None
    raw_dir,clean_dir,cache_dir,token = ((folder/'raw',folder/'clean',folder/'cache',folder/'tokenizer.json') if folder else
        (C.RAW_DIR,C.CLEAN_DIR,C.CACHE_DIR,C.TOKENIZER_PATH))
    if read_json(cache_dir / 'meta.json', {}).get('task') == 'sft':
        return load_sft_meta(raw_dir.parent, token)
    split = read_json(clean_dir / 'split_meta.json')
    if not split:
        raise ValueError('尚无清洗划分，请先完成数据准备')
    raw = sorted(p for p in raw_dir.rglob('*') if p.is_file() and p.suffix.lower() in ('.txt', '.jsonl'))
    if split['signature']['demo']:
        if raw:
            raise ValueError('已导入新语料，旧样例缓存失效；请一键重新准备数据')
        files = [C.DATA_DIR / 'demo' / 'original.txt']
    else:
        files = raw
    actual = [[str(p.relative_to(C.ROOT)), sha256_file(p)] for p in files]
    if actual != split['signature']['files']:
        raise ValueError('原始资料已经改变，请重新训练词表并生成缓存')
    return load_cache_meta(cache_dir=cache_dir,tokenizer_path=token,clean_dir=clean_dir)


class Control:
    def __init__(self, folder, spec):
        self.folder = folder
        self.state = dict(state='running', operation=spec['operation'], pid=os.getpid(), started=time.time())
        self.save()

    def save(self):
        atomic_json(self.folder / 'status.json', self.state)

    def should_stop(self):
        return (self.folder / 'stop.request').exists()

    def on_metrics(self, metrics):
        # 验证不是每步发生，保留最近一次真实验证 Loss。
        previous_val = self.state.get('metrics', {}).get('val_loss')
        if metrics.get('val_loss') is None:
            metrics['val_loss'] = previous_val
        self.state['metrics'] = metrics
        self.save()

    def on_checkpoint(self, path, payload):
        from gui_backend import checkpoint_metadata
        stat = path.stat()
        metadata = checkpoint_metadata(payload)
        metadata.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
        atomic_json(path.with_suffix('.gui.json'), metadata)
        self.state['saved_step'] = payload['step']
        self.state['checkpoint'] = str(path)
        self.save()


def setup_experiment(spec, control):
    """新建隔离实验。恢复时复制选中状态到新分支，原模型、日志均保留。"""
    from gui_backend import inspect_checkpoint, sft_base_info, validate_checkpoint
    from prepare_data import sha256_file
    meta = ensure_fresh_data()
    source = validate_checkpoint(spec['checkpoint']) if spec.get('checkpoint') else None
    base = validate_checkpoint(spec['base_checkpoint']) if spec.get('base_checkpoint') else None
    data = dataset_info(spec.get('dataset'))
    task = task_of(meta)
    if task != data['task'] or (source and base) or (not source and (task == 'sft') != bool(base)):
        raise ValueError('训练任务与所选数据或底座不匹配')
    token = C.TOKENIZER_PATH
    origin = {}
    if base:
        info = sft_base_info(base, meta, C.SEQ_LENGTH)
        token = Path(info['tokenizer_path'])
        origin = dict(base_checkpoint=info['relative'], base_step=info['step'], base_run_id=info['run_id'])
    if source:
        info = inspect_checkpoint(source, use_cache=False)
        if not info['resumable'] or not info['compatible'] or info['task'] != task:
            raise ValueError('所选权重缺完整恢复状态、任务类型不同或 Tokenizer 不兼容')
        token = Path(info['tokenizer_path'])
        origin = {key: v for key, v in (info.get('gui_experiment') or {}).items() if key.startswith('base_')}
        import torch
        import train
        state = torch.load(source, map_location='cpu', weights_only=True)
        if state.get('data_meta') != meta:
            raise ValueError('当前训练缓存与该模型的数据不同，不能严格恢复')
        if (state.get('training_signature') != train.training_signature(task) or
                (task == 'pretrain' and state['model_config'] != C.ModelConfig(vocab_size=meta['vocab_size']).to_dict())):
            raise ValueError('参数不一致；请点击“读取续训参数”，保持原参数和模型结构')
        if state['step'] >= C.MAX_STEPS:
            raise ValueError('该模型已完成原定训练预算，不能通过严格续训延长实验')
    token_meta = token.with_suffix('.meta.json')
    if not token_meta.exists() and task == 'pretrain':
        raise ValueError('缺少原始词表训练信息，无法核对预训练语料')
    name = safe_name(spec.get('experiment_name'))
    prefix = 'SFT_' if task == 'sft' else ''
    identifier = prefix+name[:20]+'_'+data['name'][:12]+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    experiment = MODEL_ROOT / 'experiments' / identifier
    experiment.mkdir(parents=True, exist_ok=False)
    shutil.copy2(token, experiment / 'tokenizer.json')
    if token_meta.exists():
        shutil.copy2(token_meta, experiment / 'tokenizer.meta.json')
    original_logs = C.LOG_DIR
    C.CHECKPOINT_DIR = experiment
    C.CHECKPOINT_PATH = experiment / (identifier+'_latest.pt')
    C.BEST_CHECKPOINT_PATH = experiment / (identifier+'_best.pt')
    C.GUI_EXPERIMENT_META = dict(id=identifier,name=name,dataset_id=data['id'],dataset_name=data['name'],
                                 task=task, **origin)
    C.LOG_DIR = experiment / 'logs'
    C.LOG_DIR.mkdir()
    C.TOKENIZER_PATH = experiment / 'tokenizer.json'
    if source:
        shutil.copy2(source, C.CHECKPOINT_PATH)
        # latest 未必是历史最佳，不能直接复制后冒充 best。
        # 只带入同一训练轨迹、且不晚于恢复点的真实最佳保存点。
        previous_best = checkpoint_file(source.parent,'best','best.pt')
        if previous_best.is_file():
            try:
                previous_best = validate_checkpoint(previous_best)
                best = torch.load(previous_best, map_location='cpu', weights_only=True)
                same_run = all(best.get(key) == state.get(key) for key in
                               ('run_id', 'model_config', 'data_meta', 'training_signature',
                                'tokenizer_sha256', 'best_val_loss'))
                if same_run and best.get('step', C.MAX_STEPS + 1) <= state['step']:
                    shutil.copy2(previous_best, C.BEST_CHECKPOINT_PATH)
                del best
            except Exception as exc:
                print(f'未带入旧 best.pt：{exc}；续训仍使用已选择的有效保存点。', flush=True)
        run_id = state['run_id']
        for log_dir in (source.parent / 'logs', original_logs):
            old_log = log_dir / f'{run_id}.csv'
            if old_log.exists():
                shutil.copy2(old_log, C.LOG_DIR / old_log.name)
                break
        baseline = source.parent / f'{run_id}_initial.pt'
        if baseline.exists():
            shutil.copy2(baseline, experiment / baseline.name)
        del state
    C.RESUME_TRAINING = bool(source)
    atomic_json(experiment / 'experiment.json', dict(created=time.time(), parent=str(source or base) if source or base else None,
                **C.GUI_EXPERIMENT_META, checkpoint_files={'latest':C.CHECKPOINT_PATH.name,'best':C.BEST_CHECKPOINT_PATH.name},
                options={key: getattr(C, key) for key in TRAIN_KEYS}, tokenizer_sha256=sha256_file(C.TOKENIZER_PATH)))
    control.state.update(experiment=str(experiment),latest_checkpoint=str(C.CHECKPOINT_PATH),
                         best_checkpoint=str(C.BEST_CHECKPOINT_PATH),gui_experiment=C.GUI_EXPERIMENT_META)
    control.save()
    return meta, base


def _run(folder):
    """捕获全部任务异常，失败与安全停止有独立状态；不会强杀后伪造成功。"""
    folder = inside(folder / 'request.json', JOBS_ROOT, {'.json'}).parent
    spec = read_json(folder / 'request.json')
    control = Control(folder, spec)
    operation = spec['operation']
    try:
        configure(spec.get('options', {}))
        if operation == 'train':
            # 训练入口本身也持锁；在同一锁内完成实验准备再进入原循环。
            with project_lock():
                meta, base = setup_experiment(spec, control)
                import train
                result = train._train(control, meta=meta, sft_base=base)
            control.state.update(result or {'state': 'failed', 'error': '训练入口提前退出，未确认完成'})
        else:
            with project_lock():
                if operation in ('clean', 'tokenizer', 'cache', 'prepare'):
                    if dataset_info(spec.get('dataset'))['task'] == 'sft':
                        raise ValueError('问答集已绑定底座词表，请使用问答微调')
                    from gui_backend import archive_tokenizer
                    archive_tokenizer()
                    from prepare_data import ensure_clean_split, prepare_data
                    from tokenizer_train import train_tokenizer
                    if operation in ('clean', 'prepare'):
                        ensure_clean_split(force=True)
                    if operation in ('tokenizer', 'prepare'):
                        train_tokenizer()
                    if operation in ('cache', 'prepare'):
                        control.state['result'] = prepare_data()
                        ensure_fresh_data()
                        (C.DATA_DIR / 'gui_dirty.json').unlink(missing_ok=True)
                elif operation == 'test':
                    C.LOG_DIR = folder / 'results'
                    import test_model
                    test_model.main()
                    control.state['result'] = read_json(C.LOG_DIR / 'smoke_test.json')
                elif operation == 'evaluate':
                    from evaluate import evaluate_checkpoint
                    control.state['result'] = evaluate_checkpoint(spec['checkpoint'], spec.get('device', 'auto'))
                    atomic_json(folder / 'evaluation.json', control.state['result'])
                    curve = control.state['result'].get('curve')
                    if curve and Path(curve).is_file():
                        shutil.copy2(curve, folder / 'evaluation.png')
                else:
                    raise ValueError('不支持的后台任务')
            control.state['state'] = 'completed'
        control.state['finished'] = time.time()
        control.save()
        print('任务状态：', control.state['state'], flush=True)
        return 0 if control.state['state'] in ('completed', 'stopped') else 1
    except BaseException as exc:
        traceback.print_exc()
        control.state.update(state='failed', error=f'{type(exc).__name__}: {exc}', finished=time.time())
        control.save()
        return 1


def run(folder):
    folder = inside(folder/'request.json',JOBS_ROOT,{'.json'}).parent
    spec = read_json(folder/'request.json')
    try:
        with dataset_context(spec.get('dataset')):
            return _run(folder)
    except Exception as exc:
        traceback.print_exc()
        atomic_json(folder/'status.json',dict(state='failed',operation=spec.get('operation'),error=str(exc),finished=time.time()))
        return 1


if __name__ == '__main__':
    C.setup_console()
    if len(sys.argv) != 2:
        raise SystemExit('请从 gui.py 启动后台任务')
    raise SystemExit(run(Path(sys.argv[1])))
